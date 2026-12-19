# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Other nodes see a delete or a finished download right away (#195).

Each node shares its model list through its cluster snapshot and rebuilds
that list at most every 30 s. Archiving and changing an mmproj pairing
republished it at once; deleting a model and finishing a download did not,
so peers kept listing a deleted model (and routed requests to it) or missed
a new one for up to 30 s.
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.cluster as cluster_api
import api.models as models_api
import core.monitoring as monitoring
from core.state import downloads, downloads_lock


class _ModelsDir(unittest.TestCase):
    """A temporary MODELS_DIR holding one GGUF, and the delete route."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.gguf = os.path.join(self.tmp, "m.gguf")
        with open(self.gguf, "w") as f:
            f.write("x")
        for p in (
            patch.object(models_api, "MODELS_DIR", self.tmp),
            patch("core.model_updates.local_hash_state", return_value=None),
            patch("core.archive.busy_reason", return_value=None),
            patch.object(models_api, "remove_model_sources_for_path"),
            patch.object(models_api, "forget_pairings"),
            patch("core.strata_cleanup.cleanup_after_delete", return_value=[]),
            patch("core.runtime_settings.strata_enabled", return_value=False),
        ):
            p.start()
            self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(models_api.bp)
        self.client = app.test_client()

    def delete(self):
        return self.client.post("/api/models/delete", json={"path": self.gguf})


class DeleteRepublishesTests(_ModelsDir):

    def test_delete_republishes_the_model_list(self):
        with patch.object(cluster_api, "refresh_local_models_snapshot") as refresh:
            resp = self.delete()
        self.assertEqual(resp.status_code, 200)
        refresh.assert_called_once()

    def test_a_failed_delete_still_republishes(self):
        # Some files may be gone already: peers must see what is left.
        with patch.object(cluster_api, "refresh_local_models_snapshot") as refresh, \
             patch("os.remove", side_effect=PermissionError("denied")):
            resp = self.delete()
        self.assertEqual(resp.status_code, 500)
        refresh.assert_called_once()

    def test_a_refused_delete_does_not_republish(self):
        with patch.object(cluster_api, "refresh_local_models_snapshot") as refresh, \
             patch("core.archive.busy_reason", return_value="being archived"):
            resp = self.delete()
        self.assertEqual(resp.status_code, 409)
        refresh.assert_not_called()

    def test_the_published_snapshot_no_longer_lists_the_model(self):
        # End to end through the real snapshot: clustering on, the 30 s
        # snapshot cache warm with the model, then a delete.
        published = []
        storage = Mock()
        storage.register_node.side_effect = lambda desc, snapshot=None: published.append(snapshot)
        storage.get_settings.return_value = {}
        storage.get_all_presets.return_value = {}
        with patch("core.cluster.is_cluster_enabled", return_value=True), \
             patch("core.cluster.local_node_descriptor", return_value={"node_id": "n1"}), \
             patch.object(cluster_api, "get_storage", return_value=storage), \
             patch("config.MODELS_DIR", self.tmp), \
             patch("api.archive.archived_models", return_value=[]), \
             patch.dict(cluster_api._local_models_cache, {"at": 0.0, "data": []}):
            names = lambda snap: {m.get("name") for m in (snap or {}).get("models") or []}
            cluster_api.publish_cluster_heartbeat()
            self.assertIn("m", names(published[-1]))
            resp = self.delete()
            self.assertEqual(resp.status_code, 200)
            self.assertNotIn("m", names(published[-1]))

    def test_a_refresh_failure_does_not_fail_the_delete(self):
        with patch.object(cluster_api, "refresh_local_models_snapshot",
                          side_effect=RuntimeError("db down")):
            resp = self.delete()
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(os.path.exists(self.gguf))


class DownloadExitRepublishesTests(unittest.TestCase):

    def setUp(self):
        with downloads_lock:
            self._saved = {k: dict(v) for k, v in downloads.items()}
            downloads.clear()
            downloads["dl-1"] = {
                "id": "dl-1", "repo_id": "org/model", "filename": "model.gguf",
                "dest_path": "/models/model", "status": "downloading", "pid": 1234,
                "log_file": "/tmp/dl.log", "started_at": 1, "retry_attempts": 0,
                "per_model_speed_limit_mbps": 0, "_process": Mock(), "_log_fh": Mock(),
            }
        for p in (
            patch.object(monitoring, "save_state"),
            patch.object(monitoring, "kill_instance_process"),
            patch.object(monitoring, "_finish_model_update", return_value=None),
            patch.object(monitoring, "_get_failed_download_retry_settings",
                         return_value=(False, 0)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        with downloads_lock:
            downloads.clear()
            downloads.update(self._saved)

    def test_a_finished_download_republishes_outside_the_downloads_lock(self):
        held = []
        with patch.object(cluster_api, "refresh_local_models_snapshot",
                          side_effect=lambda: held.append(downloads_lock.locked())) as refresh:
            monitoring._handle_download_exit("dl-1", 0)
        refresh.assert_called_once()
        # Building the snapshot takes downloads_lock: calling it while the
        # handler holds the lock would deadlock the monitor thread.
        self.assertEqual(held, [False])
        self.assertEqual(downloads["dl-1"]["status"], "completed")

    def test_a_failed_update_swap_still_republishes(self):
        # exit 0 but the swap failed: files may have moved either way.
        with patch.object(monitoring, "_finish_model_update", return_value="swap failed"), \
             patch.object(cluster_api, "refresh_local_models_snapshot") as refresh:
            monitoring._handle_download_exit("dl-1", 0)
        refresh.assert_called_once()
        self.assertEqual(downloads["dl-1"]["status"], "failed")

    def test_a_failed_download_does_not_republish(self):
        with patch.object(cluster_api, "refresh_local_models_snapshot") as refresh:
            monitoring._handle_download_exit("dl-1", 1)
        refresh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
