# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Archiving a model on another node (node A's UI browsing node B's library).

The UI drives B's archive through the cluster proxy; what it needs from B's
heartbeat snapshot is pinned here: B's archive state and moves, and B's
archived models (to restore them). Archived models must never be advertised
or routed to, and a finished move republishes B's snapshot straight away.
"""

import os
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.cluster as ca
import api.cluster_library as lib
from core import archive
from test_archive import _Dirs, _write
from test_cluster_library import _Case, _model, _peer


class SnapshotTests(_Dirs):

    def setUp(self):
        super().setUp()
        storage = Mock()
        storage.get_settings.return_value = {}
        storage.get_all_presets.return_value = {}
        for p in (patch("api.cluster.get_storage", lambda: storage),
                  patch.object(ca, "_local_models_cache", {"at": 0.0, "data": []})):
            p.start()
            self.addCleanup(p.stop)

    def test_archived_models_are_in_the_snapshot_with_their_restore_path(self):
        _write(os.path.join(self.models, "Live", "live.gguf"))
        _write(os.path.join(self.arch, "Old", "old.gguf"))
        models = {m["name"]: m for m in ca._local_models_snapshot()}
        self.assertNotIn("archived", models["live"])
        self.assertTrue(models["old"]["archived"])
        self.assertEqual(models["old"]["path"], os.path.join(self.arch, "Old", "old.gguf"))
        self.assertEqual(models["old"]["restore_path"], os.path.join(self.models, "Old", "old.gguf"))

    def test_archive_state_and_moves_are_in_the_snapshot(self):
        _write(os.path.join(self.models, "M", "m.gguf"))
        job = archive.start_job("archive", os.path.join(self.models, "M"), self.models, self.arch, ["M"])
        self.wait(job["id"])
        snap = ca._archive_snapshot()
        self.assertEqual((snap["enabled"], snap["available"]), (True, True))
        self.assertEqual([j["id"] for j in snap["jobs"]], [job["id"]])
        self.assertFalse(any(k.startswith("_") for k in snap["jobs"][0]))

    def test_no_archive_volume(self):
        with patch("config.ARCHIVE_DIR", ""):
            snap = ca._archive_snapshot()
        self.assertEqual((snap["enabled"], snap["jobs"]), (False, []))

    def test_a_finished_move_republishes_the_snapshot(self):
        _write(os.path.join(self.models, "M", "m.gguf"))
        refresh = Mock()
        with patch("api.cluster.refresh_local_models_snapshot", refresh):
            job = archive.start_job("archive", os.path.join(self.models, "M"), self.models, self.arch, ["M"])
            self.assertEqual(self.wait(job["id"])["status"], "completed")
            for _ in range(100):                       # the call follows the status change
                if refresh.called:
                    break
                import time
                time.sleep(0.01)
        refresh.assert_called()


class RoutingTests(_Case):

    def test_an_archived_model_on_a_peer_is_not_listed_or_routed(self):
        self.nodes = [_peer("b", models=[_model("/archive/Old/old.gguf", archived=True),
                                         _model("/models/live.gguf")])]
        self.assertEqual([m["name"] for m in lib._peer_models(self.nodes[0])], ["live.gguf"])
        served, resp, _ = self.route("old")
        self.assertEqual(served, "old")
        self.assertEqual(self.forwards, [])


if __name__ == "__main__":
    unittest.main()
