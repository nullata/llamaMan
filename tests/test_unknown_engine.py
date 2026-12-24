# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A saved config naming an engine this node doesn't have is refused (#206).

Presets live in the shared database, so a node on a newer version can save
one for an engine (vLLM, Speaches) an older node has never heard of. The older
node used to run it on llama.cpp. Now restart, wake and the model API's
auto-launch refuse it with "unknown engine 'X' (this node's version is too
old)", before anything is evicted, claimed or started.
"""

import os
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from flask import Flask

import api.instances as instances_api
import api.llamaman as llamaman
from core import engines
from core.state import instances, instances_lock

REFUSED = "unknown engine 'vllm' (this node's version is too old)"


def _no_container(*_a, **_k):
    raise AssertionError("a container was started")


class _Isolated(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            saved = {k: dict(v) for k, v in instances.items()}
            instances.clear()

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)
        for target in ("api.instances._run_container", "api.instances._claim_for_restart"):
            p = patch(target, side_effect=_no_container)
            p.start()
            self.addCleanup(p.stop)

    def add(self, status, engine="vllm"):
        with instances_lock:
            instances["i1"] = {"id": "i1", "model_path": "/models/chat", "port": 8001,
                               "status": status, "stats": {}, "config": {"engine": engine}}

    def record(self):
        with instances_lock:
            return dict(instances["i1"])


class Message(unittest.TestCase):

    def test_unknown_engine_is_refused(self):
        self.assertEqual(engines.unknown_engine_error({"engine": "vllm"}), REFUSED)
        self.assertEqual(engines.unknown_engine_error("vllm"), REFUSED)
        self.assertEqual(engines.unknown_engine_error({"engine": " VLLM "}),
                         "unknown engine 'VLLM' (this node's version is too old)")

    def test_a_known_or_missing_engine_is_fine(self):
        for config in (None, {}, {"engine": None}, {"engine": ""}, {"engine": "  "},
                       {"engine": "llamacpp"}, {"engine": " Strata "}, "llamacpp", "", None):
            self.assertIsNone(engines.unknown_engine_error(config), config)


class Launch(_Isolated):

    def test_nothing_starts_when_refused(self):
        inst, err = instances_api.launch_instance(model_path="/models/chat", port=8001,
                                                  engine="vllm")
        self.assertIsNone(inst)
        self.assertEqual(err, REFUSED)
        with instances_lock:
            self.assertEqual(instances, {})


@patch("api.instances.save_state")
@patch("api.instances._merge_preset_into_config", side_effect=lambda _p, cfg: cfg)
class Restart(_Isolated):

    def setUp(self):
        super().setUp()
        app = Flask(__name__)
        app.register_blueprint(instances_api.bp)
        self.client = app.test_client()

    def test_restart_refuses_unknown_engine(self, *_):
        for status in ("stopped", "sleeping"):
            self.add(status)
            with patch("api.instances._evict_instances_for_ui_launch_if_needed",
                       side_effect=AssertionError("evicted for a refused start")), \
                    patch("api.instances._admin_ui_enforces_eviction", return_value=True):
                r = self.client.post("/api/instances/i1/restart", json={})
            self.assertEqual(r.status_code, 409, status)
            self.assertEqual(r.get_json()["error"], REFUSED)
            self.assertEqual(self.record()["status"], status)

    def test_a_known_engine_still_restarts(self, *_):
        self.add("stopped", engine="")
        with patch("api.instances.launch_instance", return_value=({"id": "i1"}, None)) as launch, \
                patch("api.instances._admin_ui_enforces_eviction", return_value=False), \
                patch("api.instances._would_ui_launch_exceed_limit", return_value=False), \
                patch("api.instances.release_instance_reservations"), \
                patch("api.instances._public_instance", side_effect=lambda inst: inst):
            r = self.client.post("/api/instances/i1/restart", json={})
        self.assertEqual(r.status_code, 201)
        launch.assert_called_once()


@patch("api.instances._merge_preset_into_config", side_effect=lambda _p, cfg: cfg)
class Wake(_Isolated):

    def test_wake_refuses_unknown_engine(self, _merge):
        for status in ("sleeping", "stopped"):
            self.add(status)
            self.assertFalse(instances_api.relaunch_inactive_instance("i1"))
            self.assertEqual(instances_api.wake_failed_message("i1"),
                             f"failed to wake model: {REFUSED}")
            self.assertEqual(self.record()["status"], status)
            self.assertNotIn("_claim_token", self.record())


class ApiAutoLaunch(_Isolated):

    def ensure(self, preset, existing=None):
        storage = Mock()
        storage.get_preset.return_value = preset
        with patch("core.model_alias.resolve_to_path", return_value="/models/chat"), \
                patch.object(llamaman, "_find_model_by_name",
                             return_value={"name": "chat", "path": "/models/chat"}), \
                patch.object(llamaman, "_find_running_instance_for_model", return_value=None), \
                patch.object(llamaman, "_find_any_instance_for_model", return_value=existing), \
                patch.object(llamaman, "get_storage", return_value=storage), \
                patch("api.presets.resolve_preset_for_node", side_effect=lambda p, _n: p), \
                patch.object(llamaman, "_evict_llamaman_instances_if_needed",
                             side_effect=AssertionError("evicted for a refused start")), \
                patch("api.instances.launch_instance", side_effect=_no_container), \
                patch("api.instances.relaunch_inactive_instance", side_effect=_no_container):
            return llamaman._ensure_model_running("chat")

    def test_api_autolaunch_refuses_unknown_engine(self):
        inst, err = self.ensure({"engine": "vllm"})
        self.assertIsNone(inst)
        self.assertEqual(str(err), REFUSED)
        self.assertEqual(err.code, "unknown_engine")
        self.assertTrue(err.retry_elsewhere)      # a newer node may have the engine

    def test_api_autolaunch_refuses_waking_one_too(self):
        self.add("sleeping")
        inst, err = self.ensure({"engine": "vllm"}, existing=self.record())
        self.assertIsNone(inst)
        self.assertEqual(str(err), REFUSED)



class Advertised(unittest.TestCase):
    """Peers can tell a node that refuses from one that would run llama.cpp."""

    def test_node_info_says_it_refuses_unknown_engines(self):
        import api.cluster as cluster_api
        snap = cluster_api.build_local_snapshot()
        self.assertIn("refuses_unknown_engines", snap["system"]["features"])



class Docs(unittest.TestCase):

    def test_troubleshooting_explains_the_refusal(self):
        for lang in ("en", "bg", "de", "es", "fr", "ja", "pt-BR", "ru", "zh-CN"):
            with open(os.path.join(REPO_ROOT, "docs", lang, "TROUBLESHOOTING.md"),
                      encoding="utf-8") as f:
                text = f.read()
            self.assertTrue("unknown engine 'X' (this node's version is too old)" in text,
                            f"{lang}/TROUBLESHOOTING.md doesn't explain the refusal")


if __name__ == "__main__":
    unittest.main()
