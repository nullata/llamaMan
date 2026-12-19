# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The start lock (#182): one slow model load doesn't hold up another model.

The model API serializes starts on api.llamaman._llamaman_lock, so two
requests can't evict each other's models. A wake blocks until the model is
healthy, and the file-name path used to hold that lock for the whole load,
so a request for any other model that needed a start waited behind it. The
lock now covers the decision and the claim (port, model-limit slot, record)
and is let go once the wake holds its claim; requests by alias follow the
same rule.
"""

import os
import threading
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.instances as instances_api
import api.llamaman as llamaman
from core.state import instances, instances_lock

TIMEOUT = 5


def _record(inst_id, status, port=8000):
    return {"id": inst_id, "status": status, "model_path": f"/models/{inst_id}.gguf",
            "model_name": inst_id, "port": port, "_internal_port": port + 1000,
            "container_name": f"llamaman-{inst_id}", "started_at": 1, "_last_request_at": 1,
            "_llamaman_managed": True, "config": {"ctx_size": 4096}}


class _Isolated(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            saved = dict(instances)
            instances.clear()
        self.addCleanup(lambda: (instances.clear(), instances.update(saved)))
        self.addCleanup(self._lock_is_free)

    def _lock_is_free(self):
        self.assertFalse(llamaman._llamaman_lock.locked(), "the start lock was left held")


class WakeReportsItsClaim(_Isolated):
    """relaunch_inactive_instance(on_claimed=...) calls back once, as soon as
    the wake holds its claim - before the container starts and the model loads."""

    def setUp(self):
        super().setUp()
        self.events = []
        for target, value in (
            ("api.instances.save_state", Mock()),
            ("api.instances.is_port_available", Mock(return_value=True)),
            ("api.instances._merge_preset_into_config", lambda _path, config: config),
            ("api.instances.resolve_llama_endpoint", Mock(return_value=("host", 8080))),
            ("api.instances.wait_for_healthy",
             Mock(side_effect=lambda *a, **kw: self.events.append("loaded") or True)),
            ("api.instances.load_timeout_for", Mock(return_value=1)),
            ("api.instances.get_engine", Mock()),
            ("api.instances.start_idle_proxy", Mock()),
            ("core.runtime_settings.max_models", lambda: 0),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

        def run(inst_id, *a, **kw):
            with instances_lock:
                self.events.append(("container", instances[inst_id]["status"],
                                    bool(instances[inst_id].get("_claim_token"))))
            return Mock(id=f"c-{inst_id}"), None
        p = patch("api.instances._run_container", side_effect=run)
        p.start()
        self.addCleanup(p.stop)

    def claimed(self):
        self.events.append("claimed")

    def test_sleeping_wake_reports_before_the_container_and_the_load(self):
        instances["a"] = _record("a", "sleeping")
        self.assertTrue(instances_api.relaunch_inactive_instance("a", on_claimed=self.claimed))
        self.assertEqual(self.events, ["claimed", ("container", "sleeping", True), "loaded"])

    def test_stopped_wake_reports_once_it_holds_port_and_slot(self):
        instances["a"] = _record("a", "stopped")
        self.assertTrue(instances_api.relaunch_inactive_instance("a", on_claimed=self.claimed))
        self.assertEqual(self.events, ["claimed", ("container", "starting", True), "loaded"])

    def test_a_wake_with_nothing_to_do_reports_once(self):
        instances["a"] = _record("a", "healthy")
        self.assertTrue(instances_api.relaunch_inactive_instance("a", on_claimed=self.claimed))
        self.assertEqual(self.events, ["claimed"])

    def test_a_wake_refused_its_claim_reports_once(self):
        instances["a"] = _record("a", "stopped")
        with patch("core.runtime_settings.max_models", lambda: 1), \
                patch("api.instances._count_running_chat_instances", return_value=1):
            self.assertFalse(instances_api.relaunch_inactive_instance("a", on_claimed=self.claimed))
        self.assertEqual(self.events, ["claimed"])

    def test_a_raising_wake_still_reports_once(self):
        instances["a"] = _record("a", "sleeping")
        with patch("api.instances._run_container", side_effect=RuntimeError("docker")):
            with self.assertRaises(RuntimeError):
                instances_api.relaunch_inactive_instance("a", on_claimed=self.claimed)
        self.assertEqual(self.events, ["claimed"])

    def test_a_caller_joining_a_wake_in_flight_is_told_at_once(self):
        instances["a"] = _record("a", "sleeping")
        loading = threading.Event()
        in_load = threading.Event()

        def slow_load(*a, **kw):
            in_load.set()
            loading.wait(TIMEOUT)
            return True
        joined_told = threading.Event()
        with patch("api.instances.wait_for_healthy", side_effect=slow_load):
            first = threading.Thread(target=instances_api.relaunch_inactive_instance,
                                     args=("a",), daemon=True)
            first.start()
            self.assertTrue(in_load.wait(TIMEOUT))
            second = threading.Thread(
                target=instances_api.relaunch_inactive_instance, args=("a",),
                kwargs={"on_claimed": joined_told.set}, daemon=True)
            second.start()
            self.assertTrue(joined_told.wait(TIMEOUT), "the joined caller was not told")
            loading.set()
            first.join(TIMEOUT)
            second.join(TIMEOUT)


class StartLockOnTheModelApi(_Isolated):
    """_ensure_model_running holds the start lock through the claim only."""

    def setUp(self):
        super().setUp()
        storage = Mock()
        storage.get_preset.return_value = {}
        storage.get_settings.return_value = {}
        self.launched = []

        def launch(model_path, port, **kw):
            inst_id = os.path.basename(model_path).split(".")[0]
            inst = _record(inst_id, "starting")
            with instances_lock:
                instances[inst_id] = inst
            self.launched.append(inst_id)
            return inst, None

        for target, value in (
            ("api.llamaman.get_storage", Mock(return_value=storage)),
            ("api.llamaman._find_model_by_name",
             lambda name: {"path": f"/models/{name}.gguf"}),
            ("api.llamaman._find_running_instance_by_alias", Mock(return_value=None)),
            ("core.model_alias.resolve_to_path", lambda name: f"/models/{name}.gguf"),
            ("core.runtime_settings.max_models", lambda: 0),
            ("api.instances.launch_instance", Mock(side_effect=launch)),
            ("api.instances.launch_kwargs_from_config", Mock(return_value={})),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def test_another_model_starts_while_a_wake_is_still_loading(self):
        instances["a"] = _record("a", "sleeping")
        loading = threading.Event()
        claimed = threading.Event()

        def wake(inst_id, on_claimed=None):
            on_claimed()
            claimed.set()
            loading.wait(TIMEOUT)          # the model load
            instances[inst_id]["status"] = "healthy"
            return True

        result = {}
        with patch("api.instances.relaunch_inactive_instance", side_effect=wake):
            waking = threading.Thread(
                target=lambda: result.update(a=llamaman._ensure_model_running("a")), daemon=True)
            waking.start()
            self.assertTrue(claimed.wait(TIMEOUT))
            starter = threading.Thread(
                target=lambda: result.update(b=llamaman._ensure_model_running("b")), daemon=True)
            starter.start()
            starter.join(TIMEOUT)
            self.assertFalse(starter.is_alive(), "model b's start waited for model a's load")
            self.assertEqual(self.launched, ["b"])
            self.assertTrue(waking.is_alive(), "model a should still be loading")
            loading.set()
            waking.join(TIMEOUT)
        self.assertEqual(result["a"][0]["id"], "a")
        self.assertEqual(result["b"][0]["id"], "b")

    def test_the_lock_covers_the_claim_then_goes(self):
        instances["a"] = _record("a", "sleeping")
        held = []

        def wake(inst_id, on_claimed=None):
            held.append(llamaman._llamaman_lock.locked())
            on_claimed()
            held.append(llamaman._llamaman_lock.locked())
            instances[inst_id]["status"] = "healthy"
            return True

        with patch("api.instances.relaunch_inactive_instance", side_effect=wake):
            inst, err = llamaman._ensure_model_running("a")
        self.assertIsNone(err)
        self.assertEqual(held, [True, False])

    def test_a_wake_that_never_reports_is_still_unlocked_after(self):
        instances["a"] = _record("a", "sleeping")
        with patch("api.instances.relaunch_inactive_instance", return_value=False):
            inst, err = llamaman._ensure_model_running("a")
        self.assertIsNone(inst)
        self.assertEqual(err.code, "wake_failed")

    def test_a_new_launch_still_runs_under_the_lock(self):
        held = []

        def launch(model_path, port, **kw):
            held.append(llamaman._llamaman_lock.locked())
            inst = _record("c", "starting")
            instances["c"] = inst
            return inst, None

        with patch("api.instances.launch_instance", side_effect=launch):
            inst, err = llamaman._ensure_model_running("c")
        self.assertIsNone(err)
        self.assertEqual(held, [True])


if __name__ == "__main__":
    unittest.main()
