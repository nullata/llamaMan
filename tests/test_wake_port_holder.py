# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Waking an instance whose port another live instance holds.

A port is reserved only while an instance isn't stopped, so a second instance
can be launched on a stopped one's port. Waking the stopped one then failed in
Docker ("Bind for 0.0.0.0:9000 failed: port is already allocated") for as long
as the other stayed up, with only "failed to wake model" for the caller.

- A request-driven wake (free_port_for, then the wake) puts an idle holder to sleep and goes ahead; the holder
  wakes the same way on its own next request.
- A busy holder is left alone; the wake fails without trying Docker, and the
  error names the holder.
- Background wakes (eager wake, auto-restart) don't call free_port_for, so
  they never displace the holder."""

import os
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.instances as instances_api
import api.llamaman as llamaman_api
from core.state import instances, instances_lock
from proxy import track_inflight


def _inst(inst_id, status, port=8000, internal_port=9000):
    return {
        "id": inst_id, "status": status, "model_path": f"/models/{inst_id}.gguf",
        "model_name": f"{inst_id}.gguf", "port": port, "_internal_port": internal_port,
        "container_name": f"llamaman-{inst_id}",
        "container_id": f"cid-{inst_id}" if status == "healthy" else None,
        "started_at": 1.0, "_last_request_at": 1.0, "config": {"ctx_size": 4096},
    }


class WakePortHolderTests(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            self._saved = dict(instances)
            instances.clear()
            instances["held"] = _inst("held", "healthy")
            instances["want"] = _inst("want", "stopped")
        self.addCleanup(self._restore)
        self.stop_container = Mock()
        self.run_container = Mock(return_value=(Mock(id="new"), None))
        for target, value in (
            ("api.instances.save_state", Mock()),
            ("api.instances.stop_container", self.stop_container),
            ("api.instances.refresh_gate", Mock()),
            ("api.instances.is_port_available", Mock(return_value=True)),
            ("api.instances._merge_preset_into_config", lambda _path, config: config),
            ("api.instances.resolve_llama_endpoint", Mock(return_value=("host", 8080))),
            ("api.instances.wait_for_healthy", Mock(return_value=True)),
            ("api.instances.load_timeout_for", Mock(return_value=1)),
            ("api.instances.get_engine", Mock()),
            ("api.instances._run_container", self.run_container),
        ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _restore(self):
        with instances_lock:
            instances.clear()
            instances.update(self._saved)

    def test_a_request_wake_sleeps_an_idle_holder_and_goes_ahead(self):
        self.assertTrue(instances_api.free_port_for("want"))
        self.assertTrue(instances_api.relaunch_inactive_instance("want"))
        self.assertEqual(instances["held"]["status"], "sleeping")
        self.assertEqual(instances["want"]["status"], "healthy")
        self.stop_container.assert_called_once_with("cid-held")
        # The slept holder now finds the port taken by "want" in turn.
        self.assertIn("want", instances_api.wake_blocker("held"))

    def test_a_busy_holder_is_left_alone_and_named(self):
        slot = track_inflight("held", None)
        try:
            self.assertFalse(instances_api.free_port_for("want"))
            self.assertFalse(instances_api.relaunch_inactive_instance("want"))
        finally:
            slot.release()
        self.assertEqual(instances["held"]["status"], "healthy")
        self.assertEqual(instances["want"]["status"], "stopped")
        self.run_container.assert_not_called()
        self.assertIn("port 9000 is held by instance held", instances_api.wake_blocker("want"))
        self.assertIn("held.gguf", llamaman_api._wake_failed("want"))

    def test_a_wake_without_free_port_for_never_displaces_the_holder(self):
        self.assertFalse(instances_api.relaunch_inactive_instance("want"))
        self.assertEqual(instances["held"]["status"], "healthy")
        self.run_container.assert_not_called()
        self.stop_container.assert_not_called()

    def test_a_holder_starting_is_left_alone(self):
        instances["held"]["status"] = "starting"
        self.assertFalse(instances_api.free_port_for("want"))
        self.assertFalse(instances_api.relaunch_inactive_instance("want"))
        self.assertEqual(instances["held"]["status"], "starting")
        self.run_container.assert_not_called()

    def test_instances_on_their_own_ports_wake_as_before(self):
        instances["want"]["port"], instances["want"]["_internal_port"] = 8001, 9001
        self.assertIsNone(instances_api.wake_blocker("want"))
        self.assertTrue(instances_api.relaunch_inactive_instance("want"))
        self.assertEqual(instances["held"]["status"], "healthy")


if __name__ == "__main__":
    unittest.main()
