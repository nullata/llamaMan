# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Races between the idle reaper putting an instance to sleep and requests.

- A request still generating must not be slept, however long ago it began,
  and the idle clock restarts when it ends.
- A request that arrives after the reaper judged the instance idle stops the
  sleep (it is checked again under the lock that sets "sleeping").
- A wake that arrives while the sleeping container is still stopping waits for
  it, rather than starting a second container under the same name (Docker 409)
  or finding the port taken (which marked the instance stopped)."""

import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.instances as instances_api
import api.llamaman as llamaman_api
import core.monitoring as mon
from core.state import instances, instances_lock
from proxy import track_inflight

TIMEOUT = 10
IDLE_MIN = 5


def _healthy(inst_id, last_request_at):
    return {
        "id": inst_id, "status": "healthy", "model_path": f"/models/{inst_id}.gguf",
        "port": 8000, "_internal_port": 9000, "container_name": f"llamaman-{inst_id}",
        "container_id": f"cid-{inst_id}", "started_at": last_request_at,
        "_last_request_at": last_request_at, "_llamaman_managed": True,
        "config": {"ctx_size": 4096, "idle_timeout_min": IDLE_MIN},
    }


class _Case(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            self._saved = dict(instances)
            instances.clear()
        self.addCleanup(self._restore)
        self.stop_container = Mock()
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
        ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _restore(self):
        with instances_lock:
            instances.clear()
            instances.update(self._saved)

    def _idle(self, inst_id="a"):
        """A healthy instance idle well past its timeout."""
        instances[inst_id] = _healthy(inst_id, time.time() - (IDLE_MIN + 1) * 60)
        return instances[inst_id]


class ReaperTests(_Case):

    def test_an_idle_instance_is_slept(self):
        self._idle()
        mon._reap_idle_instances(["a"], time.time())
        self.assertEqual(instances["a"]["status"], "sleeping")
        self.stop_container.assert_called_once_with("cid-a")

    def test_a_request_still_running_keeps_it_awake(self):
        self._idle()
        slot = track_inflight("a", None)
        try:
            mon._reap_idle_instances(["a"], time.time())
            self.assertEqual(instances["a"]["status"], "healthy")
            self.stop_container.assert_not_called()
        finally:
            slot.release()

    def test_the_idle_clock_restarts_when_a_request_ends(self):
        inst = self._idle()
        started = inst["_last_request_at"]
        track_inflight("a", None).release()
        self.assertGreater(instances["a"]["_last_request_at"], started)
        mon._reap_idle_instances(["a"], time.time())
        self.assertEqual(instances["a"]["status"], "healthy")


class SleepRecheckTests(_Case):

    def test_a_request_after_the_idle_check_cancels_the_sleep(self):
        inst = self._idle()
        judged = inst["_last_request_at"]
        inst["_last_request_at"] = time.time()   # a request arrived meanwhile
        self.assertFalse(instances_api.sleep_instance_by_id("a", idle_since=judged))
        self.assertEqual(instances["a"]["status"], "healthy")
        self.stop_container.assert_not_called()

    def test_a_request_in_flight_cancels_the_sleep(self):
        inst = self._idle()
        slot = track_inflight("a", None)
        try:
            self.assertFalse(instances_api.sleep_instance_by_id(
                "a", idle_since=inst["_last_request_at"]))
        finally:
            slot.release()
        self.assertEqual(instances["a"]["status"], "healthy")

    def test_an_instance_no_longer_healthy_is_left_alone(self):
        inst = self._idle()
        inst["status"] = "stopping"
        self.assertFalse(instances_api.sleep_instance_by_id(
            "a", idle_since=inst["_last_request_at"]))
        self.assertEqual(instances["a"]["status"], "stopping")

    def test_the_model_api_does_not_claim_a_slept_instance(self):
        inst = self._idle()
        self.assertTrue(instances_api.sleep_instance_by_id(
            "a", idle_since=inst["_last_request_at"]))
        # It looked healthy when found; by the claim it's asleep, so the caller
        # must take the wake path rather than forward to a stopped container.
        self.assertFalse(llamaman_api._claim_healthy({"id": "a", "status": "healthy"}))

    def test_the_model_api_claim_stamps_a_healthy_instance(self):
        inst = self._idle()
        before = inst["_last_request_at"]
        self.assertTrue(llamaman_api._claim_healthy(dict(inst)))
        self.assertGreater(instances["a"]["_last_request_at"], before)


class WakeDuringStopTests(_Case):

    def test_a_wake_waits_for_the_sleeping_container_to_stop(self):
        inst = self._idle()
        stopping = threading.Event()
        let_stop = threading.Event()
        order = []

        def slow_stop(_cid):
            stopping.set()
            let_stop.wait(TIMEOUT)
            order.append("stopped")

        def run(*_a, **_k):
            order.append("run")
            return Mock(id="new"), None

        self.stop_container.side_effect = slow_stop
        sleeper = threading.Thread(
            target=instances_api.sleep_instance_by_id, args=("a",),
            kwargs={"idle_since": inst["_last_request_at"]}, daemon=True)
        woke = []
        with patch("api.instances._run_container", side_effect=run):
            sleeper.start()
            self.assertTrue(stopping.wait(TIMEOUT))
            self.assertEqual(instances["a"]["status"], "sleeping")
            waker = threading.Thread(
                target=lambda: woke.append(instances_api.relaunch_inactive_instance("a")),
                daemon=True)
            waker.start()
            waker.join(0.3)
            self.assertTrue(waker.is_alive(), "the wake did not wait for the stop")
            let_stop.set()
            sleeper.join(TIMEOUT)
            waker.join(TIMEOUT)

        self.assertEqual(order, ["stopped", "run"])
        self.assertEqual(woke, [True])
        self.assertEqual(instances["a"]["status"], "healthy")

    def test_a_wake_with_no_stop_pending_does_not_wait(self):
        self._idle()
        instances["a"]["status"] = "sleeping"
        with patch("api.instances._run_container", return_value=(Mock(id="new"), None)):
            t0 = time.monotonic()
            self.assertTrue(instances_api.relaunch_inactive_instance("a"))
        self.assertLess(time.monotonic() - t0, 1)

    def test_a_failed_stop_still_releases_a_waiting_wake(self):
        inst = self._idle()
        self.stop_container.side_effect = RuntimeError("docker down")
        with self.assertRaises(RuntimeError):
            instances_api.sleep_instance_by_id("a", idle_since=inst["_last_request_at"])
        self.assertEqual(instances_api._pending_sleep_stops, {})


if __name__ == "__main__":
    unittest.main()
