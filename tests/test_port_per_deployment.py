# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""One port serves one deployment (#160).

- A running, starting or sleeping instance holds its ports; a stopped one gives
  them back to the pool.
- A stopped instance that starts again takes ports from the pool: its old ones
  if still free, otherwise the next free ones. Free means free in llamaMan's
  records, not only to the OS (Docker mode can't see another container's port).
- Starting a stopped instance claims a model-limit slot like a new launch;
  waking a sleeping one doesn't. Excluded models don't count.
- A start that can't get a port or a slot says why."""

import os
import random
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
from config import INTERNAL_PORT_RANGE_START, PORT_RANGE_END, PORT_RANGE_START
from core.state import instances, instances_lock

P0, P1 = PORT_RANGE_START, PORT_RANGE_START + 1
I0, I1 = INTERNAL_PORT_RANGE_START, INTERNAL_PORT_RANGE_START + 1


def _inst(inst_id, status, port, internal=None, **config):
    inst = {"id": inst_id, "status": status, "model_path": f"/models/{inst_id}.gguf",
            "model_name": f"{inst_id}.gguf", "port": port, "container_name": f"llamaman-{inst_id}",
            "container_id": None if status == "stopped" else f"cid-{inst_id}",
            "started_at": 1, "_last_request_at": 1, "config": {"ctx_size": 4096, **config}}
    if internal:
        inst["_internal_port"] = internal
    instances[inst_id] = inst
    return inst


class _Case(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            saved = dict(instances)
            instances.clear()

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)
        instances_api._wake_errors.clear()
        self.max_models = 0
        self.os_taken = set()                      # ports something outside llamaMan holds
        self.run_container = Mock(return_value=(Mock(id="new-cid"), None))
        self.proxies = {}
        free = lambda p: p not in self.os_taken
        for target, value in (
            ("api.instances.save_state", Mock()),
            ("api.instances.is_port_available", free),
            ("core.helpers.is_port_available", free),
            ("api.instances._merge_preset_into_config", lambda _path, config: config),
            ("api.instances._run_container", self.run_container),
            ("api.instances.resolve_llama_endpoint", Mock(return_value=("host", 8080))),
            ("api.instances.wait_for_healthy", Mock(return_value=True)),
            ("api.instances.load_timeout_for", Mock(return_value=1)),
            ("api.instances.get_engine", Mock()),
            ("api.instances.start_idle_proxy",
             lambda i, port, internal: self.proxies.__setitem__(i, (port, internal))),
            ("api.instances.stop_idle_proxy", lambda i: self.proxies.pop(i, None)),
            ("core.runtime_settings.max_models", lambda: self.max_models),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def start(self, inst_id):
        return instances_api.relaunch_inactive_instance(inst_id)


class PortTests(_Case):

    def test_a_stopped_instance_takes_its_old_port_when_free(self):
        _inst("a", "stopped", P0)
        self.assertTrue(self.start("a"))
        self.assertEqual((instances["a"]["port"], instances["a"]["status"]), (P0, "healthy"))
        self.assertEqual(self.run_container.call_args.args[3], P0)

    def test_a_taken_port_moves_it_to_the_next_free_one(self):
        _inst("a", "stopped", P0)
        _inst("b", "healthy", P0)                   # launched on A's port after A stopped
        self.assertTrue(self.start("a"))
        self.assertEqual(instances["a"]["port"], P1)
        self.assertEqual(instances["b"]["port"], P0)
        self.assertEqual(self.run_container.call_args.args[3], P1)

    def test_a_port_held_outside_llamaman_is_skipped(self):
        _inst("a", "stopped", P0)
        self.os_taken.add(P0)
        self.assertTrue(self.start("a"))
        self.assertEqual(instances["a"]["port"], P1)

    def test_a_proxied_instance_gets_both_ports_and_its_listener_back(self):
        _inst("a", "stopped", P0, internal=I0, idle_timeout_min=5)
        _inst("b", "sleeping", P0, internal=I0)     # a sleeper keeps its ports
        self.assertTrue(self.start("a"))
        self.assertEqual((instances["a"]["port"], instances["a"]["_internal_port"]), (P1, I1))
        self.assertEqual(self.proxies["a"], (P1, I1))
        self.assertEqual(self.run_container.call_args.args[3], I1)

    def test_an_instance_without_a_proxy_drops_its_internal_port(self):
        _inst("a", "stopped", P0, internal=I0)      # its proxy setting was turned off
        self.assertTrue(self.start("a"))
        self.assertNotIn("_internal_port", instances["a"])
        self.assertNotIn("a", self.proxies)

    def test_no_free_port_refuses_with_the_reason(self):
        _inst("a", "stopped", P0)
        with patch("api.instances.find_available_port", Mock(return_value=None)):
            _inst("b", "healthy", P0)
            self.assertFalse(self.start("a"))
        self.assertEqual(instances["a"]["status"], "stopped")
        self.assertIn("no free port", instances_api.wake_failed_message("a"))
        self.run_container.assert_not_called()

    def test_a_failed_container_start_gives_the_ports_back(self):
        _inst("a", "stopped", P0, internal=I0, idle_timeout_min=5)
        self.run_container.return_value = (None, "docker said no")
        self.assertFalse(self.start("a"))
        self.assertEqual(instances["a"]["status"], "stopped")
        self.assertNotIn("a", self.proxies)
        self.assertNotIn(P0, instances_api._reserved_ports())

    def test_a_sleeping_instance_keeps_its_port(self):
        _inst("a", "sleeping", P0)
        self.assertTrue(self.start("a"))
        self.assertEqual(instances["a"]["port"], P0)

    def test_a_new_launch_skips_ports_in_the_records(self):
        _inst("a", "sleeping", P0, internal=I0)
        reserved = instances_api._reserved_ports()
        self.assertEqual(reserved, {P0, I0})
        _inst("b", "stopped", P1, internal=I1)
        self.assertEqual(instances_api._reserved_ports(), {P0, I0})


class ModelLimitTests(_Case):

    def test_starting_a_stopped_instance_needs_a_slot(self):
        self.max_models = 1
        _inst("a", "stopped", P0)
        _inst("b", "sleeping", P1)                  # a sleeper holds a slot
        self.assertFalse(self.start("a"))
        self.assertIn("model limit", instances_api.wake_failed_message("a"))
        self.assertIn("Max models loaded at once", instances_api.wake_error("a"))
        self.assertEqual(instances["a"]["status"], "stopped")
        self.run_container.assert_not_called()

    def test_with_a_free_slot_it_starts(self):
        self.max_models = 2
        _inst("a", "stopped", P0)
        _inst("b", "healthy", P1)
        self.assertTrue(self.start("a"))

    def test_waking_a_sleeper_needs_no_new_slot(self):
        self.max_models = 1
        _inst("a", "sleeping", P0)
        self.assertTrue(self.start("a"))

    def test_an_excluded_model_is_not_counted(self):
        self.max_models = 1
        _inst("a", "stopped", P0, exclude_from_max_models=True)
        _inst("b", "healthy", P1)
        self.assertTrue(self.start("a"))

    def test_no_limit(self):
        self.max_models = 0
        _inst("a", "stopped", P0)
        _inst("b", "healthy", P1)
        self.assertTrue(self.start("a"))


class ModelApiTests(_Case):
    """A request by name for a stopped model evicts like a new launch."""

    def test_a_stopped_model_evicts_an_idle_one_to_start(self):
        import api.llamaman as llamaman_api
        self.max_models = 1
        a = _inst("a", "stopped", P0)
        _inst("b", "healthy", P0)
        instances["b"]["_llamaman_managed"] = True
        stopped = []

        def stop(inst_id):
            stopped.append(inst_id)
            instances[inst_id]["status"] = "stopped"
            return True
        storage = Mock()
        storage.get_preset.return_value = {}
        storage.get_settings.return_value = {}
        with patch("api.llamaman._find_model_by_name", return_value={"path": a["model_path"], "name": "a"}), \
             patch("api.llamaman.get_storage", return_value=storage), \
             patch("api.instances.stop_instance_by_id", stop), \
             patch("core.model_alias.resolve_to_path", return_value=a["model_path"]):
            inst, err = llamaman_api._ensure_model_running("a")
        self.assertIsNone(err)
        self.assertEqual(stopped, ["b"])
        self.assertEqual((inst["id"], instances["a"]["status"], instances["a"]["port"]), ("a", "healthy", P0))


def _held_ports():
    """Every port held by an instance that isn't stopped."""
    ports = []
    for inst in instances.values():
        if inst["status"] != "stopped":
            ports.append(inst["port"])
            if inst.get("_internal_port"):
                ports.append(inst["_internal_port"])
    return ports


class ScenarioTests(_Case):
    """Many instances starting, stopping and sleeping, some at the same time."""

    POOL = PORT_RANGE_END - PORT_RANGE_START + 1

    def _start_all(self, ids):
        threads = [threading.Thread(target=self.start, args=(i,)) for i in ids]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def test_parallel_restarts_never_share_a_port(self):
        ids = [f"s{n}" for n in range(8)]
        for i in ids:
            _inst(i, "stopped", P0, idle_timeout_min=5)
        self.run_container.side_effect = lambda *a, **k: (time.sleep(0.02), (Mock(id="c"), None))[1]
        self._start_all(ids)
        held = _held_ports()
        self.assertEqual(len(held), 16)                  # 8 public + 8 internal
        self.assertEqual(len(held), len(set(held)), held)
        self.assertEqual(set(self.proxies), set(ids))

    def test_parallel_restarts_respect_the_model_limit(self):
        self.max_models = 3
        ids = [f"s{n}" for n in range(8)]
        for n, i in enumerate(ids):
            _inst(i, "stopped", P0 + n)
        self._start_all(ids)
        refused = [i for i in ids if instances[i]["status"] == "stopped"]
        self.assertEqual(len(refused), 5)
        for i in refused:
            self.assertIn("model limit", instances_api.wake_failed_message(i))

    def test_a_full_pool_frees_up_when_an_instance_stops(self):
        for n in range(self.POOL):
            _inst(f"r{n}", "healthy", PORT_RANGE_START + n)
        _inst("late", "stopped", P0)
        self.assertFalse(self.start("late"))
        self.assertIn("no free port", instances_api.wake_failed_message("late"))
        instances["r5"]["status"] = "stopped"
        self.assertTrue(self.start("late"))
        self.assertEqual(instances["late"]["port"], PORT_RANGE_START + 5)

    def test_a_sleeper_keeps_its_port_while_others_restart(self):
        _inst("z", "sleeping", P0)
        _inst("y", "stopped", P0)
        self.assertTrue(self.start("y"))
        self.assertEqual(instances["y"]["port"], P1)
        self.assertTrue(self.start("z"))
        self.assertEqual(instances["z"]["port"], P0)

    def test_random_churn_keeps_ports_unique(self):
        rnd = random.Random(160)
        ids = [f"m{n}" for n in range(12)]
        for n, i in enumerate(ids):
            _inst(i, "stopped", P0 + rnd.randrange(4), **({"idle_timeout_min": 5} if n % 2 else {}))
        for _ in range(400):
            i = rnd.choice(ids)
            status, r = instances[i]["status"], rnd.random()
            if status == "stopped":
                self.start(i)
            elif status == "healthy" and r < 0.4:
                instances[i]["status"] = "sleeping"
            elif status == "sleeping" and r < 0.5:
                self.start(i)
            elif r < 0.6:
                instances[i]["status"] = "stopped"
                self.proxies.pop(i, None)
            if rnd.random() < 0.05:                      # something outside llamaMan takes a port
                self.os_taken = {PORT_RANGE_START + rnd.randrange(self.POOL)}
            held = _held_ports()
            self.assertEqual(len(held), len(set(held)), held)
            for inst in instances.values():
                if inst["status"] != "stopped":
                    self.assertTrue(PORT_RANGE_START <= inst["port"] <= PORT_RANGE_END)


if __name__ == "__main__":
    unittest.main()
