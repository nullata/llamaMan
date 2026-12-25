# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Launch claims are serialized against each other (#179).

A start (fresh launch or wake) claims its ports, its model-limit slot and a
full instance record under _port_claim_lock BEFORE the slow container work
begins. While the claim is pending:

- another start wanting the same port/slot is refused instead of racing;
- the monitor's dead-container checks ignore the record (it has no container
  yet, that's not a crash) until an age backstop expires;
- stop/evict/cancel during the pull wins: the launch tears down its own
  container and does not revive the record;
- a failed idle-proxy bind (werkzeug raises SystemExit; it becomes OSError)
  leaves no container, no record, no gate and no listener.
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
import core.monitoring as monitoring
from config import INTERNAL_PORT_RANGE_START, PORT_RANGE_START
import core.state as core_state
from core.state import instances, instances_lock

P0, P1 = PORT_RANGE_START, PORT_RANGE_START + 1
I0 = INTERNAL_PORT_RANGE_START


def _inst(inst_id, status, port, internal=None, **config):
    inst = {"id": inst_id, "status": status, "model_path": f"/models/{inst_id}.gguf",
            "model_name": f"{inst_id}.gguf", "port": port,
            "container_name": f"llamaman-{inst_id[:8]}",
            "container_id": None if status in ("stopped", "sleeping") else f"cid-{inst_id}",
            "started_at": 1, "_last_request_at": 1,
            "config": {"ctx_size": 4096, **config}}
    if internal:
        inst["_internal_port"] = internal
    instances[inst_id] = inst
    return inst


class _Case(unittest.TestCase):
    """Fakes the slow parts of a launch; nothing real touches Docker or ports."""

    def setUp(self):
        with instances_lock:
            saved = dict(instances)
            instances.clear()
        with core_state._live_claims_lock:
            saved_claims = dict(core_state._live_claims)
            core_state._live_claims.clear()

        # Idle proxies feed _reserved_ports(). No module ever reset this
        # dict, and app.py's import-time boot used to rebind real servers
        # into it from shared test storage (#186 - the "Port 8001 is already
        # in use" flake). Tripwire: if another module leaked one, name it
        # here instead of poisoning a port assertion two classes later.
        from proxy import idle_proxies, idle_proxies_lock

        def _shut(entries):
            for v in entries.values():
                try:
                    v["server"].shutdown()
                    v["server"].server_close()
                except Exception:
                    pass

        with idle_proxies_lock:
            leaked = dict(idle_proxies)
            idle_proxies.clear()
        _shut(leaked)

        def restore():
            with idle_proxies_lock:
                strays = dict(idle_proxies)
                idle_proxies.clear()
            _shut(strays)
            with instances_lock:
                instances.clear()
                instances.update(saved)
            with core_state._live_claims_lock:
                core_state._live_claims.clear()
                core_state._live_claims.update(saved_claims)
        self.addCleanup(restore)
        if leaked:
            self.fail(f"idle proxies leaked from an earlier test: "
                      f"{ {k: (v['proxy_port'], v['internal_port']) for k, v in leaked.items()} }")
        instances_api._wake_errors.clear()

        self.max_models = 0
        self.proxies = {}
        self.run_container = Mock(return_value=(Mock(id="new-cid"), None))
        self.remove_unstarted = Mock()
        self.remove_by_id = Mock()
        for target, value in (
            ("api.instances.save_state", Mock()),
            ("api.instances.is_port_available", lambda *_a, **_k: True),
            ("core.helpers.is_port_available", lambda *_a, **_k: True),
            ("api.instances._merge_preset_into_config", lambda _path, config: config),
            ("api.instances._run_container", self.run_container),
            ("api.instances._remove_unstarted_container", self.remove_unstarted),
            ("api.instances._remove_container_by_id", self.remove_by_id),
            ("api.instances.resolve_llama_endpoint", Mock(return_value=("host", 8080))),
            ("api.instances.wait_for_healthy", Mock(return_value=True)),
            ("api.instances.load_timeout_for", Mock(return_value=1)),
            ("api.instances.start_idle_proxy",
             lambda i, port, internal: self.proxies.__setitem__(i, (port, internal))),
            ("api.instances.stop_idle_proxy", lambda i: self.proxies.pop(i, None)),
            ("core.runtime_settings.max_models", lambda: self.max_models),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def gated_run_container(self):
        """A _run_container that parks inside until released: the launch that
        enters it is mid-pull, claim pending, container not back yet."""
        entered = threading.Event()
        release = threading.Event()

        def fake(*_args, **_kwargs):
            entered.set()
            release.wait(5)
            return Mock(id="new-cid"), None
        self.run_container.side_effect = fake
        return entered, release

    def launch_in_flight(self, port, **kw):
        """Start a launch on a thread; returns (thread, box) where box gets
        inst/err when it finishes. Call self._release() to let it finish."""
        entered, release = self.gated_run_container()
        self._release = release.set
        box = {}

        def go():
            box["inst"], box["err"] = instances_api.launch_instance(
                model_path="/models/race.gguf", port=port, ctx_size=4096, **kw)
        t = threading.Thread(target=go)
        t.start()
        self.assertTrue(entered.wait(5), "launch never reached _run_container")

        # Join before the state restore in cleanup (LIFO: this runs first),
        # with a longer budget than the gate's own 5s wait so a slow run
        # cannot let this thread write into the NEXT test (#186).
        def finish():
            release.set()
            t.join(15)
            self.assertFalse(t.is_alive(), "parked launch thread outlived the test")
        self.addCleanup(finish)
        return t, box


class ClaimRaceTests(_Case):

    def test_launch_vs_launch_same_port_one_wins_cleanly(self):
        t, box = self.launch_in_flight(P0)

        inst, err = instances_api.launch_instance(
            model_path="/models/other.gguf", port=P0, ctx_size=4096)
        self.assertIsNone(inst)
        self.assertIn("already in use", err or "")
        self.assertEqual(self.run_container.call_count, 1)  # only the winner got that far

        self._release()  # let the parked launch finish normally
        t.join(5)
        self.assertIsNone(box["err"])
        self.assertEqual(instances[box["inst"]["id"]]["status"], "starting")

    def test_launch_vs_launch_same_model_single_instance(self):
        """A single-instance-per-model engine must reject the second launch even
        though the first is still mid-pull (placeholder visible to the check)."""
        _t, _box = self.launch_in_flight(P0)
        with patch("api.instances.get_engine") as ge:
            eng = Mock()
            eng.name = "testeng"
            eng.capabilities = {"single_instance_per_model": True}
            eng.owns_model_path.return_value = True
            eng.canonical_model_path.side_effect = lambda p: p
            eng.launch_blocker.return_value = None
            eng.enforce_capabilities.side_effect = lambda d, p: d
            eng.option_keys = []
            eng.records_web_hosts = False
            eng.default_image.return_value = "img"
            eng.label = "testeng"
            eng.display_name.side_effect = lambda p: os.path.basename(p)
            ge.return_value = eng
            inst, err = instances_api.launch_instance(
                model_path="/models/race.gguf", port=P1, ctx_size=4096)
        self.assertIsNone(inst)
        self.assertIn("already has an instance", err or "")

    def test_launch_vs_model_limit(self):
        self.max_models = 1
        _t, _box = self.launch_in_flight(P0)
        _inst("a", "stopped", P1)
        self.assertFalse(instances_api.relaunch_inactive_instance("a"))
        self.assertEqual(instances["a"]["status"], "stopped")
        self.assertIn("model limit", instances_api.wake_failed_message("a"))
        self.run_container.assert_called_once()  # only the racing launch

    def test_launch_vs_wake_same_port(self):
        _inst("a", "stopped", P0, internal=I0, idle_timeout_min=5)
        _t, _box = self.launch_in_flight(P0)
        # Wake claims a port too, under the same lock: P0 is taken, so it must
        # either move to P1 or refuse - never double-claim.
        self.assertTrue(instances_api.relaunch_inactive_instance("a"))
        self.assertNotEqual(instances["a"]["port"], P0)
        self.assertEqual(instances["a"]["port"], P1)

    def test_placeholder_shape_survives_ui_reads(self):
        """While a launch is parked mid-pull its record has the full shape:
        logs endpoint, web_ui links and the proxy's starting-branch reads all
        find their fields."""
        t, box = self.launch_in_flight(P0, idle_timeout_min=5)
        with instances_lock:
            pending = [i for i in instances.values() if i.get("_claim_token")]
        self.assertEqual(len(pending), 1)
        rec = pending[0]
        for field in ("log_file", "container_name", "_server_host", "_server_port",
                      "_internal_port", "config", "stats", "port"):
            self.assertIn(field, rec)

    def test_bind_failure_leaves_nothing_behind(self):
        """Proxy bind fails at claim time: no container was ever run, no
        record, gate or listener survives."""
        p = patch("api.instances.start_idle_proxy",
                  side_effect=OSError(98, "Port 8000 is already in use"))
        p.start()
        self.addCleanup(p.stop)
        inst, err = instances_api.launch_instance(
            model_path="/models/x.gguf", port=P0, ctx_size=4096, idle_timeout_min=5)
        self.assertIsNone(inst)
        self.assertIn("already in use", err or "")
        self.run_container.assert_not_called()
        with instances_lock:
            self.assertEqual(list(instances.keys()), [])
        self.assertNotIn(P0, instances_api._reserved_ports())

    def test_crash_during_pull_cleans_everything(self):
        entered = threading.Event()

        def boom(*_a, **_k):
            entered.set()
            raise KeyboardInterrupt  # a BaseException like werkzeug's SystemExit

        self.run_container.side_effect = boom
        with instances_lock:
            ids_before = set(instances)
        with self.assertRaises(KeyboardInterrupt):
            instances_api.launch_instance(model_path="/models/x.gguf", port=P0,
                                          ctx_size=4096, idle_timeout_min=5)
        with instances_lock:
            self.assertEqual(set(instances), ids_before)
        self.assertNotIn(P0, instances_api._reserved_ports())
        self.assertEqual(self.proxies, {})
        self.remove_unstarted.assert_called_once()

    def test_stop_during_pull_wins_launch_removes_its_container(self):
        t, box = self.launch_in_flight(P0, idle_timeout_min=5)
        with instances_lock:
            inst_id = [iid for iid, i in instances.items() if i.get("_claim_token")][0]
        self.assertTrue(instances_api.stop_instance_by_id(inst_id))
        # Any later container run would get late-cid; the parked one still
        # returns new-cid once it's let go.
        self.run_container.side_effect = None
        self.run_container.return_value = (Mock(id="late-cid"), None)
        # Let the parked launch go. Without this it sat out the gate's own 5s
        # timer while this join waited 5s too, and a slow run lost the race.
        self._release()
        t.join(5)
        self.assertFalse(t.is_alive(), "the launch didn't finish")
        self.assertIsNotNone(box["err"])
        self.assertEqual(instances[inst_id]["status"], "stopped")
        self.assertNotEqual(instances[inst_id].get("container_id"), "late-cid")
        # The launcher discards its own container by id, never by name: after
        # a takeover a name lookup could find the winner's container (#179).
        self.remove_by_id.assert_called_once_with("new-cid")
        self.remove_unstarted.assert_not_called()
        self.assertEqual(self.proxies, {})


class MonitorCarveOutTests(_Case):

    def _pending(self):
        _inst("p", "starting", P0, internal=I0)
        instances["p"]["stats"] = {"crash_count": 0}
        import core.state
        inst = instances["p"]
        inst["_claim_token"] = core.state._new_claim("p")
        return inst

    def test_dead_check_ignores_pending(self):
        self._pending()
        with patch("core.monitoring.is_container_running", return_value=False):
            self.assertFalse(monitoring._is_container_dead(instances["p"]))

    def test_dead_check_fires_once_the_starting_thread_is_done(self):
        # Liveness is the registry, not a clock: a long image pull keeps its
        # claim while the thread works, and it stops being excused only when
        # the thread ends its claim (its finally).
        inst = self._pending()
        with patch("core.monitoring.is_container_running", return_value=False):
            self.assertFalse(monitoring._is_container_dead(inst))
        core_state._end_claim(inst["id"], inst["_claim_token"])
        with patch("core.monitoring.is_container_running", return_value=False):
            self.assertTrue(monitoring._is_container_dead(inst))

    def test_stale_cleanup_leaves_pending_alone(self):
        self._pending()
        with patch("core.monitoring.is_container_running", return_value=False), \
             patch("core.monitoring.save_state", Mock()):
            monitoring._run_stale_record_cleanup()
        self.assertEqual(instances["p"]["status"], "starting")
        self.assertEqual(instances["p"]["stats"].get("crash_count", 0), 0)

    def test_pending_counts_toward_limit_but_is_never_evicted(self):
        self._pending()
        self.assertEqual(instances_api._count_running_chat_instances(), 1)
        self.assertNotIn("p", [i["id"] for i in instances_api._get_lru_chat_instances()])


class AdoptOrphanCarveOutTests(_Case):

    def test_pending_launch_container_is_not_adopted_or_stopped(self):
        _inst("pend", "starting", P0)
        import core.state
        instances["pend"]["_claim_token"] = core.state._new_claim("pend")
        instances["pend"]["container_name"] = "llamaman-pend"

        c = Mock()
        c.id = "not-yet-tracked"
        c.labels = {"llamaman.instance_id": "pend",
                    "llamaman.model_path": "/models/pend.gguf",
                    "llamaman.port": str(P0), "llamaman.config": "{}"}
        import core.state
        stopped = Mock()
        with patch("core.helpers.list_llama_containers", return_value=[c]), \
             patch.object(core.state, "stop_container", stopped), \
             patch.object(core.state, "start_container_log_relay", Mock()):
            core.state.adopt_orphans()
        stopped.assert_not_called()
        self.assertNotIn("not-yet-tracked",
                         [i.get("container_id") for i in instances.values()])


class RestartRouteTests(_Case):
    """POST /restart against a concurrent wake, and restore-on-failure."""

    def _client(self):
        from flask import Flask
        app = Flask(__name__)
        app.register_blueprint(instances_api.bp)
        return app.test_client()

    def test_restart_during_an_in_flight_wake_is_refused(self):
        _inst("a", "stopped", P0)
        entered = threading.Event()
        release = threading.Event()

        def slow(*_a, **_k):
            entered.set()
            release.wait(10)
            return Mock(id="wake-cid"), None
        self.run_container.side_effect = slow

        w = threading.Thread(target=instances_api.relaunch_inactive_instance, args=("a",))
        w.start()
        self.assertTrue(entered.wait(5), "wake never reached _run_container")
        try:
            resp = self._client().post("/api/instances/a/restart", json={})
            self.assertEqual(resp.status_code, 409)
            self.assertIn("already starting", resp.get_json()["error"])
            self.assertEqual(self.run_container.call_count, 1)  # no second container
        finally:
            release.set()
            w.join(10)

    def test_restart_failure_restores_sleeping_as_stopped_when_port_taken(self):
        _inst("a", "sleeping", P0, internal=I0, idle_timeout_min=5)
        _inst("b", "healthy", P0)                 # took A's public port meanwhile
        self.run_container.return_value = (None, "docker said no")
        resp = self._client().post("/api/instances/a/restart", json={})
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(instances["a"]["status"], "stopped")
        self.assertNotIn("a", self.proxies)


class PlaceholderProxyReadTests(_Case):
    """A claim placeholder answers the proxy's starting branch and /logs
    without a 500: those paths read fields a bare skeleton would miss."""

    def test_logs_and_proxy_reads_on_a_pending_record(self):
        _inst("p", "starting", P0, internal=I0)
        inst = instances["p"]
        import core.state
        inst["_claim_token"] = core.state._new_claim("p")
        inst["log_file"] = os.path.join(REPO_ROOT, "test-logs", "p.log")
        inst["_server_host"] = "localhost"
        inst["_server_port"] = I0
        inst["stats"] = {"crash_count": 0}
        os.makedirs(os.path.join(REPO_ROOT, "test-logs"), exist_ok=True)
        open(inst["log_file"], "w").close()
        from flask import Flask
        app = Flask(__name__)
        app.register_blueprint(instances_api.bp)
        resp = app.test_client().get("/api/instances/p/logs")
        self.assertEqual(resp.status_code, 200)
        # The proxy's starting-branch reads (host/port fields) resolve:
        from core.state import _claim_is_pending
        self.assertTrue(_claim_is_pending(inst))
        self.assertIn("_server_host", inst)
        self.assertIn("_server_port", inst)

class LiveClaimRegistryTests(_Case):
    """The consultant's gate-3 scenarios: a loser's cleanup must never touch
    a winner's resources, and a second start of the same id must wait for
    the first start's cleanup to finish."""

    def test_stop_during_pull_then_same_id_wake_refused_until_cleanup(self):
        t, box = self.launch_in_flight(P0)
        inst_id = list(instances.keys())[0]
        entered = threading.Event()

        def wake_attempt():
            entered.set()
            return instances_api._claim_for_restart(inst_id, {})

        # Stop the placeholder out from under the launcher (stop clears the
        # record's token but the registry still lists this start).
        with instances_lock:
            inst = instances[inst_id]
            inst["status"] = "stopped"
            inst.pop("_claim_token", None)
        # While the launcher is still in _run_container (registry live), a
        # wake of the same id is refused: same container name, same cleanup.
        reason, _tok = instances_api._claim_for_restart(inst_id, {})
        self.assertEqual(reason, "a previous start of this instance is still finishing")
        self._release()
        t.join(5)
        # The loser cleaned up by id, not by name, and did not kill the
        # winner's listener/gate (there is no winner's record: ours gone).
        self.assertTrue(box["err"])
        self.assertTrue(box["err"].startswith("instance"))
        self.remove_by_id.assert_called_once_with("new-cid")
        self.remove_unstarted.assert_not_called()
        # Now the registry is free: a wake of the same id may proceed.
        self.assertFalse(core_state._claim_is_live_for(inst_id))

    def test_loser_keeps_winner_listener_and_gate(self):
        # After a stop, a NEW start took over the id (record carries a foreign
        # token). The loser's release must not stop the winner's listener.
        t, box = self.launch_in_flight(P0)
        inst_id = list(instances.keys())[0]
        my_token = core_state._claim_owner(inst_id)
        with instances_lock:
            inst = instances[inst_id]
            inst["status"] = "starting"
            inst["_claim_token"] = "winner-token"   # takeover
        self.proxies[inst_id] = (P0, I0)            # the winner's listener
        self._release()
        t.join(5)
        self.assertTrue(box["err"])
        self.assertIn(inst_id, self.proxies)       # winner's listener untouched
        with instances_lock:
            self.assertEqual(instances[inst_id]["_claim_token"], "winner-token")
        # The loser ended its own registry entry (my token gone, winner's none).
        self.assertNotEqual(core_state._claim_owner(inst_id), my_token)

    def test_sleeping_wake_stop_during_pull_stays_stopped_no_listener(self):
        # A sleeping instance's wake is a claim too: stop mid-pull must win -
        # record stays stopped, no container_id, no listener revived.
        _inst("s", "sleeping", P0, internal=I0)
        self.proxies["s"] = (P0, I0)               # sleeping keeps its listener
        entered, release = self.gated_run_container()
        t = threading.Thread(target=instances_api.relaunch_inactive_instance, args=("s",))
        t.start()
        self.assertTrue(entered.wait(5))
        instances_api.stop_instance_by_id("s")
        release.set()
        t.join(5)
        self.assertEqual(instances["s"]["status"], "stopped")
        self.assertIsNone(instances["s"].get("container_id"))
        self.assertNotIn("s", self.proxies)
        # The wake discarded its container by id, never by name.
        self.remove_by_id.assert_called_once_with("new-cid")
        self.assertFalse(core_state._claim_is_live_for("s"))

    def test_two_concurrent_ui_launches_at_limit_one_wins(self):
        # max_models=1, eviction-enforced admin UI: both routes see room, but
        # only one claim takes the slot - the claim-time limit check catches
        # the second ("enforce", not "confirmed").
        self.max_models = 1
        _inst("busy", "healthy", P0)               # the one allowed slot? no: full
        # Make room exactly: max 1 with the busy one excluded from the limit.
        instances["busy"]["config"]["exclude_from_max_models"] = True
        entered = threading.Event()
        release = threading.Event()

        def fake(*_a, **_k):
            entered.set()
            release.wait(5)
            return Mock(id="new-cid"), None
        self.run_container.side_effect = fake

        box1, box2 = {}, {}

        def go(box, port):
            box["inst"], box["err"] = instances_api.launch_instance(
                model_path="/models/race.gguf", port=port, ctx_size=4096)
        t1 = threading.Thread(target=go, args=(box1, P1))
        t2 = threading.Thread(target=go, args=(box2, P1 + 10))
        t1.start()
        self.assertTrue(entered.wait(5), "first launch never reached _run_container")
        t2.start()                       # second: reaches the claim-time limit check
        release.set()
        t1.join(5); t2.join(5)
        # Exactly one succeeded:
        errs = [box for box in (box1, box2) if box.get("err")]
        oks = [box for box in (box1, box2) if box.get("inst") is not None]
        self.assertEqual(len(oks), 1)
        self.assertEqual(len(errs), 1)
        self.assertIn("model limit is reached", errs[0]["err"])

if __name__ == "__main__":
    unittest.main()
