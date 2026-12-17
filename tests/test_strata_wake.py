# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Waking a sleeping Strata instance (Qwen4-35B-A3B, .strata and GGUF builds)
through the real relaunch path, with Docker mocked:

- The container is started again with the same setup: no REINSTALL when the
  settings were recorded healthy, so a wake doesn't run setup again.
- A GGUF build gets its work folder (/models) and its shards again, so the
  prepared files from the first launch are found.
- A setup choice changed in the preset while it slept does set up again.
- "Image default" choices stay flag-free across a wake.
- A request to the sleeping instance's port wakes it."""

import io
import json
import os
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

import test_strata_qwen4 as Q  # sets the env defaults first
from test_strata_qwen4 import _WithQwen4, COMPACT, FAM

import api.instances as instances_api
import core.engines.strata as S
from core.state import instances, instances_lock

GGUF = f"/strata/{FAM}-UD-Q4_K_XL"
GGUF_SHARDS = [f"Qwen4-35B-A3B-UD-Q4_K_XL-0000{i}-of-00002.gguf" for i in (1, 2)]


class _WakeCase(_WithQwen4):

    def setUp(self):
        super().setUp()
        with instances_lock:
            saved = dict(instances)
            instances.clear()

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)

        self.client = MagicMock()
        self.client.containers.run.side_effect = lambda **kw: Mock(id=f"cid-{time.monotonic_ns()}")
        self.preset = {}
        setups = os.path.join(self.tmp.name, "strata_setups.json")
        for target, value in (
            ("api.instances.save_state", Mock()),
            ("api.instances.stop_container", Mock()),
            ("api.instances.refresh_gate", Mock()),
            ("api.instances.is_port_available", Mock(return_value=True)),
            ("api.instances._merge_preset_into_config",
             lambda _p, config: {**config, **{k: v for k, v in self.preset.items()}}),
            ("api.instances.resolve_llama_endpoint", Mock(return_value=("host", 8080))),
            ("api.instances.wait_for_healthy", Mock(return_value=True)),
            ("api.instances.get_docker_client", Mock(return_value=self.client)),
            ("api.instances.ensure_docker_network", Mock()),
            ("api.instances._start_log_relay", Mock()),
            ("api.instances.get_vendor", Mock(return_value="nvidia")),
            ("api.instances._apply_gpu_attachment", Mock()),
            ("api.instances.LOGS_DIR", self.tmp.name),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        for obj, name, value in (
            (S.StrataEngine, "_setups_file", lambda _self: setups),
            (S, "_host_path_for_models_subdir", lambda p: p),
            (S, "model_download", lambda *a, **k: None),
        ):
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)

    def sleeping(self, model_path, config):
        """An instance that ran healthy with `config` (its setup recorded by
        on_ready, as after a real first launch) and was then slept."""
        config = {"engine": "strata", "ctx_size": 65536, "idle_timeout_min": 5, **config}
        inst = {"id": "w1", "status": "healthy", "model_path": model_path, "port": 8000,
                "_internal_port": 9000, "container_name": "llamaman-w1", "container_id": "cid-0",
                "started_at": time.time(), "_last_request_at": time.time(),
                "_llamaman_managed": True, "config": config}
        with instances_lock:
            instances["w1"] = inst
        S.StrataEngine().on_ready(dict(inst))
        self.assertTrue(instances_api.sleep_instance_by_id("w1"))
        self.assertEqual(instances["w1"]["status"], "sleeping")
        return inst

    def wake(self):
        self.client.containers.run.reset_mock()
        self.assertTrue(instances_api.relaunch_inactive_instance("w1"))
        self.assertEqual(instances["w1"]["status"], "healthy")
        self.assertEqual(self.client.containers.run.call_count, 1)
        return self.client.containers.run.call_args.kwargs


class StrataBuildWakeTests(_WakeCase):

    def compact_folder(self):
        return self.folder("Qwen4-35B-A3B-Compact.strata", *Q.COMPANIONS)

    def test_kv_changed_while_asleep_sets_up_again(self):
        d = self.compact_folder()
        self.sleeping(COMPACT, {"strata_kv": "",
                                "engine_source_path": os.path.join(d, "Qwen4-35B-A3B-Compact.strata")})
        self.preset = {"strata_kv": "q4_0"}
        env = self.wake()["environment"]
        self.assertEqual((env["KV"], env.get("REINSTALL")), ("q4_0", "1"))

    def test_thinking_changed_while_asleep_needs_no_setup(self):
        d = self.compact_folder()
        self.sleeping(COMPACT, {"thinking_override": "low",
                                "engine_source_path": os.path.join(d, "Qwen4-35B-A3B-Compact.strata")})
        self.preset = {"thinking_override": "xhigh"}
        env = self.wake()["environment"]
        self.assertFalse({"REINSTALL", "EFFORT"} & set(env))
        self.assertEqual(instances["w1"]["config"]["thinking_override"], "xhigh")

    # strata_effort: instances and presets from before #176. The setup on the
    # volume has that effort, so a wake with it unchanged must not set up again.
    def test_wake_starts_the_same_setup_without_reinstalling(self):
        d = self.compact_folder()
        self.sleeping(COMPACT, {"strata_effort": "low", "strata_mtp": "on", "strata_loop": "off",
                                "engine_source_path": os.path.join(d, "Qwen4-35B-A3B-Compact.strata")})
        kw = self.wake()
        env = kw["environment"]
        self.assertNotIn("REINSTALL", env)
        self.assertEqual((env["FAMILY"], env["MODEL"], env["EFFORT"], env["MTP"], env["LOOP"], env["PLE"]),
                         (FAM, "Compact", "low", "on", "off", "q4"))
        self.assertEqual(kw["entrypoint"], ["sh", "-c", S.ENTRY_SCRIPT])
        self.assertEqual(kw["volumes"].get(d), {"bind": S.GGUF_MOUNT, "mode": "rw"})
        self.assertEqual(kw["name"], "llamaman-w1")

    def test_a_choice_changed_while_asleep_sets_up_again(self):
        d = self.compact_folder()
        self.sleeping(COMPACT, {"strata_effort": "low",
                                "engine_source_path": os.path.join(d, "Qwen4-35B-A3B-Compact.strata")})
        self.preset = {"strata_effort": "xhigh"}
        env = self.wake()["environment"]
        self.assertEqual((env["EFFORT"], env.get("REINSTALL")), ("xhigh", "1"))
        # healthy again: recorded, so the next wake doesn't set up again
        self.assertTrue(instances_api.sleep_instance_by_id("w1"))
        self.assertNotIn("REINSTALL", self.wake()["environment"])

    def test_image_defaults_stay_flag_free_across_a_wake(self):
        d = self.compact_folder()
        self.sleeping(COMPACT, {"strata_effort": "", "strata_mtp": "", "strata_loop": "",
                                "engine_source_path": os.path.join(d, "Qwen4-35B-A3B-Compact.strata")})
        env = self.wake()["environment"]
        self.assertNotIn("REINSTALL", env)
        self.assertFalse({"EFFORT", "MTP", "LOOP"} & set(env))

    def test_wake_from_the_download_folder(self):
        # launched from the catalogue: no engine_source_path, llamaman's own folder
        d = self.compact_folder()
        with patch.object(S, "local_shard_dir", return_value=d):
            self.sleeping(COMPACT, {"strata_effort": "high"})
            kw = self.wake()
        self.assertNotIn("REINSTALL", kw["environment"])
        self.assertEqual(kw["volumes"].get(d), {"bind": S.GGUF_MOUNT, "mode": "rw"})


class GgufBuildWakeTests(_WakeCase):

    def test_wake_mounts_the_work_folder_and_shards_again(self):
        lib = os.path.join(self.tmp.name, "unsloth")
        os.makedirs(lib)
        for n in GGUF_SHARDS:
            open(os.path.join(lib, n), "wb").close()
        work = os.path.join(self.tmp.name, "strata", "qwen4-35b-a3b-ud-q4_k_xl")
        src = os.path.join(lib, GGUF_SHARDS[0])
        with patch.object(S, "shards_base_dir", return_value=work):
            self.sleeping(GGUF, {"strata_effort": "high", "strata_mtp": "auto", "engine_source_path": src})
            # what setup prepared on the first launch stays in the work folder
            os.makedirs(work, exist_ok=True)
            open(os.path.join(work, "trunk40-ud-q4_k_xl.gguf"), "wb").close()
            kw = self.wake()
        env, vols = kw["environment"], kw["volumes"]
        self.assertNotIn("REINSTALL", env)
        self.assertNotIn("PLE", env)
        self.assertEqual((env["EFFORT"], env["MTP"], env["GGUF_DIR"]), ("high", "auto", S.GGUF_MOUNT))
        self.assertEqual(vols[work], {"bind": S.GGUF_MOUNT, "mode": "rw"})
        for n in GGUF_SHARDS:
            self.assertEqual(vols[os.path.join(lib, n)], {"bind": f"{S.GGUF_MOUNT}/{n}", "mode": "rw"})
        self.assertTrue(os.path.isfile(os.path.join(work, "trunk40-ud-q4_k_xl.gguf")))


class WakeOnRequestTests(_WakeCase):
    """Through the instance's own proxy port (make_proxy_app), as a client would."""

    def request(self, model):
        import proxy
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}]}).encode()
        environ = {"REQUEST_METHOD": "POST", "PATH_INFO": "/v1/chat/completions", "QUERY_STRING": "",
                   "CONTENT_LENGTH": str(len(body)), "CONTENT_TYPE": "application/json",
                   "wsgi.input": io.BytesIO(body), "HTTP_AUTHORIZATION": ""}
        upstream = MagicMock(status_code=200, reason="OK", headers={"Content-Type": "application/json"})
        upstream.iter_content.return_value = iter([b'{"choices": []}'])
        start = MagicMock()
        with patch("proxy._check_proxy_auth", return_value=False), \
                patch("proxy.request_local_worker", return_value=upstream) as worker, \
                patch("proxy.record_request", return_value=None):
            out = b"".join(proxy.make_proxy_app("w1", 9000, 8000)(environ, start))
        return start.call_args.args[0], out, worker

    def asleep(self):
        d = self.folder("Qwen4-35B-A3B-Compact.strata", *Q.COMPANIONS)
        self.sleeping(COMPACT, {"strata_effort": "low",
                                "engine_source_path": os.path.join(d, "Qwen4-35B-A3B-Compact.strata")})
        self.client.containers.run.reset_mock()

    def test_a_request_wakes_it_and_is_forwarded(self):
        self.asleep()
        for name in (f"strata/{FAM}-Compact", f"{FAM}-Compact"):
            with self.subTest(name=name):
                if instances["w1"]["status"] == "healthy":
                    instances_api.sleep_instance_by_id("w1")
                    self.client.containers.run.reset_mock()
                status, out, worker = self.request(name)
                self.assertTrue(status.startswith("200"), (status, out))
                self.assertEqual(self.client.containers.run.call_count, 1)
                self.assertNotIn("REINSTALL", self.client.containers.run.call_args.kwargs["environment"])
                self.assertEqual(instances["w1"]["status"], "healthy")
                self.assertEqual(worker.call_args.args[0], "http://host:8080/v1/chat/completions")

    def test_another_model_name_does_not_wake_it(self):
        self.asleep()
        status, _, worker = self.request("qwen36-Q8_0")
        self.assertTrue(status.startswith("404"), status)
        self.assertEqual(self.client.containers.run.call_count, 0)
        self.assertEqual(instances["w1"]["status"], "sleeping")
        worker.assert_not_called()

    def test_a_failed_wake_answers_503(self):
        self.asleep()
        with patch("api.instances.wait_for_healthy", Mock(return_value=False)):
            status, out, worker = self.request(f"strata/{FAM}-Compact")
        self.assertTrue(status.startswith("503"), status)
        self.assertIn(b"failed to wake", out)
        worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
