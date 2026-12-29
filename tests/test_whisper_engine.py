# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Tests for the whisper.cpp engine (core/engines/whisper.py, #227).

whisper.cpp's whisper-server transcribes uploaded audio, one model per
container like llama-server. It runs on any node: the GPU image for the
node's GPU, or the CPU image (ghcr.io/ggml-org/whisper.cpp:main) on a node
without one or for an instance launched CPU only. These tests pin the
engine's description, the image per node, the container spec, its launch
options and what it reports to the memory check.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import config
import api.images as images_api
import api.instances as instances_api
from core.engines import ENGINES, describe_engines, page_engines, validate_launch

REPO = "ghcr.io/ggml-org/whisper.cpp"
MODEL = os.path.join(config.MODELS_DIR, "whisper", "ggml-base.bin")


def _whisper():
    eng = ENGINES.get("whisper")
    if eng is None:
        raise AssertionError("there is no whisper engine")
    return eng


def _spec(config_extra=None, vendor="cuda", cores=32, model_path=MODEL):
    """The containers.run kwargs for a whisper instance on a node with this GPU."""
    cfg = {"engine": "whisper", **(config_extra or {})}
    fake = Mock()
    fake.id = "cid"
    client = Mock()
    client.containers.run.return_value = fake
    with patch("api.instances.get_docker_client", return_value=client), \
         patch("api.instances.ensure_docker_network"), \
         patch("api.instances._start_log_relay"), \
         patch("api.instances.get_vendor", return_value=vendor), \
         patch("core.gpu.get_vendor", return_value=vendor), \
         patch("core.gpu.resolve_render_gids", return_value=[44, 107]), \
         patch("core.engines.whisper.node_cores", return_value=cores):
        _c, err = instances_api._run_container("inst-1", "llamaman-inst-1", model_path,
                                               9001, cfg, "/tmp/x.log")
    if err:
        raise AssertionError(err)
    return client.containers.run.call_args.kwargs


def _flag(args, name):
    """The value after `name` in a command line, or None."""
    return args[args.index(name) + 1] if name in args else None


class DescriptionTests(unittest.TestCase):

    def test_it_is_an_engine_named_whisper_cpp(self):
        eng = _whisper()
        self.assertEqual(eng.label, "whisper.cpp")
        self.assertEqual(eng.static_description()["server_label"], "whisper-server")
        self.assertFalse(eng.static_description()["default"])

    def test_the_page_gets_its_fields_and_options(self):
        _whisper()
        (d,) = [e for e in page_engines() if e["name"] == "whisper"]
        self.assertEqual(d["option_keys"], ["whisper_cpu_only", "whisper_threads", "whisper_language"])
        for field in ("image", "gpu_devices", "memory_limit", "idle_timeout_min",
                      "max_concurrent", "max_queue_depth", "auto_restart_on_crash",
                      "whisper_cpu_only", "whisper_threads", "whisper_language"):
            self.assertIn(field, d["launch_fields"])
        for field in ("ctx_size", "n_gpu_layers", "threads", "flash_attn", "spec_enabled"):
            self.assertNotIn(field, d["launch_fields"])

    def test_the_page_gets_its_languages_and_its_cpu_image(self):
        from core.engines.whisper import LANGUAGES
        _whisper()
        (d,) = [e for e in page_engines() if e["name"] == "whisper"]
        self.assertEqual(set(d.get("languages") or ()), set(LANGUAGES))
        self.assertEqual(len(d["languages"]), len(LANGUAGES))
        self.assertEqual(d.get("cpu_image"), f"{REPO}:main")

    def test_it_runs_one_request_at_a_time(self):
        caps = _whisper().capabilities
        self.assertEqual(caps["max_concurrency"], 1)
        self.assertFalse(caps["virtual_models"])
        self.assertFalse(caps["supports_embeddings"])

    def test_every_node_can_run_it(self):
        _whisper()
        for vendor in ("cuda", "rocm", "intel", "vulkan", None):
            (d,) = [e for e in describe_engines(vendor) if e["name"] == "whisper"]
            self.assertTrue(d["available"], vendor)

    def test_its_own_page_is_linked(self):
        self.assertEqual(_whisper().web_ui_path({}), "/")


class ImageTests(unittest.TestCase):

    def _default(self, vendor):
        with patch("core.gpu.get_vendor", return_value=vendor):
            return _whisper().default_image()

    def test_the_image_for_each_node(self):
        self.assertEqual(self._default("cuda"), f"{REPO}:main-cuda")
        # No ROCm image is published; AMD runs the Vulkan one.
        self.assertEqual(self._default("rocm"), f"{REPO}:main-vulkan")
        self.assertEqual(self._default("vulkan"), f"{REPO}:main-vulkan")
        self.assertEqual(self._default("intel"), f"{REPO}:main-intel")
        self.assertEqual(self._default(None), f"{REPO}:main")

    def test_a_gpu_node_offers_its_gpu_image_and_the_cpu_one(self):
        with patch("core.gpu.get_vendor", return_value="cuda"):
            self.assertEqual(_whisper().node_images(), [f"{REPO}:main-cuda", f"{REPO}:main"])
        with patch("core.gpu.get_vendor", return_value=None):
            self.assertEqual(_whisper().node_images(), [f"{REPO}:main"])


class DockerImagesTests(unittest.TestCase):

    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(images_api.bp)
        self.client = app.test_client()
        tracked = {"images": [{"name": "ghcr.io/ggml-org/llama.cpp:server-cuda"},
                              {"name": f"{REPO}:main", "engine": "whisper", "last_pulled_at": 5}]}
        self.patches = [
            patch("config.STRATA_ENABLED", False),
            patch("api.images._read_docker_images", return_value=json.loads(json.dumps(tracked))),
            patch("api.images._get_image_local_info", return_value={"present": True}),
            patch("core.gpu.get_vendor", return_value="cuda"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def test_whisper_is_listed_with_the_images_this_node_can_use(self):
        data = self.client.get("/api/images").get_json()
        found = [e for e in data["engine_images"] if e["engine"] == "whisper"]
        self.assertEqual(len(found), 1, "whisper.cpp is not in Docker Images")
        (w,) = found
        self.assertEqual(w["label"], "whisper.cpp")
        self.assertEqual(w["default_image"], f"{REPO}:main-cuda")
        self.assertEqual([i["name"] for i in w["images"]], [f"{REPO}:main-cuda", f"{REPO}:main"])
        self.assertEqual([p["name"] for p in w["pulled"]], [f"{REPO}:main"])

    def test_the_images_this_node_can_use_say_whether_they_are_here(self):
        # Pulled outside llamaMan or not at all, they are still listed.
        local = {f"{REPO}:main": {"present": True, "size_mb": 310}}
        with patch("api.images._get_image_local_info", side_effect=lambda n: local.get(n, {"present": False})):
            data = self.client.get("/api/images").get_json()
        (w,) = [e for e in data["engine_images"] if e["engine"] == "whisper"]
        self.assertEqual([(i["name"], i["present"]) for i in w["images"]],
                         [(f"{REPO}:main-cuda", False), (f"{REPO}:main", True)])
        self.assertEqual(w["images"][1]["size_mb"], 310)
        self.assertEqual(w["images"][1]["last_pulled_at"], 5, "the pulled record's details are kept")

    def test_pulling_a_whisper_image_records_it_for_whisper(self):
        with patch("api.images._trigger_pull", return_value=True) as pull:
            resp = self.client.post("/api/images/pull", json={"image": f"{REPO}:main", "engine": "whisper"})
        self.assertLess(resp.status_code, 300, resp.get_json())
        self.assertEqual(pull.call_args.args, (f"{REPO}:main", "whisper"))


class ContainerSpecTests(unittest.TestCase):

    def test_nvidia_node(self):
        kw = _spec(vendor="cuda")
        self.assertEqual(kw["image"], f"{REPO}:main-cuda")
        self.assertEqual(kw["entrypoint"], ["whisper-server"])
        args = kw["command"]
        self.assertEqual(_flag(args, "--host"), "0.0.0.0")
        self.assertEqual(_flag(args, "--port"), "8080")
        self.assertEqual(_flag(args, "-m"), MODEL)
        self.assertIn("--convert", args)
        self.assertEqual(_flag(args, "--tmp-dir"), "/tmp")
        self.assertEqual(_flag(args, "--inference-path"), "/v1/audio/transcriptions")
        self.assertEqual(_flag(args, "-l"), "auto")
        self.assertNotIn("--no-gpu", args)
        self.assertIn("device_requests", kw)
        self.assertEqual(kw["ports"], {8080: 9001})
        self.assertEqual(kw["volumes"][config.HOST_MODELS_DIR], {"bind": config.MODELS_DIR, "mode": "ro"})

    def test_amd_node_runs_the_vulkan_image_on_its_devices(self):
        kw = _spec(vendor="rocm")
        self.assertEqual(kw["image"], f"{REPO}:main-vulkan")
        self.assertIn("devices", kw)
        self.assertNotIn("device_requests", kw)
        self.assertNotIn("--no-gpu", kw["command"])

    def test_intel_node(self):
        kw = _spec(vendor="intel")
        self.assertEqual(kw["image"], f"{REPO}:main-intel")
        self.assertIn("devices", kw)
        self.assertNotIn("device_requests", kw)

    def test_a_node_without_a_gpu_runs_on_cpu(self):
        kw = _spec(vendor=None)
        self.assertEqual(kw["image"], f"{REPO}:main")
        self.assertIn("--no-gpu", kw["command"])
        self.assertNotIn("device_requests", kw)
        self.assertNotIn("devices", kw)

    def test_cpu_only_on_a_gpu_node(self):
        # The CUDA image won't start without a GPU (libcuda is missing), so a
        # CPU-only instance gets the CPU image and no GPU.
        kw = _spec({"whisper_cpu_only": True}, vendor="cuda")
        self.assertEqual(kw["image"], f"{REPO}:main")
        self.assertIn("--no-gpu", kw["command"])
        self.assertNotIn("device_requests", kw)
        self.assertNotIn("devices", kw)

    def test_a_chosen_image_is_kept(self):
        kw = _spec({"image": "my/whisper:dev"}, vendor="cuda")
        self.assertEqual(kw["image"], "my/whisper:dev")
        self.assertEqual(_spec({"image": "my/whisper:dev", "whisper_cpu_only": True})["image"], "my/whisper:dev")

    def test_its_own_images_follow_cpu_only(self):
        # A config records the image it ran (a restart reuses it), and a
        # preset may switch CPU only since: whisper.cpp's own images follow
        # the switch, so CPU only never runs the CUDA image (it can't start).
        self.assertEqual(_spec({"image": f"{REPO}:main-cuda", "whisper_cpu_only": True})["image"], f"{REPO}:main")
        self.assertEqual(_spec({"image": f"{REPO}:main", "whisper_cpu_only": False})["image"], f"{REPO}:main-cuda")
        self.assertEqual(_spec({"image": f"{REPO}:main-vulkan"}, vendor="rocm")["image"], f"{REPO}:main-vulkan")
        self.assertEqual(_spec({"image": f"{REPO}:main-cuda"}, vendor=None)["image"], f"{REPO}:main")

    def test_a_launch_records_the_image_it_runs(self):
        from core.state import instances, instances_lock
        with instances_lock:
            saved = dict(instances)
        self.addCleanup(lambda: (instances.clear(), instances.update(saved)))
        fake = Mock()
        fake.id = "cid"
        for port, (opts, image) in enumerate(
                (({"whisper_cpu_only": True}, f"{REPO}:main"), ({}, f"{REPO}:main-cuda")), start=8000):
            with instances_lock:
                instances.clear()
            with self.subTest(opts=opts), \
                 patch("api.instances.save_state"), \
                 patch("api.instances._run_container", return_value=(fake, None)), \
                 patch("api.instances.is_port_available", return_value=True), \
                 patch("api.instances._publish_cluster_heartbeat_safe"), \
                 patch("core.gpu.get_vendor", return_value="cuda"):
                inst, err = instances_api.launch_instance(
                    model_path=MODEL, port=port, engine="whisper",
                    engine_options={"whisper_cpu_only": False, "whisper_threads": 0,
                                    "whisper_language": "auto", **opts})
                self.assertIsNone(err)
                self.assertEqual(inst["config"]["image"], image)

    def test_its_temp_folder_is_in_memory(self):
        # whisper-server writes each upload and ffmpeg's WAV there, and keeps
        # one ffmpeg can't read: recordings stay off the disk (#227).
        for vendor in ("cuda", "rocm", None):
            with self.subTest(vendor=vendor):
                kw = _spec(vendor=vendor)
                self.assertIn(_flag(kw["command"], "--tmp-dir"), kw.get("tmpfs") or {})

    def test_threads_default_to_half_the_nodes_cores(self):
        self.assertEqual(_flag(_spec(cores=32)["command"], "-t"), "16")
        self.assertEqual(_flag(_spec(cores=1)["command"], "-t"), "1")
        self.assertEqual(_flag(_spec({"whisper_threads": 6}, cores=32)["command"], "-t"), "6")

    def test_the_language_is_passed(self):
        self.assertEqual(_flag(_spec({"whisper_language": "de"})["command"], "-l"), "de")

    def test_the_model_path_is_one_argument(self):
        path = os.path.join(config.MODELS_DIR, "my models", "ggml-base.bin")
        self.assertEqual(_flag(_spec(model_path=path)["command"], "-m"), path)


class OptionTests(unittest.TestCase):

    def _parse(self, body):
        return _whisper().parse_options(body, MODEL)

    def test_defaults(self):
        self.assertEqual(self._parse({}), ({"whisper_cpu_only": False, "whisper_threads": 0,
                                            "whisper_language": "auto"}, None))

    def test_values_are_tidied(self):
        opts, err = self._parse({"whisper_cpu_only": True, "whisper_threads": "8",
                                 "whisper_language": " DE "})
        self.assertIsNone(err)
        self.assertEqual(opts, {"whisper_cpu_only": True, "whisper_threads": 8, "whisper_language": "de"})

    def test_whispers_language_codes(self):
        for code in ("en", "haw", "yue", "auto"):
            self.assertIsNone(self._parse({"whisper_language": code})[1], code)

    def test_bad_values_are_refused(self):
        for body, field in (({"whisper_threads": -1}, "whisper_threads"),
                            ({"whisper_threads": "abc"}, "whisper_threads"),
                            ({"whisper_threads": 1.5}, "whisper_threads"),
                            ({"whisper_language": "xx"}, "whisper_language"),
                            ({"whisper_language": "english"}, "whisper_language")):
            _opts, err = self._parse(body)
            self.assertIsNotNone(err, body)
            self.assertIn(field, err)

    def test_llamacpp_fields_are_refused(self):
        _whisper()
        _name, _opts, err = validate_launch({"engine": "whisper", "n_gpu_layers": 20}, MODEL, "cuda")
        self.assertIsNotNone(err)
        self.assertIn("n_gpu_layers", err)

    def test_a_launch_passes_validation(self):
        _whisper()
        name, opts, err = validate_launch({"engine": "whisper", "whisper_threads": 4}, MODEL, None)
        self.assertIsNone(err)
        self.assertEqual(name, "whisper")
        self.assertEqual(opts["whisper_threads"], 4)

    def test_max_concurrent_is_one(self):
        cfg = _whisper().enforce_capabilities({"max_concurrent": 4})
        self.assertEqual(cfg["max_concurrent"], 1)


class MemoryTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.model = os.path.join(self.tmp, "ggml-base.bin")
        with open(self.model, "wb") as f:
            f.truncate(150_000_000)

    def tearDown(self):
        os.remove(self.model)
        os.rmdir(self.tmp)

    def _memory(self, cfg, vendor="cuda"):
        with patch("core.gpu.get_vendor", return_value=vendor):
            return _whisper().model_memory(self.model, cfg)

    def test_on_a_gpu_it_needs_the_model_file(self):
        self.assertEqual(self._memory({}), 150_000_000)

    def test_on_cpu_it_needs_no_gpu_memory(self):
        self.assertEqual(self._memory({"whisper_cpu_only": True}), 0)
        self.assertEqual(self._memory({}, vendor=None), 0)

    def test_a_missing_file_is_unknown(self):
        with patch("core.gpu.get_vendor", return_value="cuda"):
            self.assertIsNone(_whisper().model_memory(os.path.join(self.tmp, "nope.bin"), {}))


if __name__ == "__main__":
    unittest.main()
