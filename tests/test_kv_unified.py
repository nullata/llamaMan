# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""KV Unified launch option (#161).

auto passes nothing (llama.cpp turns unified on when the slot count is auto),
on passes --kv-unified, off passes --no-kv-unified. A kv-unified flag already
in Extra Args wins. Configs and presets without the key stay on auto."""

import inspect
import os
import re
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.instances as instances_api
import api.presets as presets_api
from core.engines.base import LLAMACPP_ONLY_FIELDS
from core.helpers import build_llama_cmd, normalize_kv_unified
from core.state import instances, instances_lock

KV_FLAGS = {"-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"}


def _cmd(**config):
    return build_llama_cmd("/models/m.gguf", 8080, config)


class NormalizeTests(unittest.TestCase):

    def test_values(self):
        for raw, want in (("on", "on"), ("off", "off"), ("auto", "auto"), (" ON ", "on"),
                          (True, "on"), (False, "off"), (None, "auto"), ("", "auto"),
                          ("yes", "auto"), (1, "auto")):
            self.assertEqual(normalize_kv_unified(raw), want, raw)


class CommandTests(unittest.TestCase):

    def test_auto_or_missing_passes_nothing(self):
        for config in ({}, {"kv_unified": "auto"}, {"kv_unified": "junk"}):
            self.assertFalse(KV_FLAGS & set(_cmd(**config)), config)

    def test_on_and_off(self):
        self.assertIn("--kv-unified", _cmd(kv_unified="on"))
        self.assertNotIn("--no-kv-unified", _cmd(kv_unified="on"))
        self.assertIn("--no-kv-unified", _cmd(kv_unified="off"))
        self.assertNotIn("--kv-unified", _cmd(kv_unified="off"))

    def test_works_with_parallel(self):
        cmd = _cmd(kv_unified="on", parallel=4)
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "4")
        self.assertIn("--kv-unified", cmd)

    def test_extra_args_flag_wins(self):
        for extra in ("-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified --jinja"):
            for choice in ("on", "off"):
                cmd = _cmd(kv_unified=choice, extra_args=extra)
                flags = [a for a in cmd if a in KV_FLAGS]
                self.assertEqual(flags, extra.split()[:1], (extra, choice))


class LaunchTests(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            saved = dict(instances)
            instances.clear()

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)
        run = Mock(return_value=(Mock(id="cid"), None))
        for target, value in (("api.instances.save_state", Mock()),
                              ("api.instances._run_container", run),
                              ("api.instances.is_port_available", lambda *_a, **_k: True)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def test_launch_stores_the_choice(self):
        inst, err = instances_api.launch_instance(model_path="/models/a.gguf", port=8000,
                                                  ctx_size=4096, kv_unified=" On ")
        self.assertIsNone(err)
        self.assertEqual(inst["config"]["kv_unified"], "on")

    def test_launch_default_is_auto(self):
        inst, _ = instances_api.launch_instance(model_path="/models/b.gguf", port=8000, ctx_size=4096)
        self.assertEqual(inst["config"]["kv_unified"], "auto")

    def test_create_route_passes_it_through(self):
        app = Flask(__name__)
        app.register_blueprint(instances_api.bp)
        with patch("api.instances.launch_instance", return_value=({"id": "x"}, None)) as launch, \
             patch("api.instances._public_instance", side_effect=lambda inst: inst):
            resp = app.test_client().post("/api/instances", json={
                "model_path": "/models/a.gguf", "port": 8000, "ctx_size": 4096, "kv_unified": "off"})
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(launch.call_args.kwargs.get("kv_unified"), "off")

    def test_restart_and_preset_merge_carry_it(self):
        src = inspect.getsource(instances_api)
        self.assertIn('kv_unified=config.get("kv_unified", "auto")', src)
        self.assertRegex(src, r'"parallel",\s*"kv_unified",')


class PresetTests(unittest.TestCase):

    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(presets_api.bp)
        self.client = app.test_client()

    def _save(self, body, existing=None):
        storage = Mock()
        storage.get_preset.return_value = existing or {}
        with patch("api.presets.get_storage", return_value=storage), \
             patch("api.presets._apply_live_preset_changes"):
            self.client.put("/api/presets/models/chat.gguf", json={"ctx_size": 4096, **body})
        return storage.save_preset.call_args.args[1]

    def test_saved_and_normalized(self):
        self.assertEqual(self._save({"kv_unified": " OFF "})["kv_unified"], "off")

    def test_missing_saves_auto(self):
        self.assertEqual(self._save({}, existing={"kv_unified": "on"})["kv_unified"], "auto")

    def test_shared_across_nodes(self):
        self.assertNotIn("kv_unified", presets_api.PRESET_HARDWARE_KEYS)


class EngineAndFormTests(unittest.TestCase):

    def test_llamacpp_only(self):
        self.assertEqual(LLAMACPP_ONLY_FIELDS["kv_unified"], ("auto",))

    def test_strata_refuses_on_and_off_but_not_auto(self):
        from core.engines import get_engine
        strata = get_engine("strata")
        self.assertIsNone(strata.reject_unsupported_fields({"kv_unified": "auto"}))
        self.assertIn("kv_unified", strata.reject_unsupported_fields({"kv_unified": "on"}) or "")

    def test_form_field(self):
        with open(os.path.join(REPO_ROOT, "templates", "index.html"), encoding="utf-8") as f:
            html = f.read()
        m = re.search(r'<div class="form-group"([^>]*)>\s*<span class="label-row">\s*<label for="f-kv-unified">', html)
        self.assertIsNotNone(m)
        self.assertIn('data-engine-only="llamacpp"', m.group(1))
        for v in ("auto", "on", "off"):
            self.assertIn(f'<option value="{v}"', html[m.end():m.end() + 2000])
        with open(os.path.join(REPO_ROOT, "static", "js", "instances.js"), encoding="utf-8") as f:
            js = f.read()
        self.assertIn("kv_unified: document.getElementById('f-kv-unified')", js)


if __name__ == "__main__":
    unittest.main()
