# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Engine labels and badges come from the engines' descriptions (#206, step 2).

The page gets every engine's description when it loads, so a badge never
needs a fixed name. The lookups are plain functions in static/js/engine_ui.js,
run here under Node (GitHub's runner has it; skipped where it isn't
installed) with a fake third engine. The rest checks that the badge code no
longer names llama.cpp or Strata.
"""

import json
import os
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from flask import Flask, render_template

from core.engines import ENGINES
from core.engines.base import Engine

ENGINE_UI_JS = os.path.join(REPO_ROOT, "static", "js", "engine_ui.js")
JS_DIR = os.path.join(REPO_ROOT, "static", "js")
TEMPLATES = os.path.join(REPO_ROOT, "templates")
APP_PY = os.path.join(REPO_ROOT, "app.py")

NODE = shutil.which("node")

PAGE_ENGINES = [
    {"name": "llamacpp", "label": "llama.cpp", "default": True, "server_label": "llama-server"},
    {"name": "strata", "label": "Strata", "default": False, "server_label": "Strata"},
    {"name": "dummy", "label": "Dummy", "default": False, "server_label": "Dummy"},
]


class DummyEngine(Engine):
    name = "dummy"
    label = "Dummy"

    def default_image(self) -> str:
        return "dummy:latest"


def _call(fn, *args):
    script = (
        "const ui = require(process.argv[1]);"
        "const [fn, args] = JSON.parse(process.argv[2]);"
        "process.stdout.write(JSON.stringify(ui[fn](...args)));"
    )
    out = subprocess.run([NODE, "-e", script, ENGINE_UI_JS, json.dumps([fn, list(args)])],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _function(src, name):
    """The source of `function name(...) { ... }`, by matching braces."""
    start = src.index(f"function {name}(")
    i = src.index("{", src.index(")", start))
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[start:j + 1]
    raise AssertionError(f"{name}: unbalanced braces")


ENGINE_NAMES = re.compile(r"llama\.cpp|llama-server|llamacpp|strata", re.IGNORECASE)


@unittest.skipUnless(NODE, "node is not installed")
class LabelTests(unittest.TestCase):

    def test_an_engine_shows_its_own_label(self):
        self.assertEqual(_call("engineLabel", PAGE_ENGINES, "dummy"), "Dummy")
        self.assertEqual(_call("engineLabel", PAGE_ENGINES, "strata"), "Strata")

    def test_no_engine_means_the_default_one(self):
        # Instances and presets from before engines were recorded ran llama.cpp.
        self.assertEqual(_call("engineLabel", PAGE_ENGINES, None), "llama.cpp")
        self.assertEqual(_call("engineLabel", PAGE_ENGINES, ""), "llama.cpp")

    def test_an_engine_the_page_doesnt_know_shows_its_name(self):
        self.assertEqual(_call("engineLabel", PAGE_ENGINES, "vllm"), "vllm")

    def test_server_label(self):
        self.assertEqual(_call("engineServerLabel", PAGE_ENGINES, "llamacpp"), "llama-server")
        self.assertEqual(_call("engineServerLabel", PAGE_ENGINES, None), "llama-server")
        self.assertEqual(_call("engineServerLabel", PAGE_ENGINES, "dummy"), "Dummy")

    def test_which_engines_run_a_library_entry(self):
        gguf = {"type": "gguf", "engine_models": {"dummy": "dummy/x"}}
        self.assertEqual(_call("modelEngines", PAGE_ENGINES, gguf), ["llamacpp", "dummy"])
        self.assertEqual(_call("modelEngines", PAGE_ENGINES, {"type": "gguf"}), ["llamacpp"])
        self.assertEqual(_call("modelEngines", PAGE_ENGINES, {"type": "strata", "engine_only": "dummy"}),
                         ["dummy"])
        self.assertEqual(_call("modelEngines", PAGE_ENGINES, {"type": "hf"}), [])

    def test_tags_name_only_the_other_engines(self):
        gguf = {"type": "gguf", "engine_models": {"dummy": "dummy/x"}}
        self.assertEqual(_call("modelEngineTags", PAGE_ENGINES, gguf), ["dummy"])
        self.assertEqual(_call("modelEngineTags", PAGE_ENGINES, {"type": "strata", "engine_only": "dummy"}),
                         ["dummy"])
        self.assertEqual(_call("modelEngineTags", PAGE_ENGINES, {"type": "gguf"}), [])


class PageTests(unittest.TestCase):

    def test_page_engines_describe_every_engine(self):
        from core.engines import page_engines
        with patch.dict(ENGINES, {"dummy": DummyEngine()}):
            listed = {e["name"]: e for e in page_engines()}
        self.assertEqual(set(listed), {"llamacpp", "strata", "whisper", "dummy"})
        self.assertEqual(listed["dummy"]["label"], "Dummy")
        self.assertEqual(listed["dummy"]["server_label"], "Dummy")
        self.assertFalse(listed["dummy"]["default"])
        self.assertTrue(listed["llamacpp"]["default"])

    def test_the_page_carries_them(self):
        app = Flask(__name__, template_folder=TEMPLATES,
                    static_folder=os.path.join(REPO_ROOT, "static"))
        with app.test_request_context("/"):
            html = render_template("index.html", engines=[{"name": "dummy", "label": "Dummy"}])
        m = re.search(r"window\.LLAMAMAN_ENGINES = (\[.*?\]);", html)
        self.assertIsNotNone(m)
        self.assertEqual(json.loads(m.group(1))[0]["label"], "Dummy")
        self.assertIn('render_template("index.html", engines=page_engines())', _read(APP_PY))

    def test_engine_ui_loads_before_the_scripts_that_use_it(self):
        html = _read(os.path.join(TEMPLATES, "index.html"))
        first = html.index("filename='js/engine_ui.js'")
        for name in ("models.js", "engines.js", "instances.js", "library.js"):
            self.assertLess(first, html.index(f"filename='js/{name}'"), name)


class BadgeSourceTests(unittest.TestCase):
    """The badge and label code takes names from the descriptions."""

    def test_instance_badge_and_server_label(self):
        src = _read(os.path.join(JS_DIR, "engines.js"))
        for fn in ("instanceEngineBadge", "instanceServerLabel"):
            self.assertIsNone(ENGINE_NAMES.search(_function(src, fn)), fn)

    def test_library_tags_and_engine_column(self):
        src = _read(os.path.join(JS_DIR, "library.js"))
        for fn in ("tags", "engines", "engineHtml", "presetSummary"):
            self.assertIsNone(ENGINE_NAMES.search(_function(src, fn)), fn)
        self.assertNotIn("ENGINE_LABEL", src)

    def test_model_list_row(self):
        src = _read(os.path.join(JS_DIR, "models.js"))
        self.assertIsNone(ENGINE_NAMES.search(_function(src, "_libRowHtml")))

    def test_restart_message_names_the_engines_server(self):
        src = _read(os.path.join(JS_DIR, "instances.js"))
        self.assertNotIn("public ${data.port}, llama-server", src)
        self.assertNotIn(": 'llama-server'", src)


if __name__ == "__main__":
    unittest.main()
