# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The Downloads dialog lets a whole-repo download be fetched for an engine
(#206, step 4).

An engine's description says whether it picks the files a whole-repo download
fetches for it. When any engine on the page does, the dialog shows a choice:
every file (the default), or the files one of those engines picks. llama.cpp
and Strata pick none, so the choice stays hidden and the request is as before.
The helper in static/js/engine_ui.js runs here under Node (GitHub's runner has
it; skipped where it isn't installed), with fake engines."""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from core.engines import ENGINES
from core.engines.base import Engine

JS_DIR = os.path.join(REPO_ROOT, "static", "js")
ENGINE_UI_JS = os.path.join(JS_DIR, "engine_ui.js")
INDEX_HTML = os.path.join(REPO_ROOT, "templates", "index.html")
NODE = shutil.which("node")


class Weights(Engine):
    name = "weights"
    label = "Weights"

    def repo_download_files(self, names):
        return [n for n in names if n.endswith((".json", ".safetensors"))]


def _call(fn, *args):
    script = (
        "const ui = require(process.argv[1]);"
        "const [fn, args] = JSON.parse(process.argv[2]);"
        "process.stdout.write(JSON.stringify(ui[fn](...args) ?? null));"
    )
    out = subprocess.run([NODE, "-e", script, ENGINE_UI_JS, json.dumps([fn, list(args)])],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class EngineDescriptions(unittest.TestCase):

    def test_an_engine_says_whether_it_picks_repo_files(self):
        self.assertTrue(Weights().static_description()["picks_repo_files"])
        for name in ("llamacpp", "strata"):
            self.assertFalse(ENGINES[name].static_description()["picks_repo_files"], name)


@unittest.skipUnless(NODE, "node is not installed")
class DialogChoices(unittest.TestCase):

    LLAMA = {"name": "llamacpp", "label": "llama.cpp", "default": True, "picks_repo_files": False}
    STRATA = {"name": "strata", "label": "Strata", "default": False, "picks_repo_files": False}
    WEIGHTS = {"name": "weights", "label": "Weights", "default": False, "picks_repo_files": True}

    def test_no_choice_when_no_engine_picks_files(self):
        self.assertEqual(_call("downloadEngineOptions", [self.LLAMA, self.STRATA]), [])

    def test_every_file_first_then_the_engines_that_pick_files(self):
        self.assertEqual(_call("downloadEngineOptions", [self.LLAMA, self.WEIGHTS, self.STRATA]),
                         [{"value": "", "label": "Every file"},
                          {"value": "weights", "label": "Files Weights runs"}])

    def test_an_older_node_description_without_the_flag_picks_none(self):
        old = {k: v for k, v in self.WEIGHTS.items() if k != "picks_repo_files"}
        self.assertEqual(_call("downloadEngineOptions", [self.LLAMA, old]), [])


class DialogWiring(unittest.TestCase):

    def test_the_dialog_has_a_hidden_engine_choice(self):
        html = _read(INDEX_HTML)
        m = re.search(r'<div class="form-group[^"]*" id="d-engine-row" hidden>.*?</div>', html, re.S)
        self.assertIsNotNone(m, "no hidden d-engine-row in the download form")
        self.assertIn('<select id="d-engine"', m.group(0))
        form = html[html.index('<form id="download-form"'):html.index("</form>", html.index('<form id="download-form"'))]
        self.assertIn('id="d-engine-row"', form)

    def test_opening_the_dialog_fills_the_choice_and_the_request_sends_it(self):
        js = _read(os.path.join(JS_DIR, "downloads.js"))
        self.assertTrue("downloadEngineOptions(knownEngines)" in js,
                        "downloads.js doesn't fill the choice from the page's engines")
        self.assertRegex(js, r"getElementById\('d-engine'\)")
        self.assertRegex(js, r"body\.engine\s*=")

    def test_a_hidden_choice_is_not_drawn(self):
        # .form-group's display:flex beats the hidden attribute on its own,
        # so the row needs its own [hidden] rule, as .node-select-row has.
        css = _read(os.path.join(REPO_ROOT, "static", "css", "style.css"))
        self.assertTrue(re.search(r"#d-engine-row\[hidden\]\s*\{\s*display:\s*none;?\s*\}", css),
                        "style.css doesn't hide #d-engine-row when it's hidden")


if __name__ == "__main__":
    unittest.main()
