# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The launch form follows the selected engine's description (#206, step 2).

An engine that lists its launch fields gets only those fields and its own
options sent; one that caps the requests it runs at once caps Max Concurrent.
The helpers are plain functions in static/js/engine_ui.js, run here under
Node (GitHub's runner has it; skipped where it isn't installed) with a fake
third engine.

The page scripts shared by every engine never name one: Strata's own form
code lives in static/js/strata_ui.js and plugs in through registerEngineUi.
"""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS_DIR = os.path.join(REPO_ROOT, "static", "js")
ENGINE_UI_JS = os.path.join(JS_DIR, "engine_ui.js")
STRATA_UI_JS = os.path.join(JS_DIR, "strata_ui.js")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")

NODE = shutil.which("node")

DUMMY = {
    "name": "dummy", "label": "Dummy", "default": False,
    "capabilities": {"max_concurrency": 1},
    "launch_fields": ["ctx_size", "image", "max_concurrent", "dummy_mode"],
    "option_keys": ["dummy_mode"],
}
DEFAULT = {"name": "llamacpp", "label": "llama.cpp", "default": True,
           "capabilities": {"max_concurrency": 0}, "launch_fields": None, "option_keys": []}

SHARED_SCRIPTS = ("engine_ui.js", "engines.js", "instances.js", "models.js", "library.js")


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


def _code(src):
    """The script without its comments."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return "\n".join(re.sub(r"(^|\s)//.*$", "", line) for line in src.splitlines())


@unittest.skipUnless(NODE, "node is not installed")
class LaunchBodyTests(unittest.TestCase):

    BODY = {"ctx_size": 8192, "n_gpu_layers": -1, "flash_attn": "auto", "image": "dummy:2",
            "max_concurrent": 1, "loop_count": None}

    def test_an_engine_that_lists_its_fields_gets_only_those(self):
        body = _call("engineLaunchBody", DUMMY, self.BODY, {"dummy_mode": "fast", "other_mode": "x"})
        self.assertEqual(body, {"engine": "dummy", "ctx_size": 8192, "image": "dummy:2",
                                "max_concurrent": 1, "dummy_mode": "fast"})

    def test_the_default_engine_gets_the_whole_form(self):
        # And no "engine" key: llama.cpp configs are never stamped with it.
        self.assertEqual(_call("engineLaunchBody", DEFAULT, self.BODY, {}), self.BODY)

    def test_which_fields_an_engine_reads(self):
        self.assertTrue(_call("engineReadsField", DEFAULT, "flash_attn"))
        self.assertTrue(_call("engineReadsField", DUMMY, "ctx_size"))
        self.assertFalse(_call("engineReadsField", DUMMY, "flash_attn"))
        self.assertTrue(_call("engineReadsField", None, "flash_attn"))   # unknown: the whole form


@unittest.skipUnless(NODE, "node is not installed")
class ConcurrencyTests(unittest.TestCase):

    def test_a_capped_engine_caps_max_concurrent(self):
        self.assertEqual(_call("engineConcurrencyLock", DUMMY),
                         {"value": 1, "title": "Dummy serves one request at a time; extra requests queue in llamaMan"})
        four = {**DUMMY, "capabilities": {"max_concurrency": 4}}
        self.assertEqual(_call("engineConcurrencyLock", four)["title"],
                         "Dummy serves 4 requests at a time; extra requests queue in llamaMan")

    def test_an_uncapped_engine_leaves_it_alone(self):
        self.assertIsNone(_call("engineConcurrencyLock", DEFAULT))
        self.assertIsNone(_call("engineConcurrencyLock", None))


class SharedScriptTests(unittest.TestCase):

    def test_shared_scripts_name_no_engine(self):
        for name in SHARED_SCRIPTS:
            code = _code(_read(os.path.join(JS_DIR, name)))
            for m in re.finditer(r"strata|llamacpp|whisper", code, re.I):
                line = code[:m.start()].count("\n") + 1
                self.fail(f"{name}:{line} names an engine: {code.splitlines()[line - 1].strip()}")

    def test_strata_plugs_into_the_form(self):
        src = _read(STRATA_UI_JS)
        self.assertIn("registerEngineUi('strata',", src)
        for hook in ("onSelect", "readLaunchForm", "applyPreset", "refresh"):
            self.assertRegex(src, rf"\b{hook}\b", hook)

    def test_strata_ui_loads_after_engines_and_before_instances(self):
        html = _read(TEMPLATE)
        at = html.index("filename='js/strata_ui.js'")
        self.assertLess(html.index("filename='js/engines.js'"), at)
        self.assertLess(at, html.index("filename='js/instances.js'"))


if __name__ == "__main__":
    unittest.main()
