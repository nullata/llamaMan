# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The page shows a model folder's kind and engines from its library entry
(#206, step 3).

A folder the scan tagged (kind, engine_models, engine_only) runs on the
engines that claim it, never on the default engine, whichever engines they
are. The library's Capability column names what it holds. The helpers in
static/js/engine_ui.js run here under Node (GitHub's runner has it; skipped
where it isn't installed), with fake engines."""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS_DIR = os.path.join(REPO_ROOT, "static", "js")
ENGINE_UI_JS = os.path.join(JS_DIR, "engine_ui.js")

NODE = shutil.which("node")

PAGE = [
    {"name": "llamacpp", "label": "llama.cpp", "default": True},
    {"name": "textf", "label": "TextF", "default": False, "model_hint": "TextF can't run this model"},
    {"name": "textg", "label": "TextG", "default": False, "model_hint": "TextG can't run this model"},
    {"name": "speech", "label": "Speech", "default": False, "model_hint": "Speech can't run this model"},
]
NODE_ENGINES = [{**e, "available": True, "reason": "", "image_built": True} for e in PAGE]

TWO = {"name": "Qwen--Qwen3-8B", "path": "/models/Qwen--Qwen3-8B", "type": "hf", "kind": "text",
       "engine_models": {"textf": "/models/Qwen--Qwen3-8B", "textg": "/models/Qwen--Qwen3-8B"}}
ONE = {"name": "whisper", "path": "/models/whisper", "type": "hf", "kind": "speech-to-text",
       "engine_only": "speech", "engine_models": {"speech": "/models/whisper"}}
PLAIN = {"name": "Qwen--Qwen3-8B", "path": "/models/Qwen--Qwen3-8B", "type": "hf"}
GGUF = {"name": "a", "path": "/models/a.gguf", "type": "gguf", "engine_models": {"textf": "textf/a"}}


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


def _options(model, current="llamacpp"):
    data = _call("engineOptions", PAGE, NODE_ENGINES, model, current)
    return {o["value"]: o for o in data["options"]}


def _read(name):
    with open(os.path.join(JS_DIR, name), encoding="utf-8") as f:
        return f.read()


@unittest.skipUnless(NODE, "node is not installed")
class FolderEngines(unittest.TestCase):

    def test_a_folder_runs_on_the_engines_that_claim_it(self):
        self.assertEqual(_call("modelEngines", PAGE, TWO), ["textf", "textg"])
        self.assertEqual(_call("modelEngineTags", PAGE, TWO), ["textf", "textg"])
        self.assertEqual(_call("modelEngines", PAGE, ONE), ["speech"])

    def test_a_folder_no_engine_claims_runs_on_none(self):
        self.assertEqual(_call("modelEngines", PAGE, PLAIN), [])

    def test_a_gguf_is_unchanged(self):
        self.assertEqual(_call("modelEngines", PAGE, GGUF), ["llamacpp", "textf"])


@unittest.skipUnless(NODE, "node is not installed")
class FolderDropdown(unittest.TestCase):

    def test_the_default_cant_run_a_folder_others_claim(self):
        opts = _options(TWO, current="textf")
        self.assertTrue(opts["llamacpp"]["disabled"])
        self.assertEqual(opts["llamacpp"]["title"],
                         "llama.cpp can't run this folder; it runs on TextF or TextG only")
        self.assertFalse(opts["textf"]["disabled"])
        self.assertFalse(opts["textg"]["disabled"])
        self.assertTrue(opts["speech"]["disabled"])
        self.assertEqual(opts["speech"]["title"], "Speech can't run this model")

    def test_a_folder_one_engine_claims(self):
        opts = _options(ONE, current="speech")
        self.assertTrue(opts["llamacpp"]["disabled"])
        self.assertEqual(opts["llamacpp"]["title"], "llama.cpp can't run this folder; it runs on Speech only")
        self.assertFalse(opts["speech"]["disabled"])

    def test_a_folder_no_engine_claims_keeps_the_default(self):
        opts = _options(PLAIN)
        self.assertFalse(opts["llamacpp"]["disabled"])
        self.assertEqual(opts["llamacpp"]["title"], "")


@unittest.skipUnless(NODE, "node is not installed")
class PickedEngine(unittest.TestCase):

    def test_a_folder_starts_on_the_first_engine_that_claims_it(self):
        self.assertEqual(_call("modelLaunchEngine", PAGE, TWO, "llamacpp"), "textf")
        self.assertEqual(_call("modelLaunchEngine", PAGE, TWO, "textg"), "textg")
        self.assertEqual(_call("modelLaunchEngine", PAGE, TWO, "speech"), "textf")
        self.assertEqual(_call("modelLaunchEngine", PAGE, ONE, "textf"), "speech")

    def test_a_gguf_keeps_the_rules_it_had(self):
        self.assertEqual(_call("modelLaunchEngine", PAGE, GGUF, "llamacpp"), "llamacpp")
        self.assertEqual(_call("modelLaunchEngine", PAGE, GGUF, "textf"), "textf")
        self.assertEqual(_call("modelLaunchEngine", PAGE, GGUF, "textg"), "llamacpp")
        self.assertEqual(_call("modelLaunchEngine", PAGE, PLAIN, "textf"), "llamacpp")

    def test_a_presets_engine_wins_unless_only_one_engine_runs_it(self):
        self.assertEqual(_call("modelLaunchEngine", PAGE, GGUF, "", "textf"), "textf")
        self.assertEqual(_call("modelLaunchEngine", PAGE, GGUF, "", ""), "llamacpp")
        self.assertEqual(_call("modelLaunchEngine", PAGE, TWO, "", "textg"), "textg")
        self.assertEqual(_call("modelLaunchEngine", PAGE, ONE, "", "textf"), "speech")


@unittest.skipUnless(NODE, "node is not installed")
class Kinds(unittest.TestCase):

    def test_what_an_entry_holds(self):
        self.assertEqual(_call("modelKind", ONE), "speech-to-text")
        self.assertEqual(_call("modelKind", TWO), "text")
        self.assertEqual(_call("modelKind", GGUF), "text")
        self.assertEqual(_call("modelKind", {"type": "strata", "engine_only": "strata"}), "text")
        self.assertEqual(_call("modelKind", PLAIN), "")
        self.assertEqual(_call("modelKind", {**PLAIN, "kind": "video"}), "")

    def test_each_kind_has_a_label_and_an_icon(self):
        self.assertEqual(_call("modelKindInfo", "text"), {"label": "Text", "icon": "fa-align-left"})
        self.assertEqual(_call("modelKindInfo", "speech-to-text"),
                         {"label": "Speech to text", "icon": "fa-microphone"})
        self.assertEqual(_call("modelKindInfo", "text-to-speech"),
                         {"label": "Text to speech", "icon": "fa-volume-high"})
        self.assertIsNone(_call("modelKindInfo", "video"))


class PageUsesThem(unittest.TestCase):

    def test_the_library_column_shows_the_kind(self):
        src = _read("library.js")
        self.assertRegex(src, r"function capability\(m\)[^}]*modelKind\(m\)")
        self.assertIn("modelKindInfo(", src)

    def test_picking_a_model_asks_the_helper_for_its_engine(self):
        src = _read("models.js")
        self.assertEqual(len(re.findall(r"\bmodelLaunchEngine\(knownEngines, model,", src)), 2)


if __name__ == "__main__":
    unittest.main()
