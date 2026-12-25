# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The launch form's Inference Engine dropdown is built from the target
node's engines (#206, step 2), not from two fixed options.

engineOptions() in static/js/engine_ui.js decides each option from the page's
descriptions and the target node's /api/engines; it runs here under Node
(GitHub's runner has it; skipped where it isn't installed) with a fake third
engine. The default engine is always offered first. Another engine is offered
once it is available on the node and its image is there; while it can't run
the selected model it is disabled with the reason. The engine already
selected always stays in the list, so the form never shows a value it can't
hold.
"""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_UI_JS = os.path.join(REPO_ROOT, "static", "js", "engine_ui.js")
ENGINES_JS = os.path.join(REPO_ROOT, "static", "js", "engines.js")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")

NODE = shutil.which("node")

PAGE = [
    {"name": "llamacpp", "label": "llama.cpp", "default": True},
    {"name": "strata", "label": "Strata", "default": False,
     "model_hint": "Strata runs only its recommended models"},
    {"name": "dummy", "label": "Dummy", "default": False, "model_hint": "Dummy can't run this model"},
]


def _node_engines(**dummy):
    return [
        {"name": "llamacpp", "label": "llama.cpp", "default": True, "available": True},
        {"name": "strata", "label": "Strata", "default": False, "available": True, "image_built": True,
         "model_hint": "Strata runs only its recommended models"},
        {"name": "dummy", "label": "Dummy", "default": False, "available": True,
         "model_hint": "Dummy can't run this model", **dummy},
    ]


def _options(node_engines, model=None, current="llamacpp"):
    script = (
        "const { engineOptions } = require(process.argv[1]);"
        "const args = JSON.parse(process.argv[2]);"
        "process.stdout.write(JSON.stringify(engineOptions(...args)));"
    )
    out = subprocess.run([NODE, "-e", script, ENGINE_UI_JS, json.dumps([PAGE, node_engines, model, current])],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return {o["value"]: o for o in json.loads(out.stdout)["options"]}, json.loads(out.stdout)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@unittest.skipUnless(NODE, "node is not installed")
class EngineOptionsTests(unittest.TestCase):

    def test_a_ready_engine_is_offered_with_its_label(self):
        opts, _ = _options(_node_engines())
        self.assertEqual(opts["dummy"]["label"], "Dummy")
        self.assertFalse(opts["dummy"]["hidden"])
        self.assertFalse(opts["dummy"]["disabled"])

    def test_default_first_then_the_nodes_order(self):
        _, data = _options(_node_engines())
        self.assertEqual([o["value"] for o in data["options"]], ["llamacpp", "strata", "dummy"])

    def test_default_is_offered_even_when_the_node_cant_be_reached(self):
        opts, _ = _options(None)
        self.assertFalse(opts["llamacpp"]["hidden"])
        self.assertTrue(opts["dummy"]["hidden"])

    def test_an_engine_without_its_image_is_hidden(self):
        opts, _ = _options(_node_engines(image_built=False))
        self.assertTrue(opts["dummy"]["hidden"])

    def test_an_unavailable_engine_is_hidden_unless_selected(self):
        opts, _ = _options(_node_engines(available=False, reason="Dummy needs a GPU"))
        self.assertTrue(opts["dummy"]["hidden"])
        opts, _ = _options(_node_engines(available=False, reason="Dummy needs a GPU"), current="dummy")
        self.assertFalse(opts["dummy"]["hidden"])
        self.assertFalse(opts["dummy"]["disabled"])
        self.assertEqual(opts["dummy"]["title"], "Dummy needs a GPU")

    def test_a_model_it_cant_run_disables_it_with_the_hint(self):
        opts, data = _options(_node_engines(), model={"type": "gguf", "path": "/models/a.gguf"})
        self.assertTrue(opts["dummy"]["disabled"])
        self.assertEqual(opts["dummy"]["title"], "Dummy can't run this model")
        self.assertIn("Dummy can't run this model", data["title"])
        self.assertTrue(opts["strata"]["disabled"])
        self.assertEqual(opts["strata"]["title"], "Strata runs only its recommended models")

    def test_a_model_it_can_run_enables_it(self):
        model = {"type": "gguf", "path": "/models/a.gguf", "engine_models": {"dummy": "dummy/a"}}
        opts, _ = _options(_node_engines(), model=model)
        self.assertFalse(opts["dummy"]["disabled"])
        self.assertTrue(opts["strata"]["disabled"])

    def test_a_file_only_one_engine_reads(self):
        model = {"type": "dummy", "path": "/models/a.dummy", "engine_only": "dummy"}
        opts, _ = _options(_node_engines(), model=model, current="dummy")
        self.assertFalse(opts["dummy"]["disabled"])
        self.assertTrue(opts["llamacpp"]["disabled"])
        self.assertEqual(opts["llamacpp"]["title"], "llama.cpp can't read this file; it runs on Dummy only")

    def test_an_engine_unknown_on_the_target_node(self):
        others = [e for e in _node_engines() if e["name"] != "dummy"]
        opts, _ = _options(others)
        self.assertTrue(opts["dummy"]["hidden"])
        opts, _ = _options(others, current="dummy")
        self.assertFalse(opts["dummy"]["hidden"])
        self.assertEqual(opts["dummy"]["title"], "Dummy is unknown on the target node")

    def test_a_peers_newer_engine_is_offered_with_the_peers_label(self):
        peer = _node_engines() + [{"name": "newer", "label": "Newer", "default": False, "available": True}]
        opts, _ = _options(peer)
        self.assertEqual(opts["newer"]["label"], "Newer")
        self.assertFalse(opts["newer"]["hidden"])


def _dropdown_after_page_load():
    """Load engine_ui.js and engines.js the way the page does, with a stub
    page that has only the dropdown, and return its options."""
    script = r"""
const vm = require('vm'), fs = require('fs');
const [uiJs, enginesJs, page] = process.argv.slice(1);
const sel = { options: [], value: '', title: '', addEventListener() {},
  set innerHTML(v) { this.options = []; }, get innerHTML() { return ''; },
  appendChild(o) { this.options.push(o); } };
const document = { getElementById: id => (id === 'f-engine' ? sel : null),
  querySelector: () => null, querySelectorAll: () => [], createElement: () => ({}) };
const ctx = { document, console, setTimeout, Promise,
  _launchNode: () => null, _nf: async () => null };
ctx.window = ctx;
ctx.window.LLAMAMAN_ENGINES = JSON.parse(page);
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(uiJs, 'utf8'), ctx);
vm.runInContext(fs.readFileSync(enginesJs, 'utf8'), ctx);
setTimeout(() => process.stdout.write(JSON.stringify({
  value: sel.value, options: sel.options.map(o => ({ value: o.value, hidden: !!o.hidden })) })), 50);
"""
    out = subprocess.run([NODE, "-e", script, ENGINE_UI_JS, ENGINES_JS, json.dumps(PAGE)],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


@unittest.skipUnless(NODE, "node is not installed")
class PageLoadTests(unittest.TestCase):

    def test_a_fresh_page_has_the_engines_in_the_dropdown(self):
        # Before any model is picked: the default engine is there and selected.
        sel = _dropdown_after_page_load()
        self.assertIn({"value": "llamacpp", "hidden": False}, sel["options"])
        self.assertEqual(sel["value"], "llamacpp")


class SourceTests(unittest.TestCase):

    def test_the_dropdown_has_no_fixed_options(self):
        m = re.search(r'<select id="f-engine">(.*?)</select>', _read(TEMPLATE), re.S)
        self.assertIsNotNone(m)
        self.assertNotIn("<option", m.group(1))

    def test_the_dropdown_code_names_no_engine(self):
        src = _read(ENGINES_JS)
        start = src.index("async function updateEngineSelect(")
        body = src[start:src.index("\n}\n", start)]
        self.assertIsNone(re.search(r"llama\.cpp|llamacpp|strata", body, re.I))
        self.assertIn("engineOptions(", body)


if __name__ == "__main__":
    unittest.main()
