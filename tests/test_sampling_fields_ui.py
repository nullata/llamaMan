# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The launch form's sampling overrides: a toggle per field (#232).

Under Proxy-Side Sampling Overrides each field has its own small toggle, and
only the fields switched on are sent in proxy_sampling_fields. Min P and
Frequency Penalty join the five fields of before. A preset saved before the
list shows those five switched on and the new two off, as does a new one. A
field switched off keeps its value but can't be edited, and with the main
toggle off nothing in the section can.

The helpers are plain functions in static/js/sampling_ui.js, run here under
Node with a stand-in for the page's elements (GitHub's runner has Node;
skipped where it isn't installed). The markup is read from
templates/index.html.
"""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLING_JS = os.path.join(REPO_ROOT, "static", "js", "sampling_ui.js")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")

NODE = shutil.which("node")

IDS = {"temperature": "temperature", "top_k": "top-k", "top_p": "top-p", "min_p": "min-p",
       "presence_penalty": "presence-penalty", "frequency_penalty": "frequency-penalty",
       "repeat_penalty": "repeat-penalty"}
BEFORE = ["temperature", "top_k", "top_p", "presence_penalty", "repeat_penalty"]


def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def _run(call, els=None):
    """Runs `call` with the module's functions and `get`, a stand-in for
    document.getElementById over the elements in `els`; prints
    {"result": ..., "els": ...}."""
    script = (
        "const m = require(process.argv[1]);"
        "const els = JSON.parse(process.argv[2]);"
        "const get = id => els[id];"
        "let result; try { result = (" + call + ")(m, get); } catch (e) { result = {error: e.message}; }"
        "process.stdout.write(JSON.stringify({result: result === undefined ? null : result, els}));"
    )
    out = subprocess.run([NODE, "-e", script, SAMPLING_JS, json.dumps(els or {})],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


def _form(on=(), main=True, **values):
    """The section's elements: every field's input and toggle."""
    defaults = {"temperature": "0.8", "top_k": "40", "top_p": "0.95", "min_p": "0.05",
                "presence_penalty": "0", "frequency_penalty": "0", "repeat_penalty": "0"}
    els = {"f-proxy-sampling-override-enabled": {"checked": main, "disabled": False}}
    for name, id_ in IDS.items():
        els[f"f-proxy-sampling-{id_}"] = {"value": str(values.get(name, defaults[name])), "disabled": False}
        els[f"f-proxy-sampling-{id_}-on"] = {"checked": name in on, "disabled": False}
    return els


@unittest.skipUnless(NODE, "node is not installed")
class SamplingFormTests(unittest.TestCase):

    def test_a_preset_from_before_the_list_has_the_five_on(self):
        for preset in ({}, {"proxy_sampling_temperature": 1.0}, {"proxy_sampling_fields": None}):
            self.assertEqual(_run("(m) => m.samplingFieldsOf(" + json.dumps(preset) + ")")["result"], BEFORE)

    def test_a_preset_with_the_list_has_those_on_in_the_forms_order(self):
        got = _run("(m) => m.samplingFieldsOf({proxy_sampling_fields: ['min_p', 'temperature']})")
        self.assertEqual(got["result"], ["temperature", "min_p"])

    def test_reading_the_form_sends_every_value_and_the_fields_switched_on(self):
        els = _form(on=("top_p", "min_p", "frequency_penalty"), min_p="0.1", frequency_penalty="-0.4", top_k="12")
        body = _run("(m, get) => m.readProxySampling(get)", els)["result"]
        self.assertEqual(body, {
            "proxy_sampling_override_enabled": True,
            "proxy_sampling_temperature": 0.8, "proxy_sampling_top_k": 12, "proxy_sampling_top_p": 0.95,
            "proxy_sampling_min_p": 0.1, "proxy_sampling_presence_penalty": 0,
            "proxy_sampling_frequency_penalty": -0.4, "proxy_sampling_repeat_penalty": 0,
            "proxy_sampling_fields": ["top_p", "min_p", "frequency_penalty"],
        })

    def test_filling_the_form_switches_the_fields_and_locks_those_off(self):
        preset = {"proxy_sampling_override_enabled": True, "proxy_sampling_fields": ["min_p"],
                  "proxy_sampling_min_p": 0.2, "proxy_sampling_frequency_penalty": 0.7}
        els = _run("(m, get) => m.fillProxySampling(" + json.dumps(preset) + ", get)", _form())["els"]
        self.assertEqual([n for n, i in IDS.items() if els[f"f-proxy-sampling-{i}-on"]["checked"]], ["min_p"])
        self.assertEqual((els["f-proxy-sampling-min-p"]["value"], els["f-proxy-sampling-frequency-penalty"]["value"]),
                         (0.2, 0.7))
        self.assertEqual(els["f-proxy-sampling-temperature"]["value"], 0.8)   # the default
        self.assertEqual([n for n, i in IDS.items() if not els[f"f-proxy-sampling-{i}"]["disabled"]], ["min_p"])

    def test_filling_from_a_preset_from_before_keeps_min_p_and_frequency_penalty_off(self):
        preset = {"proxy_sampling_override_enabled": True, "proxy_sampling_top_k": 7}
        els = _run("(m, get) => m.fillProxySampling(" + json.dumps(preset) + ", get)", _form())["els"]
        self.assertEqual([n for n, i in IDS.items() if els[f"f-proxy-sampling-{i}-on"]["checked"]], BEFORE)
        self.assertEqual(els["f-proxy-sampling-top-k"]["value"], 7)

    def test_with_the_main_toggle_off_nothing_in_the_section_can_be_edited(self):
        els = _run("(m, get) => m.syncProxySamplingFields(get)", _form(on=BEFORE, main=False))["els"]
        for id_ in IDS.values():
            self.assertTrue(els[f"f-proxy-sampling-{id_}"]["disabled"], id_)
            self.assertTrue(els[f"f-proxy-sampling-{id_}-on"]["disabled"], id_)

    def test_with_the_main_toggle_on_the_toggles_can_be_used(self):
        els = _run("(m, get) => m.syncProxySamplingFields(get)", _form(on=("temperature",)))["els"]
        for id_ in IDS.values():
            self.assertFalse(els[f"f-proxy-sampling-{id_}-on"]["disabled"], id_)
        self.assertEqual([n for n, i in IDS.items() if not els[f"f-proxy-sampling-{i}"]["disabled"]],
                         ["temperature"])

    def test_min_p_and_frequency_penalty_are_checked_like_the_others(self):
        cases = [
            ({"min_p": "1.5"}, "Proxy-side min p must be between 0 and 1"),
            ({"min_p": ""}, "Proxy-side min p must be between 0 and 1"),
            ({"frequency_penalty": "-3"}, "Proxy-side frequency penalty must be between -2 and 2"),
            ({"temperature": "3"}, "Proxy-side temperature must be between 0 and 2"),
            ({}, None),
        ]
        for values, message in cases:
            got = _run("(m, get) => { m.validateProxySamplingBody(m.readProxySampling(get)); return {ok: true}; }",
                       _form(on=BEFORE, **values))["result"]
            self.assertEqual(got.get("error"), message, values)


class SamplingMarkupTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.html = _read("templates", "index.html")
        start = cls.html.index('id="proxy-sampling-reveal"')
        cls.section = cls.html[start:cls.html.index("<!-- Anti-Loop", start)]

    def test_each_field_has_its_own_toggle_the_five_of_before_on(self):
        for name, id_ in IDS.items():
            m = re.search(r'<input id="f-proxy-sampling-' + id_ + r'-on" class="sampling-field-toggle" '
                          r'type="checkbox"( checked)? />', self.section)
            self.assertIsNotNone(m, name)
            self.assertEqual(bool(m.group(1)), name in BEFORE, name)
            self.assertIn(f'<input id="f-proxy-sampling-{id_}" class="launch-settings-input"', self.section)

    def test_min_p_and_frequency_penalty_have_their_ranges(self):
        self.assertIn('<input id="f-proxy-sampling-min-p" class="launch-settings-input" type="number" '
                      'value="0.05" min="0" max="1" step="0.01" />', self.section)
        self.assertIn('<input id="f-proxy-sampling-frequency-penalty" class="launch-settings-input" type="number" '
                      'value="0.0" min="-2" max="2" step="0.01" />', self.section)

    def test_the_hint_says_only_the_fields_switched_on_are_replaced(self):
        self.assertIn("Each field switched on replaces the client&#39;s value", self.section)
        self.assertIn("<code>/v1/messages</code> takes only Temperature, Top K and Top P", self.section)

    def test_the_page_loads_it_before_the_forms_scripts(self):
        tag = "<script src=\"{{ url_for('static', filename='js/sampling_ui.js') }}\"></script>"
        self.assertIn(tag, self.html)
        self.assertLess(self.html.index(tag),
                        self.html.index("<script src=\"{{ url_for('static', filename='js/models.js') }}\"></script>"))

    def test_the_forms_read_and_fill_through_it(self):
        instances_js = _read("static", "js", "instances.js")
        self.assertIn("...readProxySampling(id => document.getElementById(id)),", instances_js)
        self.assertNotIn("parseFloat(document.getElementById('f-proxy-sampling-temperature').value)", instances_js)
        self.assertNotIn("function validateProxySamplingBody", instances_js)
        self.assertIn("syncProxySamplingFields(id => document.getElementById(id));", instances_js)
        self.assertIn("...readProxySampling(val),", _read("static", "js", "strata_ui.js"))
        self.assertIn("fillProxySampling(p, id => document.getElementById(id));", _read("static", "js", "models.js"))

    def test_the_small_toggle_has_its_style(self):
        css = _read("static", "css", "style.css")
        self.assertRegex(css, r"\.toggle-switch\.toggle-switch-sm \{[^}]*width: 30px;[^}]*height: 16px;")

    def test_a_field_switched_off_looks_locked(self):
        self.assertRegex(_read("static", "css", "style.css"),
                         r"\.sampling-fields-grid input:disabled \{[^}]*opacity: 0\.5;")

    def test_the_fields_have_room_for_their_toggles(self):
        # A label with its toggle beside it ("Frequency Penalty") needs a
        # wider column than the launcher's 150px to stay on one line.
        self.assertIn('<div class="launch-inline-settings-grid sampling-fields-grid">', self.section)
        self.assertRegex(_read("static", "css", "shell.css"),
                         r"\.launcher \.sampling-fields-grid \{\s*grid-template-columns: "
                         r"repeat\(auto-fill, minmax\(190px, 1fr\)\);")


if __name__ == "__main__":
    unittest.main()
