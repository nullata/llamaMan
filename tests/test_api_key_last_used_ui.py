# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Settings → API keys has a Last used column (#211).

The label is a plain function in static/js/key_last_used.js, run here under
Node (GitHub's runner has it; skipped where it isn't installed): "Today",
"Yesterday", "N days ago" or "Never", with the date on hover. The rest checks
the page wires it up.
"""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_JS = os.path.join(REPO_ROOT, "static", "js", "key_last_used.js")
SYSTEM_JS = os.path.join(REPO_ROOT, "static", "js", "system.js")
SHELL_CSS = os.path.join(REPO_ROOT, "static", "css", "shell.css")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")

NODE = shutil.which("node")
TODAY = "2026-12-24"


def _label(last_used_on, today=TODAY):
    script = (
        "const { keyLastUsed } = require(process.argv[1]);"
        "const [day, today] = JSON.parse(process.argv[2]);"
        "process.stdout.write(JSON.stringify(keyLastUsed(day, today)));"
    )
    out = subprocess.run([NODE, "-e", script, LABEL_JS, json.dumps([last_used_on, today])],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@unittest.skipUnless(NODE, "node is not installed")
class LabelTests(unittest.TestCase):

    def test_keys_table_shows_last_used(self):
        self.assertEqual(_label("2026-12-24"), {"text": "Today", "title": "2026-12-24"})
        self.assertEqual(_label("2026-12-23"), {"text": "Yesterday", "title": "2026-12-23"})
        self.assertEqual(_label("2026-12-19"), {"text": "5 days ago", "title": "2026-12-19"})

    def test_a_never_used_key_shows_never(self):
        self.assertEqual(_label(None), {"text": "Never", "title": "Never used"})

    def test_days_are_counted_across_months_and_years(self):
        self.assertEqual(_label("2026-11-30", today="2026-12-02")["text"], "2 days ago")
        self.assertEqual(_label("2025-12-24")["text"], "365 days ago")

    def test_a_date_after_today_reads_as_today(self):
        # Another node's clock a little ahead: never "-1 days ago".
        self.assertEqual(_label("2026-12-25")["text"], "Today")


class WiringTests(unittest.TestCase):

    def test_the_page_loads_the_label_before_boot(self):
        html = _read(TEMPLATE)
        label = html.find("js/key_last_used.js")
        self.assertNotEqual(label, -1, "index.html doesn't load key_last_used.js")
        self.assertLess(label, html.find("js/boot.js"))

    def test_the_keys_table_has_a_last_used_column(self):
        header = re.search(r'<div class="tbl-th tbl-keys">(.*?)</div>\s*<div id="api-keys-list">',
                           _read(TEMPLATE), re.S)
        self.assertIsNotNone(header, "the API keys table header isn't a tbl-keys row")
        self.assertEqual(re.findall(r"<span>([^<]*)</span>", header.group(1)),
                         ["Name", "Key", "Created", "Last used", ""])

    def test_the_rows_render_it_from_last_used_on(self):
        js = _read(SYSTEM_JS)
        self.assertIn("keyLastUsed(k.last_used_on", js)
        self.assertIn("tbl-row tbl-keys", js)

    def test_the_keys_grid_has_five_columns(self):
        css = _read(SHELL_CSS)
        rule = re.search(r"\.tbl-th\.tbl-keys,\s*\.tbl-row\.tbl-keys\s*\{([^}]*)\}", css)
        self.assertIsNotNone(rule, "no .tbl-keys grid in shell.css")
        columns = re.search(r"grid-template-columns:\s*([^;]+);", rule.group(1)).group(1)
        self.assertEqual(len(re.findall(r"minmax\([^)]*\)|\d+px", columns)), 5)

    def test_narrow_screens_keep_the_two_column_rows(self):
        # .tbl-row.tbl-keys outranks the narrow-screen .tbl-row rule, so it
        # has to be named there, as .tbl-row.tbl-nodes is.
        narrow = _read(SHELL_CSS).split("@media (max-width: 900px)")
        rules = [re.search(r"([^{}]*)\{\s*grid-template-columns:\s*minmax\(0, 1fr\) auto;", m)
                 for m in narrow[1:]]
        selectors = " ".join(r.group(1) for r in rules if r)
        self.assertIn(".tbl-row.tbl-keys", selectors)


if __name__ == "__main__":
    unittest.main()
