# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Ctrl+K / Cmd+K goes to the search box of what is in front (#229).

With a dialog open, the key goes to that dialog's own search box (the Strata
models list has one), not to the dashboard's behind it, and a dialog with no
search box keeps the focus where it is. Without a dialog it works as before:
the launcher's library search, the view's own search (Logging, Models), or
the dashboard's, going to the dashboard first from any other view.

searchKeyTarget() in static/js/search_key.js decides it; it runs here under
Node (GitHub's runner has it; skipped where it isn't installed).
"""

import json
import os
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEARCH_KEY_JS = os.path.join(REPO_ROOT, "static", "js", "search_key.js")
DASHBOARD_JS = os.path.join(REPO_ROOT, "static", "js", "dashboard.js")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")

NODE = shutil.which("node")


def _target(**state):
    script = (
        "const { searchKeyTarget } = require(process.argv[1]);"
        "process.stdout.write(JSON.stringify(searchKeyTarget(JSON.parse(process.argv[2]))));"
    )
    out = subprocess.run([NODE, "-e", script, SEARCH_KEY_JS, json.dumps(state)],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@unittest.skipUnless(NODE, "node is not installed")
class SearchKeyTargetTests(unittest.TestCase):

    def test_an_open_dialog_with_a_search_box_takes_the_key(self):
        self.assertEqual(
            _target(view="dashboard", launcherOpen=False, dialogOpen=True, dialogSearch="strata-models-search"),
            {"id": "strata-models-search", "gotoDashboard": False})

    def test_the_dialog_wins_over_the_view_and_the_launcher_behind_it(self):
        for view in ("logging", "models", "settings"):
            self.assertEqual(
                _target(view=view, launcherOpen=True, dialogOpen=True, dialogSearch="strata-models-search"),
                {"id": "strata-models-search", "gotoDashboard": False}, view)

    def test_an_open_dialog_without_a_search_box_keeps_the_focus(self):
        self.assertEqual(_target(view="settings", launcherOpen=False, dialogOpen=True, dialogSearch=None),
                         {"id": None, "gotoDashboard": False})

    def test_without_a_dialog_the_launcher_searches_its_library(self):
        self.assertEqual(_target(view="dashboard", launcherOpen=True, dialogOpen=False),
                         {"id": "model-search", "gotoDashboard": False})

    def test_without_a_dialog_logging_and_models_use_their_own(self):
        self.assertEqual(_target(view="logging", launcherOpen=False, dialogOpen=False),
                         {"id": "log-search", "gotoDashboard": False})
        self.assertEqual(_target(view="models", launcherOpen=False, dialogOpen=False),
                         {"id": "lib-search", "gotoDashboard": False})

    def test_without_a_dialog_other_views_go_to_the_dashboards(self):
        self.assertEqual(_target(view="dashboard", launcherOpen=False, dialogOpen=False),
                         {"id": "dash-search", "gotoDashboard": False})
        self.assertEqual(_target(view="settings", launcherOpen=False, dialogOpen=False),
                         {"id": "dash-search", "gotoDashboard": True})


class SearchKeyWiringTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.html = _read(TEMPLATE)
        cls.dashboard = _read(DASHBOARD_JS)

    def test_the_page_loads_it_before_the_dashboard(self):
        script = "<script src=\"{{ url_for('static', filename='js/search_key.js') }}\"></script>"
        self.assertIn(script, self.html)
        self.assertLess(self.html.index(script),
                        self.html.index("<script src=\"{{ url_for('static', filename='js/dashboard.js') }}\"></script>"))

    def test_the_key_handler_asks_it_with_the_open_dialog(self):
        self.assertIn("document.querySelector('.modal-overlay.open')", self.dashboard)
        self.assertIn("querySelector('input[type=\"search\"]')", self.dashboard)
        self.assertIn("searchKeyTarget({", self.dashboard)

    def test_the_strata_models_dialog_has_its_search_box(self):
        self.assertRegex(self.html, r'(?s)<div class="modal-overlay" id="strata-models-modal">'
                                    r'(?:(?!modal-overlay).)*<input type="search" id="strata-models-search"')


if __name__ == "__main__":
    unittest.main()
