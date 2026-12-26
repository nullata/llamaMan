# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Where the "Clear all recorded logs" button sits.

It used to be in the Conversations footer, under a list of up to 200 rows:
clearing recent logs meant scrolling past everything first. It now sits at
the right end of the filter toolbar, visible the moment the section starts.
The footer keeps only the "Showing the 200 most recent" line.

Like the other placement tests, this one reads the page source.
"""

import os
import re
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")
SHELL_CSS = os.path.join(REPO_ROOT, "static", "css", "shell.css")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _block(html, start_class, end_class):
    """The markup between two sibling blocks, e.g. the toolbar and the list."""
    start = html.find('class="' + start_class + '"')
    end = html.find('class="' + end_class + '"')
    assert start != -1 and end != -1, f"missing {start_class} or {end_class}"
    return html[start:end]


class PlacementTests(unittest.TestCase):

    def test_the_button_is_in_the_filters_toolbar(self):
        toolbar = _block(_read(TEMPLATE), "log-toolbar", "log-list")
        self.assertIn('id="log-clear-all"', toolbar)

    def test_it_comes_after_the_filter_controls(self):
        toolbar = _block(_read(TEMPLATE), "log-toolbar", "log-list")
        self.assertLess(toolbar.find('id="log-model-filter"'), toolbar.find('id="log-clear-all"'))
        self.assertLess(toolbar.find('id="log-date-filter"'), toolbar.find('id="log-clear-all"'))
        self.assertLess(toolbar.find('id="log-filter-clear"'), toolbar.find('id="log-clear-all"'))

    def test_the_button_label_stays_short(self):
        toolbar = _block(_read(TEMPLATE), "log-toolbar", "log-list")
        self.assertIn("Clear all logs", toolbar)
        self.assertNotIn("recorded", toolbar)

    def test_the_footer_no_longer_holds_a_button(self):
        footer = _block(_read(TEMPLATE), "log-footer", "log-drawer")
        self.assertNotIn("<button", footer)
        self.assertIn("200 most recent conversations", footer)


class StyleTests(unittest.TestCase):

    def test_the_button_sits_at_the_right_end_of_the_row(self):
        css = _read(SHELL_CSS)
        rule = re.search(r"\.log-clear-all\s*\{([^}]*)\}", css)
        self.assertIsNotNone(rule, "shell.css has no .log-clear-all rule")
        self.assertRegex(rule.group(1), r"margin-left:\s*auto")

    def test_it_stays_visually_quiet_until_hovered(self):
        css = _read(SHELL_CSS)
        rule = re.search(r"\.log-clear-all\s*\{([^}]*)\}", css)
        self.assertRegex(rule.group(1), r"background:\s*none")
        hover = re.search(r"\.log-clear-all:hover\s*\{([^}]*)\}", css)
        self.assertIsNotNone(hover, "shell.css has no .log-clear-all:hover rule")
        self.assertRegex(hover.group(1), r"color:\s*var\(--danger\)")


if __name__ == "__main__":
    unittest.main()
