# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Where an info-tip's tooltip opens.

Tooltips open above their icon. Inside a scrolling pane (the launch form's
settings) one near the top of what's in view was cut off by the pane's top
edge, under the pane's top bar: the page only kept tooltips in view sideways.
Now a tooltip that doesn't fit above opens below, when there's more room
there.

The decision is a plain function in static/js/info_tip_place.js, run here
under Node (GitHub's runner has it; skipped where it isn't installed). The
rest checks the page wires it up.
"""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLACE_JS = os.path.join(REPO_ROOT, "static", "js", "info_tip_place.js")
BOOT_JS = os.path.join(REPO_ROOT, "static", "js", "boot.js")
STYLE_CSS = os.path.join(REPO_ROOT, "static", "css", "style.css")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")

NODE = shutil.which("node")

# A pane like the launch form's: 600px of scrolling body starting at y=100.
PANE = {"left": 300, "right": 900, "top": 100, "bottom": 700}
TIP = {"width": 240, "height": 180}


def _icon(x, y):
    """A 14px icon whose top-left corner is at (x, y)."""
    return {"left": x, "right": x + 14, "top": y, "bottom": y + 14}


def _place(icon, tip=TIP, bounds=PANE):
    script = (
        "const { infoTipPlacement } = require(process.argv[1]);"
        "const [icon, tip, bounds] = JSON.parse(process.argv[2]);"
        "process.stdout.write(JSON.stringify(infoTipPlacement(icon, tip, bounds)));"
    )
    out = subprocess.run([NODE, "-e", script, PLACE_JS, json.dumps([icon, tip, bounds])],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@unittest.skipUnless(NODE, "node is not installed")
class PlacementTests(unittest.TestCase):

    def test_room_above_opens_above_and_centered(self):
        self.assertEqual(_place(_icon(593, 500)), {"horizontal": "center", "below": False})

    def test_no_room_above_opens_below(self):
        # The bug: an icon 40px under the pane's top edge, a 180px tooltip.
        self.assertTrue(_place(_icon(593, 140))["below"])

    def test_a_tooltip_that_just_fits_above_stays_above(self):
        # 6px gap + 180px tooltip = 186px needed above the icon.
        self.assertFalse(_place(_icon(593, PANE["top"] + 186))["below"])
        self.assertTrue(_place(_icon(593, PANE["top"] + 185))["below"])

    def test_room_on_neither_side_takes_the_roomier_one(self):
        short = {"left": 300, "right": 900, "top": 100, "bottom": 300}
        self.assertFalse(_place(_icon(593, 220), bounds=short)["below"])   # 114 above, 60 below
        self.assertTrue(_place(_icon(593, 130), bounds=short)["below"])    # 24 above, 150 below

    def test_sideways_rules_are_unchanged(self):
        # Centered when half the tooltip fits each side; else anchored to the
        # edge it would cross, the right one first.
        self.assertEqual(_place(_icon(593, 500))["horizontal"], "center")
        self.assertEqual(_place(_icon(860, 500))["horizontal"], "right")
        self.assertEqual(_place(_icon(320, 500))["horizontal"], "left")
        narrow = {"left": 500, "right": 700, "top": 100, "bottom": 700}
        self.assertEqual(_place(_icon(593, 500), bounds=narrow)["horizontal"], "right")

    def test_a_tooltip_with_no_measured_height_stays_above(self):
        self.assertFalse(_place(_icon(593, 140), tip={"width": 240, "height": 0})["below"])


class WiringTests(unittest.TestCase):

    def test_the_page_loads_the_placement_before_boot(self):
        html = _read(TEMPLATE)
        place = html.find("js/info_tip_place.js")
        self.assertNotEqual(place, -1, "index.html doesn't load info_tip_place.js")
        self.assertLess(place, html.find("js/boot.js"))

    def test_boot_uses_the_placement_and_sets_the_below_class(self):
        boot = _read(BOOT_JS)
        self.assertTrue("infoTipPlacement(" in boot, "boot.js doesn't call infoTipPlacement")
        self.assertRegex(boot, r"classList\.toggle\(\s*'tip-below'")

    def test_the_below_class_opens_under_the_icon(self):
        css = _read(STYLE_CSS)
        rule = re.search(r"\.info-tip\.tip-below::after\s*\{([^}]*)\}", css)
        self.assertIsNotNone(rule, "style.css has no .info-tip.tip-below::after rule")
        self.assertRegex(rule.group(1), r"top:\s*calc\(100% \+ 6px\)")
        self.assertRegex(rule.group(1), r"bottom:\s*auto")


if __name__ == "__main__":
    unittest.main()
