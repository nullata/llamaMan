# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The cluster UI shows each node's llamaMan version and flags a node whose
version differs from the node being viewed. A second node left on an older
release looked identical to an up-to-date one, so a fix it did not have yet
seemed broken. These checks pin the shared helper (static/js/cluster.js,
nodeVersionTag) and the three places that show it:

- the header node menu's name line, beside the "unreachable" warning
- the Settings -> Cluster node list's heartbeat cell
- the meta line of the Dashboard's system cards (static/js/dashboard.js)
"""

import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLUSTER_JS = os.path.join(REPO_ROOT, "static", "js", "cluster.js")
DASHBOARD_JS = os.path.join(REPO_ROOT, "static", "js", "dashboard.js")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _function(js, name):
    body = js[js.index(f"function {name}("):]
    return body[:body.index("\n}\n")]


class NodeVersionTagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tag = _function(_read(CLUSTER_JS), "nodeVersionTag")

    def test_peer_without_version_shows_nothing(self):
        # A peer on a release older than the field sends none: no tag at all.
        self.assertIn("if (!ver) return '';", self.tag)

    def test_mismatch_is_flagged_and_escaped(self):
        # text-meta: the icon and the version never wrap apart.
        self.assertIn('class="text-meta node-menu-warn"', self.tag)
        self.assertIn("fa-triangle-exclamation", self.tag)
        self.assertIn('title="Runs ${ver}; this node runs ${own}"', self.tag)
        self.assertIn("escHtml(String(", self.tag)


class NodeVersionSurfacesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cluster_js = _read(CLUSTER_JS)
        cls.dashboard_js = _read(DASHBOARD_JS)

    def test_node_menu_shows_version(self):
        # On the name line, where the menu's "unreachable" warning sits; at
        # the end of the long sub-line it wrapped onto a line of its own.
        menu = _function(self.cluster_js, "renderNodeMenu")
        name_line = menu[menu.index('<div class="node-menu-name">'):menu.index('<div class="node-menu-sub">')]
        self.assertIn("${reach} ${nodeVersionTag(n)}</div>", name_line)

    def test_settings_node_list_shows_version(self):
        # In the heartbeat cell, which has room; the name cell clips it.
        tab = _function(self.cluster_js, "renderClusterTab")
        self.assertIn("${nodeReachBadge(n)} ${nodeVersionTag(n)}</span>", tab)

    def test_dashboard_system_card_shows_version(self):
        self.assertIn("versionTag: nodeVersionTag(n)", _function(self.dashboard_js, "_dashNodes"))
        # On the meta line; the card head has no room for it.
        card = _function(self.dashboard_js, "_nodeCard")
        meta = card[card.index("const meta = ["):card.index("].filter(Boolean)")]
        self.assertIn("n.versionTag || '',", meta)
        self.assertNotIn("versionTag", card[card.index('<div class="node-card-head">'):])


if __name__ == "__main__":
    unittest.main()
