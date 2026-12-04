# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The "Download to <node>" action for ghost models (models that live only on
other nodes). The #100 UI rework dropped this affordance from the Models page
(#147); these checks pin both surfaces that must keep it:

- the launcher overlay's ghost rows (static/js/models.js, lm-ghost-dl)
- the Models page drawer footer (static/js/library.js, data-lib-act)

so neither can regress silently again."""

import os
import re
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY_JS = os.path.join(REPO_ROOT, "static", "js", "library.js")
MODELS_JS = os.path.join(REPO_ROOT, "static", "js", "models.js")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _open_model_ghost_branch(js):
    """The `if (ghost) { ... }` footer branch inside openModel()."""
    body = js[js.index("function openModel("):]
    i = body.index("if (ghost) {")
    j = body.index("} else if (m.archived) {", i)
    return body[i:j]


class LauncherGhostDownloadTests(unittest.TestCase):
    """The launcher overlay kept its one-click download through the rework."""

    @classmethod
    def setUpClass(cls):
        cls.js = _read(MODELS_JS)

    def test_ghost_rows_render_download_button(self):
        self.assertIn('data-ghost=', self.js)
        self.assertIn('class="ic-btn lm-ghost-dl"', self.js)

    def test_click_dispatches_to_ghost_download(self):
        self.assertIn("ghostDownload(m)", self.js)
        self.assertIn("async function ghostDownload(m)", self.js)

    def test_download_posts_repo_id_and_filename_to_target_node(self):
        body = self.js[self.js.index("async function ghostDownload(m)"):]
        body = body[:body.index("\n}\n")]
        self.assertIn("'/api/downloads'", body)
        self.assertIn("repo_id: m.repo_id", body)
        # Targeted at the node picked in the launcher, not necessarily local.
        self.assertIn("const target = _launchNode();", body)
        self.assertIn("_nf(target, '/api/downloads'", body)


class DrawerGhostDownloadTests(unittest.TestCase):
    """The Models page drawer footer regained the action in #147."""

    @classmethod
    def setUpClass(cls):
        cls.js = _read(LIBRARY_JS)

    def test_ghost_footer_offers_download(self):
        branch = _open_model_ghost_branch(self.js)
        self.assertIn('data-lib-act="ghost-download"', branch)
        self.assertIn("Download to ", branch)
        # The node-switch button stays in the same footer, side by side.
        self.assertIn('data-lib-act="switch"', branch)

    def test_download_button_labels_the_target_node(self):
        branch = _open_model_ghost_branch(self.js)
        self.assertIn("nodeNameById(_launchNode())", branch)

    def test_footer_handler_dispatches_to_ghost_download(self):
        m = re.search(r"act === 'ghost-download'\)\s*ghostDownload\(m\)", self.js)
        self.assertIsNotNone(m)

    def test_ghost_download_survives_unlisted_source_node(self):
        # The old footer was empty when the ghost's source node was not in
        # clusterState.nodes; the download button must render regardless.
        branch = _open_model_ghost_branch(self.js)
        self.assertRegex(branch, r"foot\s*=\s*switchBtn\s*\+\s*dlBtn;")


if __name__ == "__main__":
    unittest.main()
