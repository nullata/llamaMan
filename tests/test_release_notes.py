import os
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))

import api.release_notes as release_api
from core.release_notes import NOTES_PATH, neighbours, render, section, versions

TEXT = """## [2.0.0] - d

### Added
- **New** `x<y` thing

## [1.9.0] - d
- old
"""

# Version jumps (a missing 2.4.5) and patch chains, newest first as in the file.
JUMPS = """## [2.4.6] - d
- f

## [2.4.4.1] - d
- e

## [2.4.4] - d
- d

## [2.3.9.2] - d
- c

## [2.3.9] - d
- b
"""


class ReleaseNotesTests(unittest.TestCase):
    def test_section_is_only_that_version(self):
        self.assertIn("New", section("2.0.0", TEXT))
        self.assertNotIn("old", section("2.0.0", TEXT))
        self.assertEqual(section("9.9.9", TEXT), "")

    def test_render_escapes_and_formats(self):
        self.assertEqual(
            render(section("2.0.0", TEXT)),
            "<h4>Added</h4><ul><li><strong>New</strong> <code>x&lt;y</code> thing</li></ul>")

    def test_patch_release_includes_its_base_release(self):
        text = ("## [2.1.0.2] - d\n- c\n\n## [2.1.0.1] - d\n- b\n\n"
                "## [2.1.0] - d\n- a\n\n## [2.0.9] - d\n- z\n")
        self.assertEqual(versions("2.1.0.2", text), ["2.1.0.2", "2.1.0.1", "2.1.0"])
        self.assertEqual(versions("2.1.0", text), ["2.1.0"])
        self.assertEqual(versions("2.0.9", text), ["2.0.9"])
        self.assertEqual(versions("9.9.9", text), [])

    def test_neighbours_follow_file_order_across_jumps(self):
        self.assertEqual(neighbours("2.4.6", JUMPS), ("2.4.4.1", None))
        self.assertEqual(neighbours("2.4.4.1", JUMPS), ("2.3.9.2", "2.4.6"))
        self.assertEqual(neighbours("2.3.9", JUMPS), (None, "2.4.4.1"))
        self.assertEqual(neighbours("9.9.9", JUMPS), (None, None))

    def test_shipped_notes_cover_the_current_version(self):
        with open(os.path.join(REPO_ROOT, "VERSION")) as f:
            version = f.read().strip()
        self.assertTrue(section(version, NOTES_PATH.read_text(encoding="utf-8")))

    def _client(self, settings, user="ann"):
        app = Flask(__name__)
        app.secret_key = "t"
        app.register_blueprint(release_api.bp)
        storage = Mock()
        storage.get_settings.side_effect = lambda: settings
        storage.merge_settings.side_effect = lambda patch_: settings.setdefault(
            release_api.SEEN_KEY, {}).update(patch_[release_api.SEEN_KEY])
        patcher = patch.object(release_api, "get_storage", return_value=storage)
        patcher.start()
        self.addCleanup(patcher.stop)
        client = app.test_client()
        if user:
            with client.session_transaction() as s:
                s["user"] = user
        return client

    def test_unseen_until_marked_and_again_after_upgrade(self):
        settings = {}
        with patch.object(release_api, "notes_html", return_value="<p>n</p>"), \
             patch.object(release_api, "VERSION", "2.0.0"):
            client = self._client(settings)
            self.assertTrue(client.get("/api/release-notes").get_json()["unseen"])
            client.post("/api/release-notes/seen")
            self.assertFalse(client.get("/api/release-notes").get_json()["unseen"])
            with patch.object(release_api, "VERSION", "2.1.0"):
                self.assertTrue(client.get("/api/release-notes").get_json()["unseen"])

    def test_no_section_never_auto_shows(self):
        with patch.object(release_api, "notes_html", return_value=""):
            self.assertFalse(self._client({}).get("/api/release-notes").get_json()["unseen"])

    def test_signed_out_cannot_mark_seen(self):
        self.assertEqual(self._client({}, user=None).post("/api/release-notes/seen").status_code, 401)

    def test_for_param_walks_across_jumps(self):
        with patch.object(release_api, "read_text", return_value=JUMPS), \
             patch.object(release_api, "notes_html", return_value="<p>n</p>"), \
             patch.object(release_api, "VERSION", "2.4.6"):
            data = self._client({}).get("/api/release-notes?for=2.4.4.1").get_json()
            self.assertEqual(data["version"], "2.4.4.1")
            self.assertEqual(data["prev"], "2.3.9.2")
            self.assertEqual(data["next"], "2.4.6")
            self.assertEqual(
                self._client({}).get("/api/release-notes?for=9.9.9").status_code, 404)

    def test_default_response_carries_neighbours(self):
        with patch.object(release_api, "read_text", return_value=JUMPS), \
             patch.object(release_api, "notes_html", return_value="<p>n</p>"), \
             patch.object(release_api, "VERSION", "2.4.6"):
            data = self._client({}).get("/api/release-notes").get_json()
            self.assertEqual(data["prev"], "2.4.4.1")
            self.assertIsNone(data["next"])

    def test_browsing_is_never_unseen_and_never_marks_seen(self):
        with patch.object(release_api, "read_text", return_value=JUMPS), \
             patch.object(release_api, "notes_html", return_value="<p>n</p>"), \
             patch.object(release_api, "VERSION", "2.4.6"):
            settings = {}
            client = self._client(settings)
            self.assertFalse(
                client.get("/api/release-notes?for=2.4.4.1").get_json()["unseen"])
            self.assertNotIn(release_api.SEEN_KEY, settings)
            # The running version is still unseen after browsing.
            self.assertTrue(client.get("/api/release-notes").get_json()["unseen"])


if __name__ == "__main__":
    unittest.main()
