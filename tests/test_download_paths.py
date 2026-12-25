import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))

import api.downloads as downloads_api
from core.state import downloads, downloads_lock


class DownloadPathTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(downloads_api.bp)
        self.client = app.test_client()
        self.models = tempfile.mkdtemp()
        self.logs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.addCleanup(shutil.rmtree, self.logs, True)
        for target, value in (("api.downloads.MODELS_DIR", self.models),
                              ("api.downloads.LOGS_DIR", self.logs),
                              ("config.MODELS_DIR", self.models),
                              ("api.downloads.save_state", Mock())):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        with downloads_lock:
            saved = dict(downloads)
            downloads.clear()

        def restore():
            with downloads_lock:
                downloads.clear()
                downloads.update(saved)
        self.addCleanup(restore)

    def _file(self, *parts):
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x")
        return path

    def _record(self, dl_id, dest, filename, status, parts=None):
        with downloads_lock:
            downloads[dl_id] = {"id": dl_id, "dest_path": dest, "filename": filename,
                                "status": status, "pid": 0}
        if parts:
            with open(os.path.join(self.logs, f"dl-{dl_id}.progress.json"), "w") as f:
                json.dump({"parts": [{"name": n} for n in parts]}, f)

    def test_same_download_twice_is_refused_while_active(self):
        dest = downloads_api.default_dest_path("o/r", "")
        for status, code in (("downloading", 409), ("paused", 409), ("completed", None)):
            self._record("x", dest, "", status)
            spawn = Mock(side_effect=RuntimeError("spawned"))
            # A whole-repo download lists the repo first (#206): fake the hub.
            listing = Mock(status_code=200)
            listing.json.return_value = {"sha": "c0ffee", "siblings": [{"rfilename": "config.json", "size": 1}]}
            with patch.object(downloads_api, "_spawn_download_process", spawn), \
                    patch("core.downloader.requests.get", return_value=listing):
                dl, err, got = downloads_api.start_download("o/r", "", "", "", 0)
            if code:
                self.assertEqual(got, code)
                self.assertIn("already " + status, err)
                spawn.assert_not_called()
            else:
                spawn.assert_called_once()

    def test_same_filename_from_two_repos_gets_two_folders(self):
        a = downloads_api.default_dest_path("orga/vision", "mmproj.gguf")
        b = downloads_api.default_dest_path("orgb/vision", "mmproj.gguf")
        self.assertNotEqual(a, b)
        self.assertEqual(a, os.path.join(self.models, "mmproj--orga--vision"))

    def test_whole_repo_folder_includes_owner(self):
        self.assertNotEqual(downloads_api.default_dest_path("orga/m", ""),
                            downloads_api.default_dest_path("orgb/m", ""))

    def test_cancel_keeps_other_files_in_a_shared_folder(self):
        dest = os.path.join(self.models, "mmproj")
        done = self._file(dest, "F16", "mmproj.gguf")
        partial = self._file(dest, "BF16", "mmproj.gguf")
        self._record("a", dest, "F16/mmproj.gguf", "completed")
        self._record("b", dest, "BF16/mmproj.gguf", "downloading")

        self.assertEqual(self.client.delete("/api/downloads/b").status_code, 200)

        self.assertTrue(os.path.exists(done))
        self.assertFalse(os.path.exists(partial))
        self.assertFalse(os.path.exists(os.path.dirname(partial)))

    def test_cancel_keeps_a_file_a_completed_download_owns(self):
        dest = os.path.join(self.models, "m--o--r")
        done = self._file(dest, "m.gguf")
        self._record("a", dest, "m.gguf", "completed")
        self._record("b", dest, "m.gguf", "downloading")
        self.client.delete("/api/downloads/b")
        self.assertTrue(os.path.exists(done))

    def test_cancel_removes_every_shard_and_the_empty_folder(self):
        dest = os.path.join(self.models, "m")
        names = [f"m-{i:05d}-of-00002.gguf" for i in (1, 2)]
        for n in names:
            self._file(dest, n)
        self._record("a", dest, names[0], "paused")
        self.client.delete("/api/downloads/a")
        self.assertFalse(os.path.exists(dest))
        self.assertTrue(os.path.isdir(self.models))

    def test_remove_failed_whole_repo_download_deletes_only_listed_files(self):
        dest = os.path.join(self.models, "o--r")
        listed = self._file(dest, "config.json")
        other = self._file(dest, "notes.txt")
        self._record("a", dest, "", "failed", parts=["config.json", "../escape"])
        outside = self._file(self.models, "escape")
        self.client.delete("/api/downloads/a/remove")
        self.assertFalse(os.path.exists(listed))
        self.assertTrue(os.path.exists(other))
        self.assertTrue(os.path.exists(outside))


if __name__ == "__main__":
    unittest.main()
