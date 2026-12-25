# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A finished whole-repo download leaves a marker in its folder (#206, step 4).

`.llamaman-download.json` records the repo, the commit and the files it
fetched, and when it finished. It's written only once every file is in: a
download that fails leaves none, and one that starts over in a folder removes
the old marker until it finishes. Single-file downloads write none."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.downloader as downloader

MARKER = ".llamaman-download.json"
COMMIT = "c0ffee1234567890c0ffee1234567890c0ffee12"
FILES = [{"name": "config.json", "size": 2, "sha256": ""},
         {"name": "model.safetensors", "size": 2, "sha256": "ab"},
         {"name": "sub/tokenizer.json", "size": 2, "sha256": ""}]


class MarkerTests(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = tmp.name
        self.dir = os.path.join(self.base, "o--r")
        os.makedirs(self.dir)
        self.fail_on = None

    def fake_download(self, name, **kw):
        if name == self.fail_on:
            raise RuntimeError(f"connection reset fetching {name}")
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("xx")

    def run_downloader(self, filename=""):
        with patch.multiple(downloader, local_dir=self.dir, repo_id="o/r", filename=filename,
                            revision=COMMIT, extra_files=[], joins={},
                            list_repo_files=lambda *a, **k: [dict(f) for f in FILES],
                            download_file=self.fake_download,
                            _write_progress=lambda **kw: None), \
                self.assertRaises(SystemExit) as done:
            downloader.main()
        return done.exception.code

    def marker(self):
        path = os.path.join(self.dir, MARKER)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def test_a_finished_whole_repo_download_records_repo_commit_and_files(self):
        self.assertEqual(self.run_downloader(), 0)
        m = self.marker()
        self.assertIsNotNone(m, "no marker written")
        self.assertEqual(m["repo_id"], "o/r")
        self.assertEqual(m["commit"], COMMIT)
        self.assertEqual(m["files"], ["config.json", "model.safetensors", "sub/tokenizer.json"])
        self.assertTrue(m["completed_at"])

    def test_a_failed_download_leaves_no_marker(self):
        self.fail_on = "model.safetensors"
        self.assertEqual(self.run_downloader(), 1)
        self.assertIsNone(self.marker())

    def test_starting_over_removes_an_old_marker_until_it_finishes(self):
        with open(os.path.join(self.dir, MARKER), "w") as f:
            json.dump({"repo_id": "o/r", "commit": "old"}, f)
        self.fail_on = "sub/tokenizer.json"
        self.assertEqual(self.run_downloader(), 1)
        self.assertIsNone(self.marker())
        self.fail_on = None
        self.assertEqual(self.run_downloader(), 0)
        self.assertEqual(self.marker()["commit"], COMMIT)

    def test_a_single_file_download_writes_no_marker(self):
        self.assertEqual(self.run_downloader(filename="model.safetensors"), 0)
        self.assertIsNone(self.marker())

    def test_the_marker_does_not_change_what_the_library_lists(self):
        self.run_downloader()
        from api.models import model_folders
        with patch("config.MODELS_DIR", self.base):
            folders = model_folders(self.base)
        self.assertEqual([p.name for p in folders], ["o--r"])


if __name__ == "__main__":
    unittest.main()
