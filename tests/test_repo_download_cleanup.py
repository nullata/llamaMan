# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A whole-repo download that has failed for good deletes its files (#206, step 4).

"For good" means no automatic retry is left to run: auto-retry is off, or its
attempts are used up. The disk space comes back straight away; Retry then
starts over. Files the download didn't write, and files another download owns,
stay. A single-file download that fails keeps its file, as before."""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.monitoring as monitoring
from core.state import downloads, downloads_lock

REPO_FILES = ["config.json", "model-00001-of-00002.safetensors", "sub/tokenizer.json"]


class CleanupTests(unittest.TestCase):

    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.logs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.addCleanup(shutil.rmtree, self.logs, True)
        self.dest = os.path.join(self.models, "o--r")
        self.spawn = Mock(return_value=(Mock(pid=2), Mock(), os.path.join(self.logs, "dl.log")))
        self.retry = (False, 3)
        for target, value in (("api.downloads.MODELS_DIR", self.models),
                              ("api.downloads.LOGS_DIR", self.logs),
                              ("config.MODELS_DIR", self.models),
                              ("api.downloads._spawn_download_process", self.spawn),
                              ("core.monitoring.save_state", Mock()),
                              ("core.monitoring._get_failed_download_retry_settings",
                               lambda: self.retry)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        with downloads_lock:
            saved = dict(downloads)
            downloads.clear()

        def put_back():
            with downloads_lock:
                downloads.clear()
                downloads.update(saved)
        self.addCleanup(put_back)

    def file(self, *parts):
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("x")
        return path

    def download(self, dl_id, filename="", status="downloading", attempts=0, parts=REPO_FILES):
        with downloads_lock:
            downloads[dl_id] = {"id": dl_id, "repo_id": "o/r", "filename": filename,
                                "dest_path": self.dest, "status": status, "pid": 0,
                                "revision": "c0ffee", "retry_attempts": attempts,
                                "_process": None, "_log_fh": None}
        with open(os.path.join(self.logs, f"dl-{dl_id}.progress.json"), "w") as f:
            json.dump({"parts": [{"name": n} for n in parts]}, f)

    def fail(self, dl_id="a"):
        monitoring._handle_download_exit(dl_id, 1)
        with downloads_lock:
            return downloads[dl_id]["status"]

    def written(self):
        return [self.file(self.dest, n) for n in REPO_FILES]

    def test_with_auto_retry_off_a_failed_download_deletes_its_files(self):
        self.written()
        self.download("a")
        self.assertEqual(self.fail(), "failed")
        self.assertFalse(os.path.exists(self.dest))
        self.assertTrue(os.path.isdir(self.models))

    def test_one_that_used_up_its_retries_deletes_its_files(self):
        self.retry = (True, 2)
        self.written()
        self.download("a", attempts=2)
        self.assertEqual(self.fail(), "failed")
        self.assertFalse(os.path.exists(self.dest))

    def test_one_that_will_be_retried_keeps_its_files(self):
        self.retry = (True, 2)
        files = self.written()
        self.download("a", attempts=1)
        self.assertEqual(self.fail(), "downloading")
        self.assertTrue(all(os.path.exists(f) for f in files))

    def test_files_it_did_not_write_stay(self):
        self.written()
        notes = self.file(self.dest, "notes.txt")
        self.download("a")
        self.fail()
        self.assertTrue(os.path.exists(notes))
        self.assertFalse(os.path.exists(os.path.join(self.dest, "config.json")))

    def test_files_another_download_owns_stay(self):
        self.written()
        theirs = self.file(self.dest, "m.gguf")
        self.download("done", filename="m.gguf", status="completed", parts=["m.gguf"])
        self.download("a", parts=[*REPO_FILES, "m.gguf"])
        self.fail()
        self.assertTrue(os.path.exists(theirs))
        self.assertFalse(os.path.exists(os.path.join(self.dest, "config.json")))

    def test_one_that_failed_before_listing_the_repo_leaves_no_empty_folder(self):
        os.makedirs(self.dest)
        self.download("a", parts=[])
        self.fail()
        self.assertFalse(os.path.exists(self.dest))

    def test_a_single_file_download_that_failed_keeps_its_file(self):
        gguf = self.file(self.dest, "m.gguf")
        self.download("a", filename="m.gguf", parts=["m.gguf"])
        self.assertEqual(self.fail(), "failed")
        self.assertTrue(os.path.exists(gguf))


if __name__ == "__main__":
    unittest.main()
