# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A whole-repo download checks the disk has room before it starts (#206, step 4).

It adds up what's still to fetch (files already whole on disk count as done,
part-fetched ones count for what's left) and refuses when that's more than the
free space where the folder goes. Single-file downloads are unchanged."""

import os
import shutil
import tempfile
import unittest
from collections import namedtuple
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.downloads as downloads_api
from core.state import downloads, downloads_lock

GB = 10 ** 9
Usage = namedtuple("Usage", "total used free")


def listing(files):
    resp = Mock(status_code=200)
    resp.json.return_value = {"sha": "c0ffee", "siblings": [
        {"rfilename": name, "size": size} for name, size in files]}
    return resp


class SpaceTests(unittest.TestCase):

    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.logs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.addCleanup(shutil.rmtree, self.logs, True)
        self.spawn = Mock(return_value=(Mock(pid=1), Mock(), os.path.join(self.logs, "dl.log")))
        self.usage_paths = []
        for target, value in (("api.downloads.MODELS_DIR", self.models),
                              ("api.downloads.LOGS_DIR", self.logs),
                              ("config.MODELS_DIR", self.models),
                              ("api.downloads.save_state", Mock()),
                              ("api.downloads.record_model_source", Mock()),
                              ("api.downloads.record_model_sha", Mock()),
                              ("api.downloads._spawn_download_process", self.spawn)):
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

    def start(self, files, free, filename=""):
        def usage(path):
            self.usage_paths.append(path)
            if isinstance(free, Exception):
                raise free
            return Usage(10 * free, 9 * free, free)
        with patch("core.downloader.requests.get", return_value=listing(files)), \
                patch("shutil.disk_usage", usage):
            return downloads_api.start_download("o/r", filename, "", "", 0)

    def on_disk(self, name, size):
        path = os.path.join(downloads_api.default_dest_path("o/r", ""), name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.truncate(size)

    FILES = [("config.json", 1000), ("model-00001-of-00002.safetensors", 12 * GB),
             ("model-00002-of-00002.safetensors", 8 * GB)]

    def test_a_repo_bigger_than_the_free_space_is_refused(self):
        dl, err, code = self.start(self.FILES, free=10 * GB)
        self.assertIsNone(dl)
        self.assertEqual(code, 507)
        self.assertIn("not enough free space", err)
        self.assertIn("need 20.0 GB, 10.0 GB free", err)
        self.spawn.assert_not_called()

    def test_a_repo_that_fits_starts(self):
        dl, err, code = self.start(self.FILES, free=21 * GB)
        self.assertIsNone(err)
        self.assertEqual(code, 201)
        self.spawn.assert_called_once()

    def test_the_space_is_checked_where_the_folder_goes(self):
        self.start(self.FILES, free=21 * GB)
        self.assertTrue(self.usage_paths)
        dest = downloads_api.default_dest_path("o/r", "")
        for path in self.usage_paths:
            self.assertTrue(dest == path or dest.startswith(path.rstrip(os.sep) + os.sep), path)

    def test_files_already_on_disk_count_for_what_is_left(self):
        # 12 GB whole + 8 GB half-fetched: 4 GB (and the config) still to come.
        self.on_disk("model-00001-of-00002.safetensors", 12 * GB)
        self.on_disk("model-00002-of-00002.safetensors", 4 * GB)
        dl, err, code = self.start(self.FILES, free=5 * GB)
        self.assertIsNone(err)
        self.assertEqual(code, 201)
        with downloads_lock:
            downloads.clear()                   # not "already downloading"
        dl2, err, code = self.start([*self.FILES, ("extra.bin", 2 * GB)], free=5 * GB)
        self.assertEqual(code, 507, err)

    def test_files_of_unknown_size_count_as_nothing(self):
        dl, err, code = self.start([("config.json", None), ("model.bin", None)], free=0)
        self.assertEqual(code, 201, err)

    def test_free_space_that_cannot_be_read_does_not_block(self):
        dl, err, code = self.start(self.FILES, free=OSError("statvfs failed"))
        self.assertEqual(code, 201, err)

    def test_a_single_file_download_is_not_checked(self):
        dl, err, code = self.start(self.FILES, free=0, filename="model-00001-of-00002.safetensors")
        self.assertEqual(code, 201, err)


if __name__ == "__main__":
    unittest.main()
