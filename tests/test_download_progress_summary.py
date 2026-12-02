# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""progress_summary: the per-download totals the downloads list (and the
cluster snapshot) carry so list views can draw a progress bar."""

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

import api.downloads as dl_api


class ProgressSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(dl_api, "_download_progress_path",
                               lambda dl_id: os.path.join(self.tmp.name, f"{dl_id}.json"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write(self, dl_id, parts):
        with open(os.path.join(self.tmp.name, f"{dl_id}.json"), "w") as f:
            json.dump({"parts": parts}, f)

    def test_sums_parts_and_counts_finished_files(self):
        self._write("d1", [
            {"size": 100, "downloaded": 100, "speed": 0, "status": "done"},
            {"size": 300, "downloaded": 120, "speed": 50, "status": "downloading"},
        ])
        s = dl_api.progress_summary({"id": "d1", "status": "downloading"})
        self.assertEqual(s, {"bytes_done": 220, "bytes_total": 400, "speed": 50, "files": 2, "files_done": 1,
                             "parts": [[100, 100], [120, 300]]})

    def test_single_file_has_no_parts(self):
        self._write("d6", [{"size": 10, "downloaded": 5, "status": "downloading"}])
        self.assertNotIn("parts", dl_api.progress_summary({"id": "d6", "status": "downloading"}))

    def test_paused_download_reports_no_speed(self):
        self._write("d2", [{"size": 300, "downloaded": 120, "speed": 50, "status": "downloading"}])
        self.assertEqual(dl_api.progress_summary({"id": "d2", "status": "paused"})["speed"], 0)

    def test_finished_or_unknown_downloads_have_no_summary(self):
        self._write("d3", [{"size": 1, "downloaded": 1, "status": "done"}])
        self.assertIsNone(dl_api.progress_summary({"id": "d3", "status": "completed"}))
        self.assertIsNone(dl_api.progress_summary({"id": "missing", "status": "downloading"}))

    def test_public_download_adds_progress_only_when_known(self):
        self._write("d4", [{"size": 10, "downloaded": 5, "speed": 1, "status": "downloading"}])
        self.assertIn("progress", dl_api.public_download({"id": "d4", "status": "downloading"}))
        self.assertNotIn("progress", dl_api.public_download({"id": "d5", "status": "failed"}))


if __name__ == "__main__":
    unittest.main()
