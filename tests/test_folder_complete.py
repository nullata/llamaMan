# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Incomplete model folders are never listed (#206, step 3).

The downloader writes a repo's files under their final names, so a folder
that is still downloading, paused or failed looks like a model. It isn't
listed while a whole-repo download into it is unfinished, while its weight
index names a file that isn't there, or while Hugging Face's own downloader
has .incomplete files for it."""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from api.models import discover_models


def _write(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode())


INDEX = "model.safetensors.index.json"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


class _Base(unittest.TestCase):

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)
        self.folder = os.path.join(self.base, "Qwen--Qwen3-8B")
        _write(os.path.join(self.folder, "config.json"), "{}")
        _write(os.path.join(self.folder, INDEX), json.dumps(
            {"metadata": {}, "weight_map": {"a.weight": SHARDS[0], "b.weight": SHARDS[1]}}))
        for name in SHARDS:
            _write(os.path.join(self.folder, name))

    def listed(self, downloads=None):
        with patch.dict("core.state.downloads", downloads or {}, clear=True):
            return [m["path"] for m in discover_models(self.base)]


class Downloads(_Base):

    def test_a_folder_whose_download_is_unfinished_is_not_listed(self):
        for status in ("downloading", "paused", "failed"):
            with self.subTest(status=status):
                dl = {"d1": {"id": "d1", "repo_id": "Qwen/Qwen3-8B", "filename": "",
                             "dest_path": self.folder, "status": status}}
                self.assertNotIn(self.folder, self.listed(dl))

    def test_a_folder_whose_download_completed_is_listed(self):
        dl = {"d1": {"id": "d1", "repo_id": "Qwen/Qwen3-8B", "filename": "",
                     "dest_path": self.folder, "status": "completed"}}
        self.assertIn(self.folder, self.listed(dl))

    def test_a_model_folder_inside_an_unfinished_download_is_not_listed(self):
        repo = os.path.join(self.base, "org--nested-repo")
        inner = os.path.join(repo, "model")
        _write(os.path.join(inner, "config.json"), "{}")
        dl = {"d1": {"id": "d1", "repo_id": "org/nested-repo", "filename": "",
                     "dest_path": repo, "status": "downloading"}}
        listed = self.listed(dl)
        self.assertNotIn(inner, listed)
        self.assertIn(self.folder, listed, "other folders stay listed")

    def test_a_single_file_downloading_beside_a_folder_doesnt_hide_it(self):
        dl = {"d1": {"id": "d1", "repo_id": "Qwen/Qwen3-8B", "filename": "README.md",
                     "dest_path": self.folder, "status": "downloading"}}
        self.assertIn(self.folder, self.listed(dl))


class WeightIndex(_Base):

    def test_a_complete_folder_is_listed(self):
        self.assertIn(self.folder, self.listed())

    def test_a_folder_missing_a_file_its_index_names_is_not_listed(self):
        os.remove(os.path.join(self.folder, SHARDS[1]))
        self.assertNotIn(self.folder, self.listed())

    def test_a_pytorch_bin_index_counts_too(self):
        _write(os.path.join(self.folder, "pytorch_model.bin.index.json"),
               json.dumps({"weight_map": {"a.weight": "pytorch_model-00001-of-00001.bin"}}))
        self.assertNotIn(self.folder, self.listed())

    def test_an_unreadable_index_is_incomplete(self):
        _write(os.path.join(self.folder, INDEX), '{"weight_map": {"a.weight": "mod')
        self.assertNotIn(self.folder, self.listed())

    def test_a_json_file_that_is_no_weight_index_is_ignored(self):
        _write(os.path.join(self.folder, "tokenizer.index.json"), json.dumps({"vocab": [1, 2]}))
        self.assertIn(self.folder, self.listed())


class HubDownloads(_Base):

    def test_a_folder_with_hub_incomplete_files_is_not_listed(self):
        _write(os.path.join(self.folder, ".cache", "huggingface", "download",
                            "abc123.incomplete"))
        self.assertNotIn(self.folder, self.listed())

    def test_finished_hub_metadata_doesnt_hide_it(self):
        _write(os.path.join(self.folder, ".cache", "huggingface", "download",
                            "config.json.metadata"), "abc\n")
        self.assertIn(self.folder, self.listed())


if __name__ == "__main__":
    unittest.main()
