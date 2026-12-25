# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Restoring a model list follows the library's folder rules (#206, step 3).

A model folder counts as present only when the library would list it: a
half-downloaded folder is fetched again (the downloader resumes), and a
subfolder of a model is no model of its own. A folder that a download is
still writing is reported as queued under that download, never fetched by a
second one, which would write over the first's files."""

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

from flask import Flask

import api.restore as restore


def _write(path, data="{}"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(data)


class _Storage:
    def get_preset(self, path):
        return {}

    def save_preset(self, path, preset):
        pass


class RestoreFolders(unittest.TestCase):

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)
        self.repo = os.path.join(self.base, "Qwen--Qwen3-8B")
        _write(os.path.join(self.repo, "config.json"))
        _write(os.path.join(self.repo, "model.safetensors.index.json"),
               json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
        _write(os.path.join(self.repo, "model-00001-of-00001.safetensors"), "x")
        _write(os.path.join(self.repo, "text_encoder", "config.json"))
        self.queued = []

        def fake_queue(repo_id, filename, token, token_id):
            dl = {"id": f"new-{len(self.queued)}", "repo_id": repo_id, "filename": filename,
                  "dest_path": os.path.join(self.base, repo_id.replace("/", "--")),
                  "status": "downloading"}
            self.queued.append(dl)
            return dl, None

        for target, value in (
            ("api.restore.MODELS_DIR", self.base),
            ("api.downloads.MODELS_DIR", self.base),
            ("api.restore.get_storage", lambda: _Storage()),
            ("api.restore._queue_download", fake_queue),
            ("api.restore.save_state", lambda: None),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.dict("core.state.downloads", {}, clear=True)
        p.start()
        self.addCleanup(p.stop)
        from core.state import downloads
        self.downloads = downloads      # the records restore reads
        app = Flask(__name__)
        app.register_blueprint(restore.bp)
        self.client = app.test_client()

    def restore(self, *entries):
        r = self.client.post("/api/restore", json=list(entries))
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        return {x["name"]: x for x in r.get_json()["results"]}

    def test_a_complete_folder_is_present(self):
        res = self.restore({"name": "Qwen--Qwen3-8B", "type": "hf", "repo_id": "Qwen/Qwen3-8B"})
        self.assertEqual(res["Qwen--Qwen3-8B"]["status"], "present")
        self.assertEqual(self.queued, [])

    def test_a_subfolder_of_a_model_is_not_present(self):
        res = self.restore({"name": "text_encoder", "type": "hf"})
        self.assertEqual(res["text_encoder"]["status"], "missing")

    def test_a_half_downloaded_folder_is_fetched_again(self):
        os.remove(os.path.join(self.repo, "model-00001-of-00001.safetensors"))
        res = self.restore({"name": "Qwen--Qwen3-8B", "type": "hf", "repo_id": "Qwen/Qwen3-8B"})
        self.assertEqual(res["Qwen--Qwen3-8B"]["status"], "queued")
        self.assertEqual([(d["repo_id"], d["filename"]) for d in self.queued], [("Qwen/Qwen3-8B", "")])

    def test_a_folder_still_downloading_is_queued_under_that_download(self):
        self.downloads["dl-1"] = {"id": "dl-1", "repo_id": "Qwen/Qwen3-8B", "filename": "",
                                  "dest_path": self.repo, "status": "downloading"}
        res = self.restore({"name": "Qwen--Qwen3-8B", "type": "hf", "repo_id": "Qwen/Qwen3-8B"})
        self.assertEqual(res["Qwen--Qwen3-8B"]["status"], "queued")
        self.assertEqual(res["Qwen--Qwen3-8B"]["dl_id"], "dl-1")
        self.assertEqual(self.queued, [], "no second download into the same folder")

    def test_a_gguf_file_is_present_as_before(self):
        _write(os.path.join(self.base, "tiny-Q4_K_M.gguf"), "GGUF")
        res = self.restore({"name": "tiny-Q4_K_M", "type": "gguf", "repo_id": "org/tiny"})
        self.assertEqual(res["tiny-Q4_K_M"]["status"], "present")


if __name__ == "__main__":
    unittest.main()
