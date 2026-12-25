# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A whole-repo download is pinned to one commit (#206, step 4).

It fetches the commit the repo was at when it started, and resume and retry
fetch that same commit: a repo that changes mid-download would otherwise leave
a folder mixing files from two commits. Single-file downloads are unchanged."""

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

from flask import Flask

import api.downloads as downloads_api
import api.restore as restore_api
import core.downloader as downloader
from core.state import downloads, downloads_lock

COMMIT = "c0ffee1234567890c0ffee1234567890c0ffee12"
FILES = [{"rfilename": "config.json", "size": 10},
         {"rfilename": "model.safetensors", "size": 100, "lfs": {"size": 100, "sha256": "ab"}}]


class FakeHub:
    """Hugging Face's model API: each revision of the repo is at a commit."""

    def __init__(self, commits=None, fail=None):
        self.commits = commits or {"main": COMMIT}
        self.fail = fail
        self.urls = []

    def get(self, url, headers=None, timeout=None):
        self.urls.append(url)
        if self.fail:
            raise self.fail
        rev = url.split("/revision/")[1].split("?")[0] if "/revision/" in url else "main"
        resp = Mock(status_code=200)
        resp.json.return_value = {"sha": self.commits.get(rev, rev), "siblings": FILES}
        return resp


class PinTests(unittest.TestCase):

    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.logs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.addCleanup(shutil.rmtree, self.logs, True)
        self.spawn = Mock(return_value=(Mock(pid=1), Mock(), os.path.join(self.logs, "dl.log")))
        for target, value in (("api.downloads.MODELS_DIR", self.models),
                              ("api.downloads.LOGS_DIR", self.logs),
                              ("api.restore.MODELS_DIR", self.models),
                              ("config.MODELS_DIR", self.models),
                              ("api.downloads.save_state", Mock()),
                              ("api.restore.save_state", Mock()),
                              ("api.downloads.record_model_source", Mock()),
                              ("api.downloads.record_model_sha", Mock()),
                              ("api.restore.record_model_source", Mock()),
                              ("api.downloads._spawn_download_process", self.spawn),
                              ("api.restore._spawn_download_process", self.spawn)):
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

    def hub(self, **kw):
        hub = FakeHub(**kw)
        p = patch("core.downloader.requests.get", hub.get)
        p.start()
        self.addCleanup(p.stop)
        return hub

    def spawned_revision(self, call=-1):
        return self.spawn.call_args_list[call].kwargs.get("revision", "")

    # -- the downloader can say which commit a revision is at -----------------

    def test_the_hub_listing_gives_the_commit_and_the_files(self):
        self.hub()
        commit, files = downloader.repo_snapshot("o/r", "")
        self.assertEqual(commit, COMMIT)
        self.assertEqual([f["name"] for f in files], ["config.json", "model.safetensors"])

    # -- starting -------------------------------------------------------------

    def test_a_whole_repo_download_saves_the_commit_it_started_from(self):
        self.hub()
        dl, err, code = downloads_api.start_download("o/r", "", "", "", 0)
        self.assertIsNone(err)
        self.assertEqual(code, 201)
        self.assertEqual(dl["revision"], COMMIT)
        self.assertEqual(self.spawned_revision(), COMMIT)

    def test_a_branch_is_pinned_to_the_commit_it_is_at(self):
        hub = self.hub(commits={"main": COMMIT, "dev": "d" * 40})
        dl, err, _ = downloads_api.start_download("o/r", "", "", "", 0, revision="dev")
        self.assertIsNone(err)
        self.assertEqual(dl["revision"], "d" * 40)
        self.assertIn("/revision/dev", hub.urls[0])

    def test_a_repo_that_cannot_be_listed_is_not_downloaded(self):
        self.hub(fail=RuntimeError("Repository not found: o/r"))
        dl, err, code = downloads_api.start_download("o/r", "", "", "", 0)
        self.assertIsNone(dl)
        self.assertEqual(code, 502)
        self.assertIn("Repository not found", err)
        self.spawn.assert_not_called()

    def test_a_single_file_download_is_not_pinned(self):
        self.hub()
        dl, err, _ = downloads_api.start_download("o/r", "config.json", "", "", 0)
        self.assertIsNone(err)
        self.assertNotIn("revision", dl)
        self.assertEqual(self.spawned_revision(), "")

    # -- resume and retry fetch the same commit, even after main moved --------

    def test_resume_and_retry_fetch_the_commit_it_started_from(self):
        hub = self.hub()
        dl, _, _ = downloads_api.start_download("o/r", "", "", "", 0)
        hub.commits["main"] = "e" * 40          # the repo moved on
        app = Flask(__name__)
        app.register_blueprint(downloads_api.bp)
        client = app.test_client()

        dl["status"] = "paused"
        self.assertEqual(client.post(f"/api/downloads/{dl['id']}/resume").status_code, 200)
        self.assertEqual(self.spawned_revision(), COMMIT)

        dl["status"] = "failed"
        self.assertEqual(client.post(f"/api/downloads/{dl['id']}/retry").status_code, 200)
        self.assertEqual(self.spawned_revision(), COMMIT)

    # -- restore fetches a folder the same way --------------------------------

    def test_restoring_a_folder_pins_its_commit(self):
        self.hub()
        app = Flask(__name__)
        app.register_blueprint(restore_api.bp)
        with patch("api.restore.get_storage", Mock()):
            r = app.test_client().post("/api/restore", json=[
                {"name": "o--r", "type": "hf", "repo_id": "o/r"}])
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(r.get_json()["results"][0]["status"], "queued")
        self.assertEqual(self.spawned_revision(), COMMIT)
        with downloads_lock:
            self.assertEqual([d.get("revision") for d in downloads.values()], [COMMIT])


if __name__ == "__main__":
    unittest.main()
