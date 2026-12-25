# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Each engine picks the files a whole-repo download fetches for it (#206, step 4).

A download started for an engine fetches only the repo files that engine
picks, and resume, retry and a restart of the app keep to them. One filter
for every engine would drop files some of them need (speech models ship
model.bin and ONNX, not safetensors). With no engine, or an engine that picks
nothing out (llama.cpp and Strata), every file is fetched as before."""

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

from flask import Flask

import api.downloads as downloads_api
import core.downloader as downloader
from core.engines import ENGINES
from core.engines.base import Engine
from core.state import downloads, downloads_lock

GB = 10 ** 9
REPO = [("config.json", 1000), ("model.safetensors", 10 * GB),
        ("pytorch_model.bin", 10 * GB), ("README.md", 100)]


class Weights(Engine):
    """Safetensors and their configs only: vLLM's rule, as its own."""
    name = "weights"
    label = "Weights"

    def repo_download_files(self, names):
        return [n for n in names if n.endswith((".json", ".safetensors"))]


class Nothing(Engine):
    name = "nothing"
    label = "Nothing"

    def repo_download_files(self, names):
        return []


def listing(files=REPO):
    resp = Mock(status_code=200)
    resp.json.return_value = {"sha": "c0ffee", "siblings": [
        {"rfilename": n, "size": s} for n, s in files]}
    return resp


class FilterTests(unittest.TestCase):

    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.logs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.addCleanup(shutil.rmtree, self.logs, True)
        self.spawn = Mock(return_value=(Mock(pid=1), Mock(), os.path.join(self.logs, "dl.log")))
        for p in (patch("api.downloads.MODELS_DIR", self.models),
                  patch("api.downloads.LOGS_DIR", self.logs),
                  patch("config.MODELS_DIR", self.models),
                  patch("api.downloads.save_state", Mock()),
                  patch("api.downloads.record_model_source", Mock()),
                  patch("api.downloads.record_model_sha", Mock()),
                  patch("api.downloads._spawn_download_process", self.spawn),
                  patch("core.downloader.requests.get", return_value=listing()),
                  patch("shutil.disk_usage", return_value=Mock(free=1000 * GB)),
                  patch.dict(ENGINES, {"weights": Weights(), "nothing": Nothing()})):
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

    def only_files(self, call=-1):
        return list(self.spawn.call_args_list[call].kwargs.get("only_files") or ())

    # -- engines ---------------------------------------------------------------

    def test_llamacpp_and_strata_pick_nothing_out(self):
        names = [n for n, _ in REPO]
        for name in ("llamacpp", "strata"):
            self.assertIsNone(ENGINES[name].repo_download_files(names), name)

    # -- starting --------------------------------------------------------------

    def test_a_download_for_an_engine_fetches_only_what_it_picks(self):
        dl, err, code = downloads_api.start_download("o/r", "", "", "", 0, engine="weights")
        self.assertEqual(code, 201, err)
        self.assertEqual(dl["engine"], "weights")
        self.assertEqual(self.only_files(), ["config.json", "model.safetensors"])

    def test_the_space_check_counts_only_what_it_picks(self):
        # 20 GB in the repo, 10 GB of it picked: fits in 15 GB.
        usage = Mock(return_value=Mock(free=15 * GB))
        with patch("shutil.disk_usage", usage):
            _, err, code = downloads_api.start_download("o/r", "", "", "", 0, engine="weights")
            self.assertEqual(code, 201, err)
            with downloads_lock:
                downloads.clear()
            _, err, code = downloads_api.start_download("o/r", "", "", "", 0)
            self.assertEqual(code, 507, err)

    def test_with_no_engine_every_file_is_fetched(self):
        dl, err, code = downloads_api.start_download("o/r", "", "", "", 0)
        self.assertEqual(code, 201, err)
        self.assertEqual(self.only_files(), [])
        self.assertNotIn("engine", dl)

    def test_an_engine_that_picks_nothing_out_fetches_every_file(self):
        dl, err, code = downloads_api.start_download("o/r", "", "", "", 0, engine="llamacpp")
        self.assertEqual(code, 201, err)
        self.assertEqual(self.only_files(), [])

    def test_an_unknown_engine_is_refused(self):
        dl, err, code = downloads_api.start_download("o/r", "", "", "", 0, engine="nope")
        self.assertEqual(code, 400)
        self.assertIn("unknown engine 'nope'", err)
        self.spawn.assert_not_called()

    def test_a_repo_with_nothing_the_engine_runs_is_refused(self):
        dl, err, code = downloads_api.start_download("o/r", "", "", "", 0, engine="nothing")
        self.assertEqual(code, 400)
        self.assertIn("o/r has no files Nothing runs", err)
        self.spawn.assert_not_called()

    def test_the_api_takes_the_engine(self):
        app = Flask(__name__)
        app.register_blueprint(downloads_api.bp)
        r = app.test_client().post("/api/downloads", json={"repo_id": "o/r", "engine": "weights"})
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        self.assertEqual(r.get_json()["engine"], "weights")
        self.assertEqual(self.only_files(), ["config.json", "model.safetensors"])

    # -- resume, retry and a restart keep to it ----------------------------------

    def test_resume_and_retry_fetch_the_same_files(self):
        dl, _, _ = downloads_api.start_download("o/r", "", "", "", 0, engine="weights")
        app = Flask(__name__)
        app.register_blueprint(downloads_api.bp)
        client = app.test_client()
        dl["status"] = "paused"
        self.assertEqual(client.post(f"/api/downloads/{dl['id']}/resume").status_code, 200)
        self.assertEqual(self.only_files(), ["config.json", "model.safetensors"])
        dl["status"] = "failed"
        self.assertEqual(client.post(f"/api/downloads/{dl['id']}/retry").status_code, 200)
        self.assertEqual(self.only_files(), ["config.json", "model.safetensors"])

    def test_the_files_and_engine_are_saved_and_read_back(self):
        from core import state
        dl, _, _ = downloads_api.start_download("o/r", "", "", "", 0, engine="weights")
        dl["status"] = "paused"
        storage = Mock()
        with patch("storage.get_storage", return_value=storage):
            state.save_state()
        rows = storage.save_state.call_args.args[1]
        row = next(r for r in rows if r["id"] == dl["id"])
        self.assertEqual(row["engine"], "weights")
        self.assertEqual(row["only_files"], ["config.json", "model.safetensors"])
        self.assertNotIn("only_files", downloads_api.public_download(dl), "not sent to the page")

        with downloads_lock:
            downloads.clear()
        storage.load_instances.return_value = []
        storage.load_downloads.return_value = json.loads(json.dumps(rows))
        with patch("storage.get_storage", return_value=storage), \
                patch("core.state.adopt_orphans", return_value=0):
            state.load_state()
        with downloads_lock:
            back = downloads[dl["id"]]
        self.assertEqual(back["engine"], "weights")
        downloads_api._restart_existing_download(back)
        self.assertEqual(self.only_files(), ["config.json", "model.safetensors"])

    def test_the_downloader_is_told_the_files(self):
        with patch("api.downloads.get_storage") as st:
            st.return_value.get_settings.return_value = {}
            env = downloads_api._build_download_env("o/r", "/d", "", "", 0, "", "c0ffee",
                                                    only_files=["config.json", "model.safetensors"])
        self.assertEqual(env["HF_ONLY_FILES"], "config.json\nmodel.safetensors")


class DownloaderTests(unittest.TestCase):
    """The downloader fetches only the files it's told, and its marker lists them."""

    def test_it_fetches_only_the_files_it_is_told(self):
        fetched = []
        with tempfile.TemporaryDirectory() as d:
            def fake_download(name, **kw):
                fetched.append(name)
                with open(os.path.join(d, name), "w") as f:
                    f.write("x")
            files = [{"name": n, "size": s, "sha256": ""} for n, s in REPO]
            with patch.multiple(downloader, local_dir=d, repo_id="o/r", filename="",
                                revision="c0ffee", extra_files=[], joins={},
                                only_files=["config.json", "model.safetensors"],
                                list_repo_files=lambda *a, **k: [dict(f) for f in files],
                                download_file=fake_download,
                                _write_progress=lambda **kw: None), \
                    self.assertRaises(SystemExit) as done:
                downloader.main()
            self.assertEqual(done.exception.code, 0)
            self.assertEqual(fetched, ["config.json", "model.safetensors"])
            with open(os.path.join(d, downloader.COMPLETE_MARKER)) as f:
                self.assertEqual(json.load(f)["files"], ["config.json", "model.safetensors"])

    def test_a_told_file_missing_from_the_repo_fails_the_download(self):
        with tempfile.TemporaryDirectory() as d, \
                patch.multiple(downloader, local_dir=d, repo_id="o/r", filename="",
                               revision="c0ffee", extra_files=[], joins={},
                               only_files=["config.json", "gone.safetensors"],
                               list_repo_files=lambda *a, **k: [{"name": "config.json", "size": 1}],
                               download_file=Mock(), _write_progress=lambda **kw: None), \
                self.assertRaises(SystemExit) as done:
            downloader.main()
        self.assertEqual(done.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
