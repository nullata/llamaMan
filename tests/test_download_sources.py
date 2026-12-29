# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""One download, files from several repos (#229): a Strata build's model file
comes from one repo and its companions from others (Muse-Glimmer's Unsloth
builds read the drafter and the picture reader from ISTA-DASLab's repo).
Each extra source names the file's name in the download folder and the repo,
revision and path it is fetched from."""

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.downloads as D
import core.downloader as downloader

MODEL = "Model-Q4_K.gguf"
MMPROJ = "mmproj-Q8_0.gguf"
# A model file its repo holds under another name (NemoChonk's CHiPS packs).
OWN, HELD = "Model-CHiPS-Ultra.strata", "Model-Ultra.strata"
SOURCES = [{"name": MMPROJ, "repo": "other/repo", "revision": "abc", "path": "sub/" + MMPROJ}]
LISTINGS = {"main/repo": [{"name": MODEL, "size": 5}, {"name": HELD, "size": 7}],
            "other/repo": [{"name": "sub/" + MMPROJ, "size": 3}]}


def _listing(repo="main/repo", token=None, rev=None):
    return [dict(f) for f in LISTINGS.get(repo, [])]


class StartTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.started = []
        self.addCleanup(self._forget)

    def _forget(self):
        with D.downloads_lock:
            for i in self.started:
                D.downloads.pop(i, None)

    def start(self, sources=SOURCES, listing=_listing, filename=MODEL, **kw):
        with patch.object(D, "list_repo_files", side_effect=listing) as lister, \
                patch.object(D, "_spawn_download_process",
                             return_value=(Mock(pid=1), None, "log")) as spawn, \
                patch.object(D, "save_state"):
            dl, err, code = D.start_download("main/repo", filename, "", "", 0, dest_path=self.tmp.name,
                                             revision="r1", record_source=False, extra_sources=sources, **kw)
        if dl:
            self.started.append(dl["id"])
        return dl, err, code, spawn, lister

    def test_the_start_checks_each_repo_for_its_files(self):
        dl, err, _, spawn, lister = self.start()
        self.assertIsNone(err)
        self.assertEqual(dl["extra_sources"], SOURCES)
        self.assertEqual(spawn.call_args.kwargs["extra_sources"], SOURCES)
        self.assertIn(("other/repo", None, "abc"), [c.args for c in lister.call_args_list])

    def test_a_source_its_repo_lacks_is_refused(self):
        gone = [{**SOURCES[0], "path": "gone.gguf"}]
        dl, err, code, _, _ = self.start(gone)
        self.assertIsNone(dl)
        self.assertEqual((code, err), (400, "other/repo has no gone.gguf"))

    def test_a_repo_that_cannot_be_listed_is_refused(self):
        def listing(repo="main/repo", token=None, rev=None):
            if repo == "other/repo":
                raise RuntimeError("401")
            return _listing(repo)
        _, err, code, _, _ = self.start(listing=listing)
        self.assertEqual((code, err), (502, "Could not list files in other/repo: 401"))

    def test_the_sources_are_the_downloads_files(self):
        dl, _, _, _, _ = self.start()
        self.assertIn(MMPROJ, D._download_target_files(dl))

    def test_a_source_already_whole_is_kept(self):
        with open(os.path.join(self.tmp.name, MMPROJ), "wb") as f:
            f.write(b"abc")
        dl, _, _, _, _ = self.start()
        self.assertEqual(dl["kept_files"], [MMPROJ])
        with patch.object(D, "cleanup_download_files") as cleanup:
            D._cleanup_download(dl)
        self.assertNotIn(MMPROJ, cleanup.call_args.args[1])

    def test_a_restart_keeps_the_sources(self):
        dl = {"id": "d", "repo_id": "main/repo", "dest_path": "/x", "filename": MODEL, "extra_sources": SOURCES}
        with patch.object(D, "_spawn_download_process", return_value=(Mock(), Mock(), "/l")) as spawn:
            D._restart_existing_download(dl)
        self.assertEqual(spawn.call_args.kwargs["extra_sources"], SOURCES)

    def test_a_model_file_is_saved_under_its_own_name(self):
        dl, err, _, spawn, _ = self.start(filename=OWN, filename_path=HELD)
        self.assertIsNone(err)
        self.assertEqual((dl["filename"], dl["filename_path"]), (OWN, HELD))
        self.assertEqual((spawn.call_args.args[3], spawn.call_args.kwargs["filename_path"]), (OWN, HELD))
        self.assertIn(OWN, D._download_target_files(dl))
        self.assertNotIn(HELD, D._download_target_files(dl))

    def test_a_model_file_its_repo_lacks_is_refused(self):
        dl, err, code, _, _ = self.start(filename=OWN, filename_path="gone.strata")
        self.assertIsNone(dl)
        self.assertEqual((code, err), (400, "main/repo has no gone.strata"))

    def test_a_restart_keeps_the_model_files_path(self):
        dl = {"id": "d", "repo_id": "main/repo", "dest_path": "/x", "filename": OWN, "filename_path": HELD}
        with patch.object(D, "_spawn_download_process", return_value=(Mock(), Mock(), "/l")) as spawn:
            D._restart_existing_download(dl)
        self.assertEqual(spawn.call_args.kwargs["filename_path"], HELD)

    def test_the_env_carries_the_model_files_path(self):
        with patch("api.downloads.get_storage") as st:
            st.return_value.get_settings.return_value = {}
            self.assertEqual(D._build_download_env("r", "/d", OWN, "", 0, filename_path=HELD)["HF_FILENAME_PATH"], HELD)
            self.assertEqual(D._build_download_env("r", "/d", OWN, "", 0)["HF_FILENAME_PATH"], "")

    def test_the_env_carries_the_sources(self):
        with patch("api.downloads.get_storage") as st:
            st.return_value.get_settings.return_value = {}
            env = D._build_download_env("r", "/d", "f", "", 0, extra_sources=SOURCES)
            self.assertEqual(json.loads(env["HF_EXTRA_SOURCES"]), SOURCES)
            self.assertEqual(D._build_download_env("r", "/d", "f", "", 0)["HF_EXTRA_SOURCES"], "[]")


class DownloaderTests(unittest.TestCase):

    def run_main(self, sources, listing=_listing, filename=MODEL, filename_path=""):
        fetched = []
        with tempfile.TemporaryDirectory() as d, \
                patch.multiple(downloader, local_dir=d, repo_id="main/repo", filename=filename, revision="r1",
                               filename_path=filename_path,
                               extra_files=[], joins={}, only_files=[], extra_sources=sources,
                               list_repo_files=listing,
                               download_file=lambda name, **kw: fetched.append((name, kw.get("src"))),
                               _write_progress=lambda **kw: None), \
                self.assertRaises(SystemExit) as done:
            downloader.main()
        return done.exception.code, fetched

    def test_each_file_comes_from_its_own_repo(self):
        code, fetched = self.run_main(SOURCES)
        self.assertEqual(code, 0)
        self.assertEqual(fetched, [(MODEL, None), (MMPROJ, SOURCES[0])])

    def test_the_model_file_is_fetched_from_its_path_under_its_name(self):
        held = {"name": OWN, "repo": "main/repo", "revision": "r1", "path": HELD}
        for sources, want in (([], [(OWN, held)]), (SOURCES, [(OWN, held), (MMPROJ, SOURCES[0])])):
            code, fetched = self.run_main(sources, filename=OWN, filename_path=HELD)
            self.assertEqual((code, fetched), (0, want))

    def test_a_model_file_its_repo_lacks_fails_the_download(self):
        code, fetched = self.run_main([], filename=OWN, filename_path="gone.strata")
        self.assertEqual((code, fetched), (1, []))

    def test_a_source_its_repo_lacks_fails_the_download(self):
        code, fetched = self.run_main([{**SOURCES[0], "path": "gone.gguf"}])
        self.assertEqual((code, fetched), (1, []))

    def test_a_source_is_fetched_from_its_repo_into_the_folder_under_its_name(self):
        resp = Mock(status_code=416)
        with tempfile.TemporaryDirectory() as d, \
                patch.object(downloader, "local_dir", d), \
                patch.object(downloader, "repo_id", "main/repo"), \
                patch.object(downloader, "revision", "r1"), \
                patch("core.downloader.requests.get", return_value=resp) as get:
            open(os.path.join(d, MMPROJ), "wb").close()
            downloader.download_file(MMPROJ, src=SOURCES[0])
            self.assertFalse(os.path.exists(os.path.join(d, "sub")))
        self.assertEqual(get.call_args.args[0], "https://huggingface.co/other/repo/resolve/abc/sub/" + MMPROJ)

    def test_the_sources_are_read_from_the_environment(self):
        self.assertEqual(downloader.extra_sources, [])
        self.assertEqual(downloader.filename_path, "")


if __name__ == "__main__":
    unittest.main()
