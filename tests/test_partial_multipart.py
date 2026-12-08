"""#154: a multipart GGUF whose other shards aren't in the repo (ISTA-DASLab's
Qwen4-35B-A3B builds ship file 1 of 2; file 2 is a shared PLE table in ngram/).
The download fetches what the repo has and names what's missing; the library
marks the PLE table instead of listing it as a model."""
import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.downloads as downloads_api
from api.models import discover_models, is_ple_table
from core.downloader import missing_shards, resolve_filename
from core.state import downloads, downloads_lock

BUILD = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
REPO = [
    {"name": BUILD, "size": 10, "sha256": "abc"},
    {"name": "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", "size": 20},
    {"name": "mmproj-Qwen4-35B-A3B-BF16.gguf", "size": 5},
]


class ResolveTests(unittest.TestCase):
    def test_missing_shard_is_skipped_not_fatal(self):
        targets = resolve_filename(BUILD, REPO)
        self.assertEqual([t["name"] for t in targets], [BUILD])
        self.assertEqual(missing_shards(targets, REPO),
                         ["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"])

    def test_picking_shard_2_still_gets_shard_1(self):
        files = [{"name": f"m-{i:05d}-of-00003.gguf"} for i in (1, 2)]
        targets = resolve_filename("m-00002-of-00003.gguf", files)
        self.assertEqual([t["name"] for t in targets], ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf"])
        self.assertEqual(missing_shards(targets, files), ["m-00003-of-00003.gguf"])

    def test_complete_group_has_nothing_missing(self):
        files = [{"name": f"m-{i:05d}-of-00002.gguf"} for i in (1, 2)]
        targets = resolve_filename("m-00001-of-00002.gguf", files)
        self.assertEqual(len(targets), 2)
        self.assertEqual(missing_shards(targets, files), [])

    def test_single_file_has_nothing_missing(self):
        targets = resolve_filename("mmproj-Qwen4-35B-A3B-BF16.gguf", REPO)
        self.assertEqual(missing_shards(targets, REPO), [])

    def test_unknown_file_still_fails(self):
        with self.assertRaises(RuntimeError):
            resolve_filename("nope.gguf", REPO)


class StartDownloadTests(unittest.TestCase):
    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.logs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.addCleanup(shutil.rmtree, self.logs, True)
        for target, value in (("api.downloads.MODELS_DIR", self.models),
                              ("api.downloads.LOGS_DIR", self.logs),
                              ("config.MODELS_DIR", self.models),
                              ("api.downloads.save_state", Mock()),
                              ("api.downloads.record_model_source", Mock()),
                              ("api.downloads.record_model_sha", Mock()),
                              ("api.downloads.list_repo_files", Mock(return_value=REPO))):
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

    def _start(self, filename):
        proc = Mock(pid=1)
        spawn = Mock(return_value=(proc, Mock(), os.path.join(self.logs, "x.log")))
        with patch.object(downloads_api, "_spawn_download_process", spawn):
            return downloads_api.start_download("ISTA-DASLab/Qwen4", filename, "", "", 0)

    def test_download_starts_and_records_the_missing_shard(self):
        dl, err, code = self._start(BUILD)
        self.assertIsNone(err)
        self.assertEqual(code, 201)
        self.assertEqual(dl["missing_shards"], ["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"])

    def test_complete_download_has_no_missing_list(self):
        dl, err, _ = self._start("mmproj-Qwen4-35B-A3B-BF16.gguf")
        self.assertIsNone(err)
        self.assertNotIn("missing_shards", dl)


class PleTableTests(unittest.TestCase):
    """A PLE table is what llama.cpp's --ple takes: a GGUF holding only
    per_layer_token_embd.weight. The file's name and folder don't matter."""

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)

    def test_content_decides(self):
        from test_ple_pairing import write_gguf
        j = lambda *p: os.path.join(self.base, *p)
        self.assertTrue(is_ple_table(write_gguf(j("ngram", "Qwen4-35B-A3B-ngram-Q8_0.gguf"))))
        self.assertTrue(is_ple_table(write_gguf(j("any", "embeddings.gguf"))))
        self.assertFalse(is_ple_table(write_gguf(j("ngram", "model-ngram.gguf"),
                                                 tensors=("token_embd.weight", "output.weight"))))
        self.assertFalse(is_ple_table(write_gguf(j("x", "one.gguf"), tensors=("token_embd.weight",))))
        open(j("x", "empty.gguf"), "wb").close()
        self.assertFalse(is_ple_table(j("x", "empty.gguf")))
        self.assertFalse(is_ple_table(j("x", "missing.gguf")))

    def test_library_marks_the_table(self):
        from test_ple_pairing import write_gguf
        write_gguf(os.path.join(self.base, "q--ISTA", "ngram", "Qwen4-35B-A3B-ngram-Q8_0.gguf"))
        write_gguf(os.path.join(self.base, "q--ISTA", BUILD),
                   tensors=("token_embd.weight", "blk.0.attn_q.weight"))
        flags = {m["name"]: m.get("is_ple", False) for m in discover_models(self.base)}
        self.assertEqual(flags, {"Qwen4-35B-A3B-ngram-Q8_0": True, BUILD[:-5]: False})

if __name__ == "__main__":
    unittest.main()
