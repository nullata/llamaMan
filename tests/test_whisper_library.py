# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Tests for whisper.cpp models in the library, at launch and as
recommended downloads (#227, stage B).

A whisper model is one ggml .bin file, told apart from every other .bin by
its header: the "ggml" magic, then whisper's settings (an audio context of
1500, a text context of 448, 80 or 128 mel bands). The library lists it as
speech-to-text, run by whisper.cpp only; whisper.cpp runs nothing else.
"""

import os
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.engines as engines_api
from api.models import discover_models
from core.engines import (describe_engines, file_engine_models, file_only_engine, page_engines,
                          parse_engine, validate_launch)

MAGIC = 0x67676D6C
# n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer,
# n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype
BASE = (51865, 1500, 512, 8, 6, 448, 512, 8, 6, 80, 1)            # ggml-base.bin
LARGE_V3_TURBO = (51866, 1500, 1280, 20, 32, 448, 1280, 20, 4, 128, 2008)
# A pre-GGUF llama.cpp model: the same magic, then n_vocab, n_embd, n_mult, ...
OLD_LLAMA = (32000, 4096, 256, 32, 32, 128, 1, 0, 0, 0, 0)

REPO = "ggerganov/whisper.cpp"
RECOMMENDED = [f"ggml-{n}.bin" for n in (
    "tiny", "tiny-q5_1", "tiny-q8_0", "base", "base-q5_1", "base-q8_0",
    "small", "small-q5_1", "small-q8_0", "medium", "medium-q5_0", "medium-q8_0",
    "large-v3-turbo", "large-v3-turbo-q5_0", "large-v3-turbo-q8_0")]


def _write(path, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def _ggml(path, hparams):
    return _write(path, struct.pack("<I11i", MAGIC, *hparams) + b"\0" * 1024)


class _Dir(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def p(self, *parts):
        return os.path.join(self.dir, *parts)

    def _listed(self):
        return {m["path"]: m for m in discover_models(self.dir)}


class LibraryTests(_Dir):

    def test_a_whisper_model_is_listed_as_speech_to_text(self):
        path = _ggml(self.p("ggml-base--ggerganov--whisper.cpp", "ggml-base.bin"), BASE)
        m = self._listed().get(path)
        self.assertIsNotNone(m, "the whisper model is not in the library")
        self.assertEqual(m["name"], "ggml-base")
        self.assertEqual(m["type"], "ggml")
        self.assertEqual(m["kind"], "speech-to-text")
        self.assertEqual(m["engine_only"], "whisper")
        self.assertEqual(m["engine_models"], {"whisper": path})
        self.assertEqual(m["size_bytes"], os.path.getsize(path))

    def test_large_v3_models_have_128_mel_bands(self):
        path = _ggml(self.p("turbo", "ggml-large-v3-turbo-q5_0.bin"), LARGE_V3_TURBO)
        self.assertEqual(self._listed()[path]["engine_only"], "whisper")

    def test_it_is_told_by_its_header_not_its_name(self):
        path = _ggml(self.p("mine", "my-transcriber.bin"), BASE)
        self.assertIn(path, self._listed())

    def test_other_bin_files_are_not_listed(self):
        others = [
            _write(self.p("pt", "pytorch_model.bin"), os.urandom(2048)),
            _ggml(self.p("old", "ggml-model-q4_0.bin"), OLD_LLAMA),
            _write(self.p("short", "ggml-tiny.bin"), struct.pack("<I", MAGIC)),
            _write(self.p("empty", "ggml-small.bin"), b""),
        ]
        listed = self._listed()
        for path in others:
            self.assertNotIn(path, listed, path)
            self.assertEqual(file_engine_models(path), {}, path)

    def test_a_model_folder_with_a_bin_stays_one_folder(self):
        folder = self.p("some-model")
        _write(os.path.join(folder, "config.json"), b"{}")
        _write(os.path.join(folder, "pytorch_model.bin"), os.urandom(2048))
        listed = self._listed()
        self.assertIn(folder, listed)
        self.assertNotIn(os.path.join(folder, "pytorch_model.bin"), listed)

    def test_only_whisper_claims_it(self):
        path = _ggml(self.p("w", "ggml-base.bin"), BASE)
        self.assertEqual(file_engine_models(path), {"whisper": path})
        self.assertEqual(file_only_engine(path), "whisper")


class LaunchTests(_Dir):

    def setUp(self):
        super().setUp()
        self.whisper = _ggml(self.p("w", "ggml-base.bin"), BASE)
        self.gguf = _write(self.p("m", "model.gguf"), b"GGUF" + b"\0" * 64)
        self.other_bin = _write(self.p("pt", "pytorch_model.bin"), os.urandom(2048))

    def test_a_whisper_model_runs_on_whisper_without_naming_it(self):
        self.assertEqual(parse_engine({}, self.whisper), ("whisper", None))

    def test_llamacpp_refuses_a_whisper_model(self):
        _name, err = parse_engine({"engine": "llamacpp"}, self.whisper)
        self.assertIsNotNone(err)
        self.assertIn("whisper.cpp", err)

    def test_whisper_refuses_a_gguf(self):
        _name, err = parse_engine({"engine": "whisper"}, self.gguf)
        self.assertIsNotNone(err, "whisper.cpp accepted a GGUF")
        self.assertIn("speech-to-text", err)

    def test_whisper_refuses_another_bin(self):
        _name, err = parse_engine({"engine": "whisper"}, self.other_bin)
        self.assertIsNotNone(err, "whisper.cpp accepted a file that isn't a whisper model")

    def test_a_launch_of_a_gguf_on_whisper_is_refused(self):
        _name, _opts, err = validate_launch({"engine": "whisper"}, self.gguf, "cuda")
        self.assertIsNotNone(err)

    def test_a_file_this_node_lacks_is_left_to_the_node_that_has_it(self):
        # Presets are shared: one can be saved from a node without the file.
        # Launching checks it again on the node that runs it.
        self.assertEqual(parse_engine({"engine": "whisper"}, self.p("elsewhere", "ggml-base.bin")),
                         ("whisper", None))


class RecommendedTests(unittest.TestCase):

    def _recommended(self):
        found = [e for e in page_engines() if e["name"] == "whisper"]
        if not found:
            raise AssertionError("there is no whisper engine")
        return found[0].get("recommended")

    def test_the_recommended_models(self):
        rec = self._recommended()
        self.assertIsNotNone(rec, "whisper.cpp recommends no models")
        self.assertEqual([m["id"] for m in rec], RECOMMENDED)
        for m in rec:
            self.assertEqual(m["repo_id"], REPO)
            self.assertEqual(m["filename"], m["id"])
            self.assertGreater(m["size_bytes"], 30_000_000)
            self.assertTrue(m["label"])

    def test_they_are_all_multilingual(self):
        self.assertFalse([m["id"] for m in self._recommended() or [] if ".en" in m["id"]])


class RecommendedStateTests(unittest.TestCase):
    """On a node, each recommended model says whether it is downloaded or
    being downloaded (the launch form's models list)."""

    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        for p in (patch("api.downloads.MODELS_DIR", self.models),
                  patch.dict("core.state.downloads", {}, clear=True)):
            p.start()
            self.addCleanup(p.stop)
        self.path = os.path.join(self.models, "ggml-base--ggerganov--whisper.cpp", "ggml-base.bin")

    def _state(self, model_id):
        (d,) = [e for e in describe_engines(None) if e["name"] == "whisper"]
        (m,) = [m for m in d["recommended"] if m["id"] == model_id]
        return m

    def _download(self, status, started_at=1):
        from core.state import downloads
        downloads[f"dl-{started_at}"] = {"id": f"dl-{started_at}", "status": status, "started_at": started_at,
                                         "engine_model": "ggml-base.bin", "repo_id": REPO,
                                         "filename": "ggml-base.bin", "dest_path": os.path.dirname(self.path)}

    def test_a_model_not_downloaded(self):
        m = self._state("ggml-base.bin")
        self.assertIs(m.get("downloaded"), False)
        self.assertIsNone(m.get("download"))

    def test_a_downloaded_model(self):
        _ggml(self.path, BASE)
        self.assertIs(self._state("ggml-base.bin").get("downloaded"), True)
        self.assertIs(self._state("ggml-tiny.bin").get("downloaded"), False)

    def test_a_model_being_downloaded_shows_its_download(self):
        _ggml(self.path, BASE)      # the part written so far
        self._download("failed", started_at=1)
        self._download("downloading", started_at=2)
        m = self._state("ggml-base.bin")
        self.assertEqual(m.get("download"), {"id": "dl-2", "status": "downloading"})
        self.assertIs(m["downloaded"], False, "an unfinished file is not a model")

    def test_a_finished_download_is_a_downloaded_model(self):
        _ggml(self.path, BASE)
        self._download("completed")
        m = self._state("ggml-base.bin")
        self.assertIs(m["downloaded"], True)

    def test_the_pages_list_has_no_node_state(self):
        (d,) = [e for e in page_engines() if e["name"] == "whisper"]
        self.assertNotIn("downloaded", d["recommended"][0])


class RecommendedDownloadTests(unittest.TestCase):

    def setUp(self):
        self.models = tempfile.mkdtemp()
        app = Flask(__name__)
        app.register_blueprint(engines_api.bp)
        self.client = app.test_client()
        self.patches = [patch("api.downloads.MODELS_DIR", self.models),
                        patch("api.engines.get_vendor", return_value=None)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        shutil.rmtree(self.models, ignore_errors=True)

    def _post(self, body):
        with patch("api.downloads.start_download", return_value=({"id": "dl-1", "status": "queued"}, None, 201)) as start:
            resp = self.client.post("/api/engines/whisper/download", json=body)
        return resp, start

    def test_a_recommended_model_downloads_from_its_repo(self):
        resp, start = self._post({"model": "ggml-base-q5_1.bin", "speed_limit_mbps": 5})
        self.assertEqual(resp.status_code, 201, resp.get_json())
        args, kwargs = start.call_args
        self.assertEqual(args[:2], (REPO, "ggml-base-q5_1.bin"))
        self.assertEqual(args[4], 5.0)
        # Into the folder a download of that file always uses, so the same
        # file fetched from the Downloads tab is the same model.
        self.assertIsNone(kwargs.get("dest_path"))
        self.assertEqual(kwargs.get("extra"), {"engine_model": "ggml-base-q5_1.bin"})

    def test_a_model_it_doesnt_recommend_is_refused(self):
        resp, start = self._post({"model": "ggml-large-v1.bin"})
        self.assertEqual(resp.status_code, 400)
        start.assert_not_called()

    def test_a_downloaded_model_is_not_fetched_again(self):
        _ggml(os.path.join(self.models, "ggml-base--ggerganov--whisper.cpp", "ggml-base.bin"), BASE)
        resp, start = self._post({"model": "ggml-base.bin"})
        self.assertEqual(resp.status_code, 409)
        start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
