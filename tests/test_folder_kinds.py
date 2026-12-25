# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Folder models sorted by kind (#206, step 3).

Each engine says which model folders it can run and what they hold: text,
speech-to-text or text-to-speech. The library tags a folder with the engines
that claim it and its kind, and a folder only one engine claims is that
engine's, like a .strata file. An engine can also name the files that mark
one of its folders, so a speech folder without a config.json is found. A
folder no engine claims is listed as before, with no engine and no kind.
Nothing in the scan names an engine: fake engines here do all of it."""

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
from core.engines import ENGINES, parse_engine
from core.engines.base import Engine


def _names(path):
    try:
        return os.listdir(path)
    except OSError:
        return []


class TextFolders(Engine):
    """Runs folders that hold safetensors weights (vLLM's rule, as its own)."""
    name = "textf"
    label = "TextF"

    def folder_kind(self, path):
        return "text" if any(n.endswith(".safetensors") for n in _names(path)) else None


class MoreTextFolders(TextFolders):
    name = "textg"
    label = "TextG"


class SpeechFolders(Engine):
    """Whisper-style folders (model.bin) and ONNX voices, found by *.onnx."""
    name = "speech"
    label = "Speech"
    folder_markers = ("*.onnx",)

    def folder_kind(self, path):
        names = _names(path)
        if "model.bin" in names:
            return "speech-to-text"
        if any(n.endswith(".onnx") for n in names):
            return "text-to-speech"
        return None


class OddKind(Engine):
    name = "odd"
    label = "Odd"

    def folder_kind(self, path):
        return "video"


def _write(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


class _Base(unittest.TestCase):

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)
        self.text = os.path.join(self.base, "Qwen3-8B--Qwen--Qwen3-8B")
        _write(os.path.join(self.text, "config.json"), b"{}")
        _write(os.path.join(self.text, "model.safetensors"))
        self.whisper = os.path.join(self.base, "Systran--faster-whisper-small")
        _write(os.path.join(self.whisper, "config.json"), b"{}")
        _write(os.path.join(self.whisper, "model.bin"))
        self.voice = os.path.join(self.base, "rhasspy--piper-voices", "en_US-amy-medium")
        _write(os.path.join(self.voice, "en_US-amy-medium.onnx"))
        _write(os.path.join(self.voice, "en_US-amy-medium.onnx.json"), b"{}")

    def entries(self, engines):
        with patch.dict(ENGINES, engines):
            return {m["path"]: m for m in discover_models(self.base)}


class FolderClaims(_Base):

    def test_a_folder_one_engine_claims_is_that_engines(self):
        m = self.entries({"textf": TextFolders()})[self.text]
        self.assertEqual(m["type"], "hf")
        self.assertEqual(m["kind"], "text")
        self.assertEqual(m["engine_only"], "textf")
        self.assertEqual(m["engine_models"], {"textf": self.text})

    def test_a_folder_two_engines_claim_names_both_and_has_no_owner(self):
        m = self.entries({"textf": TextFolders(), "textg": MoreTextFolders()})[self.text]
        self.assertEqual(m["kind"], "text")
        self.assertEqual(m["engine_models"], {"textf": self.text, "textg": self.text})
        self.assertNotIn("engine_only", m)

    def test_a_speech_folder_gets_its_kind(self):
        found = self.entries({"textf": TextFolders(), "speech": SpeechFolders()})
        self.assertEqual(found[self.whisper]["kind"], "speech-to-text")
        self.assertEqual(found[self.whisper]["engine_only"], "speech")
        self.assertEqual(found[self.text]["engine_only"], "textf")

    def test_a_folder_found_by_an_engines_own_marker(self):
        m = self.entries({"speech": SpeechFolders()}).get(self.voice)
        self.assertIsNotNone(m, "a voice folder without config.json is found by *.onnx")
        self.assertEqual(m["name"], "en_US-amy-medium")
        self.assertEqual(m["type"], "hf")
        self.assertEqual(m["kind"], "text-to-speech")
        self.assertEqual(m["engine_only"], "speech")

    def test_a_marked_folder_no_engine_claims_is_not_listed(self):
        class Shy(SpeechFolders):
            name = "shy"

            def folder_kind(self, path):
                return None
        self.assertNotIn(self.voice, self.entries({"shy": Shy()}))

    def test_an_unclaimed_folder_is_listed_as_before(self):
        m = self.entries({"speech": SpeechFolders()})[self.text]
        self.assertEqual(m["type"], "hf")
        for key in ("kind", "engine_only", "engine_models"):
            self.assertNotIn(key, m)

    def test_an_unknown_kind_is_not_a_claim(self):
        m = self.entries({"odd": OddKind()})[self.text]
        for key in ("kind", "engine_only", "engine_models"):
            self.assertNotIn(key, m)

    def test_llamacpp_and_strata_claim_no_folders(self):
        found = self.entries({})
        self.assertNotIn(self.voice, found)
        for path in (self.text, self.whisper):
            for key in ("kind", "engine_only", "engine_models"):
                self.assertNotIn(key, found[path])


class EngineHooks(unittest.TestCase):

    def test_the_base_engine_claims_no_folder_and_marks_none(self):
        eng = Engine()
        self.assertIsNone(eng.folder_kind("/models/anything"))
        self.assertEqual(tuple(eng.folder_markers), ())


class LaunchOwner(_Base):

    def test_a_folder_one_engine_claims_launches_there(self):
        with patch.dict(ENGINES, {"textf": TextFolders()}):
            self.assertEqual(parse_engine({}, self.text), ("textf", None))
            name, err = parse_engine({"engine": "llamacpp"}, self.text)
        self.assertEqual(name, "llamacpp")
        self.assertIn("TextF model", err or "")

    def test_an_unclaimed_folder_still_means_the_default(self):
        with patch.dict(ENGINES, {"speech": SpeechFolders()}):
            self.assertEqual(parse_engine({}, self.text), ("llamacpp", None))


class ClusterSnapshot(unittest.TestCase):

    def test_the_snapshot_carries_a_folders_kind(self):
        import api.cluster as cluster_api
        fake = [
            {"name": "plain", "path": "/models/plain.gguf", "type": "gguf",
             "quant": "Q4_K_M", "size_bytes": 1, "size_display": "1 B"},
            {"name": "whisper", "path": "/models/whisper", "type": "hf", "quant": "",
             "size_bytes": 2, "size_display": "2 B", "kind": "speech-to-text",
             "engine_only": "speech", "engine_models": {"speech": "/models/whisper"}},
        ]
        cluster_api._local_models_cache["at"] = 0.0
        cluster_api._local_models_cache["data"] = []
        try:
            with patch("api.models.discover_models", return_value=fake), \
                 patch("api.models.attach_model_sources", side_effect=lambda m, s: m):
                models = cluster_api._local_models_snapshot()
        finally:
            cluster_api._local_models_cache["at"] = 0.0
            cluster_api._local_models_cache["data"] = []
        by_name = {m["name"]: m for m in models}
        self.assertNotIn("kind", by_name["plain"])
        self.assertEqual(by_name["whisper"]["kind"], "speech-to-text")
        self.assertEqual(by_name["whisper"]["engine_models"], {"speech": "/models/whisper"})


if __name__ == "__main__":
    unittest.main()
