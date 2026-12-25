# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Only a model's own folder is a folder model (#206, step 3).

A config.json in a subfolder of a model (text_encoder/, onnx/, tokenizer/)
is part of that model, not one of its own. A config.json beside GGUF files is
the GGUF repo's, and nothing runs that folder unless an engine claims it. A
config.json in the models folder itself makes no model. Engines can keep
their own folders out: Strata's, under MODELS_DIR/strata/, hold what its
setup writes, never a model folder."""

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
from core.engines import ENGINES
from core.engines.base import Engine
from test_ple_pairing import write_gguf


def _write(path, data=b"{}"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


class ClaimsAll(Engine):
    name = "claimsall"
    label = "ClaimsAll"

    def folder_kind(self, path):
        return "text"


class KeepsItsOwn(Engine):
    name = "keeper"
    label = "Keeper"

    def is_companion_folder(self, path):
        return os.path.basename(path) == "keeper-work"


class _Base(unittest.TestCase):

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)

    def j(self, *parts):
        return os.path.join(self.base, *parts)

    def listed(self, engines=None):
        with patch.dict(ENGINES, engines or {}), patch.dict("core.state.downloads", {}, clear=True):
            return [m["path"] for m in discover_models(self.base)]


class Nesting(_Base):

    def test_a_config_json_in_a_subfolder_is_part_of_the_model(self):
        _write(self.j("org--diffusion", "config.json"))
        _write(self.j("org--diffusion", "text_encoder", "config.json"))
        _write(self.j("org--diffusion", "text_encoder", "onnx", "config.json"))
        self.assertEqual(self.listed(), [self.j("org--diffusion")])

    def test_folders_side_by_side_are_each_listed(self):
        _write(self.j("org", "model-a", "config.json"))
        _write(self.j("org", "model-b", "config.json"))
        self.assertEqual(sorted(self.listed()), [self.j("org", "model-a"), self.j("org", "model-b")])

    def test_a_config_json_in_the_models_folder_itself_makes_no_model(self):
        _write(self.j("config.json"))
        _write(self.j("Qwen--Qwen3-8B", "config.json"))
        self.assertEqual(self.listed(), [self.j("Qwen--Qwen3-8B")])


class BesideGguf(_Base):

    def setUp(self):
        super().setUp()
        self.repo = self.j("Qwen3-8B-GGUF--Qwen--Qwen3-8B-GGUF")
        _write(os.path.join(self.repo, "config.json"))
        self.gguf = os.path.join(self.repo, "Qwen3-8B-Q4_K_M.gguf")
        write_gguf(self.gguf, tensors=("token_embd.weight",))

    def test_a_config_json_beside_gguf_files_is_no_folder_model(self):
        self.assertEqual(self.listed(), [self.gguf])

    def test_its_subfolders_arent_models_either(self):
        _write(os.path.join(self.repo, "tokenizer", "config.json"))
        self.assertEqual(self.listed(), [self.gguf])

    def test_a_folder_an_engine_claims_is_listed_even_beside_gguf_files(self):
        self.assertEqual(sorted(self.listed({"claimsall": ClaimsAll()})), sorted([self.repo, self.gguf]))


class EnginesOwnFolders(_Base):

    def test_the_base_engine_keeps_no_folders(self):
        self.assertFalse(Engine().is_companion_folder(self.j("anything")))

    def test_an_engine_keeps_its_own_folder_out(self):
        _write(self.j("keeper-work", "config.json"))
        _write(self.j("Qwen--Qwen3-8B", "config.json"))
        self.assertEqual(self.listed({"keeper": KeepsItsOwn()}), [self.j("Qwen--Qwen3-8B")])

    def test_stratas_folders_hold_no_folder_models(self):
        work = self.j("strata", "qwen4-35b-a3b-ud-q4_k_xl")
        _write(os.path.join(work, "trunk", "config.json"))
        shard = os.path.join(work, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
        write_gguf(shard, tensors=("token_embd.weight",))
        _write(self.j("Qwen--Qwen3-8B", "config.json"))
        with patch("config.MODELS_DIR", self.base):
            listed = self.listed()
        self.assertNotIn(os.path.join(work, "trunk"), listed)
        self.assertIn(shard, listed, "the shards stay listed")
        self.assertIn(self.j("Qwen--Qwen3-8B"), listed)


if __name__ == "__main__":
    unittest.main()
