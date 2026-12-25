# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Each engine says how much GPU memory a model's weights need (#206, step 5).

llama.cpp and Strata give exactly what the eager-wake check worked out before:
a model file's size, or its share when only some layers go on the GPU. A model
folder counts its weight files: the shards its weight index names, else its
top-level .safetensors, else its other weight files. Before, a folder read as
its directory entry, about 4 KB. A model with no file is unknown (None)."""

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

from api.models import estimate_model_vram
from core.engines import ENGINES
from core.engines.base import Engine

MIB = 1024 * 1024


class Folders(Engine):
    """An engine that runs model folders and keeps the default answer."""
    name = "folders"
    label = "Folders"


def _file(path, size):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


class Case(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def gguf(self, size=64 * MIB):
        path = os.path.join(self.tmp, "m.gguf")
        _file(path, size)
        return path

    def folder(self, files):
        path = os.path.join(self.tmp, "model")
        os.makedirs(path)
        for name, size in files.items():
            _file(os.path.join(path, name), size)
        return path


class ModelFiles(Case):

    def test_a_model_file_on_the_gpu_needs_its_size(self):
        path = self.gguf()
        for name in ("llamacpp", "strata"):
            for cfg in ({}, {"n_gpu_layers": -1}, {"n_gpu_layers": 99}):
                self.assertEqual(ENGINES[name].model_memory(path, cfg), 64 * MIB, (name, cfg))

    def test_some_layers_on_the_gpu_need_their_share(self):
        path = self.gguf()
        meta = {"general.architecture": "llama", "llama.block_count": 32}
        with patch("api.models.get_cached_gguf_metadata", return_value=meta):
            for name in ("llamacpp", "strata"):
                self.assertEqual(ENGINES[name].model_memory(path, {"n_gpu_layers": 8}), 16 * MIB, name)

    def test_cpu_only_needs_nothing(self):
        path = self.gguf()
        for name in ("llamacpp", "strata"):
            self.assertEqual(ENGINES[name].model_memory(path, {"n_gpu_layers": 0}), 0, name)

    def test_the_same_answer_as_before(self):
        # What the eager-wake check worked out itself before this step.
        path = self.gguf(40 * MIB)
        meta = {"general.architecture": "qwen3", "qwen3.block_count": 40}
        with patch("api.models.get_cached_gguf_metadata", return_value=meta):
            for layers in (-1, 0, 10, 40, 41):
                before = estimate_model_vram(os.path.getsize(path), layers, 40)
                self.assertEqual(ENGINES["llamacpp"].model_memory(path, {"n_gpu_layers": layers}),
                                 before, layers)


class ModelFolders(Case):

    def test_a_folder_counts_its_safetensors(self):
        path = self.folder({"config.json": 2048, "tokenizer.json": MIB,
                            "model-00001-of-00002.safetensors": 30 * MIB,
                            "model-00002-of-00002.safetensors": 10 * MIB,
                            "original/consolidated.pth": 40 * MIB})
        self.assertEqual(Folders().model_memory(path, {}), 40 * MIB)

    def test_a_weight_index_names_the_files_that_count(self):
        # Mistral's repos ship the weights twice: consolidated.safetensors and
        # the shards the index names.
        path = self.folder({"consolidated.safetensors": 40 * MIB,
                            "model-00001-of-00002.safetensors": 30 * MIB,
                            "model-00002-of-00002.safetensors": 10 * MIB})
        with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                      "b": "model-00001-of-00002.safetensors",
                                      "c": "model-00002-of-00002.safetensors"}}, f)
        self.assertEqual(Folders().model_memory(path, {}), 40 * MIB)

    def test_with_two_formats_indexed_only_the_safetensors_count(self):
        # Older repos ship both pytorch_model-*.bin and model-*.safetensors,
        # each with its own index.
        path = self.folder({"pytorch_model-00001-of-00001.bin": 40 * MIB,
                            "model-00001-of-00001.safetensors": 30 * MIB})
        for index, shard in (("pytorch_model.bin.index.json", "pytorch_model-00001-of-00001.bin"),
                             ("model.safetensors.index.json", "model-00001-of-00001.safetensors")):
            with open(os.path.join(path, index), "w") as f:
                json.dump({"weight_map": {"a": shard}}, f)
        self.assertEqual(Folders().model_memory(path, {}), 30 * MIB)

    def test_without_safetensors_its_other_weight_files_count(self):
        path = self.folder({"config.json": 2048, "pytorch_model.bin": 25 * MIB})
        self.assertEqual(Folders().model_memory(path, {}), 25 * MIB)

    def test_a_folder_with_no_weights_is_unknown(self):
        path = self.folder({"config.json": 2048, "README.md": 100})
        self.assertIsNone(Folders().model_memory(path, {}))


class NoFile(Case):

    def test_a_model_with_no_file_is_unknown(self):
        for path in ("", os.path.join(self.tmp, "gone.gguf"), "strata:some-model"):
            for name in ("llamacpp", "strata"):
                self.assertIsNone(ENGINES[name].model_memory(path, {}), (name, path))


if __name__ == "__main__":
    unittest.main()
