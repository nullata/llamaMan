# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The eager-wake check asks the instance's engine what its model needs
(#206, step 5).

A sleeping group member is woken early only if its weights fit the free VRAM.
Before, the check read the model path's size itself, so a model folder (about
4 KB as a directory entry) always fit. Now the engine answers; an engine that
doesn't know wakes it, as an unreadable size did. llama.cpp's own wake tests
(test_gpu_excluded, test_gpu_intel) are unchanged."""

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

from core import monitoring
from core.engines import ENGINES
from core.engines.base import Engine

GIB = 1024 ** 3


class Asked(Engine):
    """Answers what it's told to, and remembers what it was asked."""
    name = "asked"
    label = "Asked"

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def model_memory(self, model_path, config):
        self.calls.append((model_path, config))
        return self.answer


class Folders(Engine):
    """Runs model folders and keeps the default answer."""
    name = "folders"
    label = "Folders"


def _gpu(free_gib, total_gib=16):
    return {"index": 0, "name": "GPU", "memory_total_mb": total_gib * 1024,
            "memory_used_mb": (total_gib - free_gib) * 1024, "memory_free_mb": free_gib * 1024}


class EagerWakeAsksTheEngine(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.folder = os.path.join(self.tmp, "model")
        os.makedirs(self.folder)

    def fits(self, engine, gpus, config=None):
        cfg = dict(config or {}, engine=engine.name)
        inst = {"id": "x", "model_path": self.folder, "config": cfg}
        with patch.dict(ENGINES, {engine.name: engine}), \
             patch("core.gpu.query_gpus", return_value=gpus), \
             patch("core.runtime_settings.gpu_devices", return_value=""):
            return monitoring._eager_wake_fits_vram(inst)

    def test_a_model_that_needs_more_than_is_free_isnt_woken(self):
        self.assertFalse(self.fits(Asked(20 * GIB), [_gpu(free_gib=10)]))

    def test_a_model_that_fits_is_woken(self):
        self.assertTrue(self.fits(Asked(5 * GIB), [_gpu(free_gib=10)]))

    def test_an_engine_that_doesnt_know_wakes_it(self):
        self.assertTrue(self.fits(Asked(None), [_gpu(free_gib=10)]))

    def test_the_engine_is_asked_about_the_instances_model_and_config(self):
        eng = Asked(5 * GIB)
        self.fits(eng, [_gpu(free_gib=10)], config={"ctx_size": 8192})
        self.assertEqual(eng.calls, [(self.folder, {"ctx_size": 8192, "engine": "asked"})])

    def test_a_folder_counts_its_weights_not_its_directory_entry(self):
        with open(os.path.join(self.folder, "model.safetensors"), "wb") as f:
            f.truncate(20 * GIB)
        self.assertFalse(self.fits(Folders(), [_gpu(free_gib=10)]))

    def test_without_gpu_stats_it_wakes_without_asking(self):
        eng = Asked(20 * GIB)
        self.assertTrue(self.fits(eng, []))
        self.assertEqual(eng.calls, [])


if __name__ == "__main__":
    unittest.main()
