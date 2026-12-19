# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""GPUs left out of "GPUs instances may use" (#196).

Instances already got only the chosen GPUs, but nothing showed it: the
dashboard showed an excluded GPU like any other, and the launch form's GPU
layers suggestion and the eager-wake VRAM check counted its VRAM. The GPU
list now flags excluded GPUs, the UI greys them out (with a toggle to hide
them) and leaves them out of its VRAM math, and the eager-wake check counts
only the GPUs the instance's container gets.
"""

import os
import re
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.system_info as system_info
from core import monitoring

MIB = 1024 * 1024


def _gpu(index, free_mb=0, total_mb=16384, name="GPU"):
    return {"index": index, "name": name, "memory_total_mb": total_mb,
            "memory_used_mb": total_mb - free_mb, "memory_free_mb": free_mb}


def _excluded(setting, n=2):
    with patch("core.runtime_settings.gpu_devices", return_value=setting), \
         patch("core.gpu.query_gpus", return_value=[_gpu(i) for i in range(n)]), \
         patch("core.gpu.get_vendor", return_value="vulkan"):
        gpus = system_info.collect_gpu_info()["gpus"]
    return [g["index"] for g in gpus if g.get("excluded")]


class GpuListFlagTests(unittest.TestCase):

    def test_gpus_outside_the_setting_are_flagged(self):
        self.assertEqual(_excluded("0"), [1])
        self.assertEqual(_excluded("1", n=3), [0, 2])

    def test_no_setting_flags_nothing(self):
        for setting in ("", "all", "ALL", "0,1", " 0 , 1 "):
            self.assertEqual(_excluded(setting), [], setting)

    def test_a_choice_that_isnt_gpu_numbers_flags_nothing(self):
        # NVIDIA can take device UUIDs: they don't map to the dashboard's numbers.
        self.assertEqual(_excluded("GPU-1234abcd"), [])
        self.assertEqual(_excluded("0,GPU-1234abcd"), [])

    def test_the_cluster_snapshot_carries_the_flag(self):
        import api.cluster as cluster_api
        with patch("core.runtime_settings.gpu_devices", return_value="0"), \
             patch("core.gpu.query_gpus", return_value=[_gpu(0), _gpu(1)]), \
             patch("core.gpu.get_vendor", return_value="vulkan"):
            snap = cluster_api.build_local_snapshot()
        self.assertEqual([g.get("excluded", False) for g in snap["gpus"]], [False, True])


class EagerWakeVramTests(unittest.TestCase):
    """A sleeping group member is woken early only if it fits the free VRAM
    of the GPUs its container gets."""

    def fits(self, gpus, node_setting="", own=""):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model:
            model.truncate(64 * MIB)
            inst = {"id": "x", "model_path": model.name, "config": {"gpu_devices": own}}
            with patch("core.gpu.query_gpus", return_value=gpus), \
                 patch("core.runtime_settings.gpu_devices", return_value=node_setting):
                return monitoring._eager_wake_fits_vram(inst)

    def test_an_excluded_gpus_free_vram_does_not_count(self):
        full, idle_igpu = _gpu(0, free_mb=0), _gpu(1, free_mb=2048, total_mb=2048)
        self.assertTrue(self.fits([full, idle_igpu]))               # before: all GPUs
        self.assertFalse(self.fits([full, idle_igpu], node_setting="0"))

    def test_the_instances_own_choice_wins(self):
        full, free = _gpu(0, free_mb=0), _gpu(1, free_mb=16384)
        self.assertFalse(self.fits([full, free], node_setting="0"))
        self.assertTrue(self.fits([full, free], node_setting="0", own="1"))

    def test_a_choice_that_isnt_gpu_numbers_counts_every_gpu(self):
        full, free = _gpu(0, free_mb=0), _gpu(1, free_mb=16384)
        self.assertTrue(self.fits([full, free], node_setting="GPU-1234abcd"))


def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


class UiSourceTests(unittest.TestCase):
    """The UI pieces, pinned by source text like the other UI tests."""

    def test_dashboard_greys_out_and_can_hide_excluded_gpus(self):
        js = _read("static", "js", "dashboard.js")
        self.assertIn("g.excluded ? ' is-unused' : ''", js)
        self.assertIn("not used by instances", js)
        self.assertIn("'llamaman-hide-unused-gpus'", js)
        # The toggle only shows when some GPU is excluded.
        self.assertIn("unusedBtn.hidden = !anyUnused;", js)
        html = _read("templates", "index.html")
        self.assertRegex(html, r'id="dash-gpus-unused"[^>]*hidden')

    def test_launch_form_leaves_excluded_gpus_out_of_its_vram_math(self):
        models = _read("static", "js", "models.js")
        self.assertIn("activeGpus = gpus.filter(g => !g.excluded);", models)
        inst = _read("static", "js", "instances.js")
        body = inst[inst.index("function _visibleGpuIndicesForLaunch("):]
        body = body[:body.index("\n}\n")]
        self.assertIn("allGpus.filter(g => !g.excluded)", body)

    def test_gpu_devices_help_says_what_blank_means(self):
        html = _read("templates", "index.html")
        tip = re.search(r'aria-label="GPU Devices help" data-tip="([^"]*)"', html).group(1)
        self.assertIn("GPUs instances may use", tip)
        self.assertNotIn("Blank exposes every GPU", tip)


if __name__ == "__main__":
    unittest.main()
