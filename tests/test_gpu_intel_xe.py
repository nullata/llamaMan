# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""GPU stats for Intel cards on the xe driver (Arc B-series / Battlemage).

xe has none of the sysfs files the AMD path reads (mem_info_vram_*,
gpu_busy_percent), so these cards showed 0% and 0.0 / 0.0 GB. VRAM now comes
from the driver's memory-region query on the render node, and load from the
render GT's idle residency counter. The tests build a fake sysfs tree and fake
the ioctl, so they run without an Intel GPU.
"""

import ctypes
import os
import struct
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.gpu as gpu

GIB = 1024 ** 3
MIB = 1024 ** 2


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class FakeXe:
    """A fake /sys/class/drm + /dev/dri with xe cards, and a fake ioctl that
    answers DRM_XE_DEVICE_QUERY_MEM_REGIONS the way the kernel does."""

    def __init__(self, root):
        self.root = root
        self.drm = os.path.join(root, "sys", "class", "drm")
        self.dev = os.path.join(root, "dev", "dri")
        os.makedirs(self.drm)
        os.makedirs(self.dev)
        self.vram = {}       # render node path -> (total, used)
        self.ioctls = 0

    def add_card(self, n, driver="xe", vram=(16 * GIB, 4 * GIB), render_node=True, pci_id="0xe212"):
        device = os.path.join(self.root, "sys", "devices", f"pci{n}")
        os.makedirs(device)
        _write(os.path.join(device, "vendor"), "0x8086\n")
        _write(os.path.join(device, "device"), pci_id + "\n")
        os.makedirs(os.path.join(self.root, "drivers", driver), exist_ok=True)
        os.symlink(os.path.join(self.root, "drivers", driver), os.path.join(device, "driver"))
        _write(os.path.join(device, "power", "runtime_status"), "active\n")
        _write(os.path.join(device, "hwmon", "hwmon1", "temp2_input"), "54000\n")
        _write(os.path.join(device, "hwmon", "hwmon1", "temp2_label"), "pkg\n")
        render = f"renderD{128 + n}"
        os.makedirs(os.path.join(device, "drm", render))
        if render_node:
            _write(os.path.join(self.dev, render), "")
            self.vram[os.path.join(self.dev, render)] = vram
        for gt, name, idle in ((0, "gt0-rc", 0), (1, "gt1-mc", 0)):
            self.set_idle(device, gt, idle, name)
        os.makedirs(os.path.join(self.drm, f"card{n}"))
        os.symlink(device, os.path.join(self.drm, f"card{n}", "device"))
        return device

    def set_idle(self, device, gt, idle_ms, name=None):
        d = os.path.join(device, "tile0", f"gt{gt}", "gtidle")
        if name:
            _write(os.path.join(d, "name"), name + "\n")
        _write(os.path.join(d, "idle_residency_ms"), f"{idle_ms}\n")

    def suspend(self, device):
        _write(os.path.join(device, "power", "runtime_status"), "suspended\n")

    def _ioctl(self, fd, request, arg, mutate=True):
        assert request == gpu._XE_IOCTL_DEVICE_QUERY
        self.ioctls += 1
        total, used = self.vram[os.readlink(f"/proc/self/fd/{fd}")]
        regions = [(0, 0, 4096, 64 * GIB, 1 * GIB, 0, 0), (1, 1, 65536, total, used, total, used)]
        reply = struct.pack("=II", len(regions), 0) + b"".join(
            gpu._XE_MEM_REGION.pack(*r) for r in regions)
        ext, query, size, data = gpu._XE_DEVICE_QUERY.unpack(arg)
        assert query == gpu._XE_QUERY_MEM_REGIONS
        if size == 0:
            arg[:] = gpu._XE_DEVICE_QUERY.pack(ext, query, len(reply), 0)
        else:
            assert size == len(reply)
            ctypes.memmove(data, reply, size)
        return 0

    def patches(self):
        return (patch.object(gpu, "_DRM_CLASS_DIR", self.drm),
                patch.object(gpu, "_DEV_DRI_DIR", self.dev),
                patch.object(gpu.fcntl, "ioctl", side_effect=self._ioctl))


class IntelXeStatsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fake = FakeXe(self._tmp.name)
        for p in self.fake.patches():
            p.start()
            self.addCleanup(p.stop)
        gpu._xe_idle_samples.clear()
        gpu._xe_last.clear()
        self.addCleanup(self._tmp.cleanup)
        self.clock = [100.0]
        p = patch.object(gpu.time, "monotonic", side_effect=lambda: self.clock[0])
        p.start()
        self.addCleanup(p.stop)

    def test_the_struct_layouts_match_the_kernel_uapi(self):
        # sizeof(struct drm_xe_device_query) == 40, drm_xe_mem_region == 88,
        # and _IOWR('d', 0x40, 40) == 0xC0286440 (checked against xe_drm.h).
        self.assertEqual(gpu._XE_DEVICE_QUERY.size, 40)
        self.assertEqual(gpu._XE_MEM_REGION.size, 88)
        self.assertEqual(gpu._XE_IOCTL_DEVICE_QUERY, (3 << 30) | (40 << 16) | (ord("d") << 8) | 0x40)

    def test_vram_comes_from_the_memory_region_query(self):
        self.fake.add_card(0, vram=(16 * GIB, 4 * GIB))
        [card] = gpu.query_intel_sysfs()
        self.assertEqual(card["memory_total_mb"], 16 * GIB // MIB)
        self.assertEqual(card["memory_used_mb"], 4 * GIB // MIB)
        self.assertEqual(card["memory_free_mb"], 12 * GIB // MIB)
        self.assertEqual(card["temperature_c"], 54)

    def test_each_card_reports_its_own_vram(self):
        self.fake.add_card(0, vram=(16 * GIB, 10 * GIB))
        self.fake.add_card(1, vram=(16 * GIB, 2 * GIB))
        cards = gpu.query_intel_sysfs()
        self.assertEqual([c["memory_used_mb"] for c in cards], [10 * 1024, 2 * 1024])
        self.assertEqual([c["index"] for c in cards], [0, 1])

    def test_load_is_the_render_gt_busy_share_since_the_last_poll(self):
        device = self.fake.add_card(0)
        self.assertEqual(gpu.query_intel_sysfs()[0]["utilization_pct"], 0)  # first sample
        # 10 s later the render GT was idle 2.5 s (75% busy); the media GT,
        # idle throughout, must not drag the figure down.
        self.clock[0] += 10
        self.fake.set_idle(device, 0, 2500)
        self.fake.set_idle(device, 1, 10000)
        self.assertEqual(gpu.query_intel_sysfs()[0]["utilization_pct"], 75)

    def test_back_to_back_polls_reuse_the_last_figure(self):
        device = self.fake.add_card(0)
        gpu.query_intel_sysfs()
        self.clock[0] += 10
        self.fake.set_idle(device, 0, 5000)
        self.assertEqual(gpu.query_intel_sysfs()[0]["utilization_pct"], 50)
        ioctls = self.fake.ioctls
        self.clock[0] += 0.05
        self.assertEqual(gpu.query_intel_sysfs()[0]["utilization_pct"], 50)
        self.assertEqual(self.fake.ioctls, ioctls)

    def test_a_suspended_card_is_not_woken(self):
        device = self.fake.add_card(0, vram=(16 * GIB, 3 * GIB))
        gpu.query_intel_sysfs()
        ioctls = self.fake.ioctls
        self.fake.suspend(device)
        self.clock[0] += 10
        with patch.object(gpu, "_xe_busy_pct") as busy:
            [card] = gpu.query_intel_sysfs()
        busy.assert_not_called()
        self.assertEqual(self.fake.ioctls, ioctls)
        self.assertEqual(card["utilization_pct"], 0)
        self.assertEqual(card["memory_used_mb"], 3 * 1024)  # last known figures

    def test_without_dev_dri_load_still_works_and_vram_stays_unknown(self):
        device = self.fake.add_card(0, render_node=False)
        gpu.query_intel_sysfs()
        self.clock[0] += 4
        self.fake.set_idle(device, 0, 3000)
        [card] = gpu.query_intel_sysfs()
        self.assertEqual(card["utilization_pct"], 25)
        self.assertEqual((card["memory_total_mb"], card["memory_used_mb"]), (0, 0))
        self.assertEqual(self.fake.ioctls, 0)

    def test_vram_use_hidden_by_an_older_kernel_counts_as_unknown(self):
        # Before 6.18, "used" is 0 without CAP_PERFMON. Reporting the total
        # with 0 used would look like an empty card.
        self.fake.add_card(0, vram=(16 * GIB, 0))
        [card] = gpu.query_intel_sysfs()
        self.assertEqual((card["memory_total_mb"], card["memory_used_mb"]), (0, 0))

    def test_a_known_arc_card_is_named(self):
        self.fake.add_card(0, pci_id="0xe212")
        self.fake.add_card(1, driver="i915", pci_id="0x56a6")
        self.assertEqual([c["name"] for c in gpu.query_intel_sysfs()],
                         ["Intel Arc Pro B50", "Intel Arc A310"])

    def test_an_unknown_intel_card_keeps_the_generic_name(self):
        self.fake.add_card(0, pci_id="0xffff")
        self.assertEqual(gpu.query_intel_sysfs()[0]["name"], "Intel GPU")

    def test_an_i915_card_keeps_the_old_path(self):
        self.fake.add_card(0, driver="i915")
        [card] = gpu.query_intel_sysfs()
        self.assertEqual(self.fake.ioctls, 0)
        self.assertEqual(card["memory_total_mb"], 0)


class EagerWakeUnknownVramTests(unittest.TestCase):
    def test_a_gpu_whose_vram_is_unreadable_counts_as_unknown(self):
        # Before: an Intel card listed with 0 MB free made every eager wake
        # "not fit", so on Intel eager wake never fired.
        from core import monitoring
        card = {"index": 0, "name": "Intel GPU", "memory_used_mb": 0,
                "memory_total_mb": 0, "memory_free_mb": 0}
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model:
            model.truncate(64 * MIB)
            inst = {"id": "x", "model_path": model.name, "config": {}}
            with patch("core.gpu.query_gpus", return_value=[card]):
                self.assertTrue(monitoring._eager_wake_fits_vram(inst))
            # A card whose VRAM is known and full still blocks the wake.
            full = dict(card, memory_total_mb=16384, memory_used_mb=16384)
            with patch("core.gpu.query_gpus", return_value=[full]):
                self.assertFalse(monitoring._eager_wake_fits_vram(inst))


if __name__ == "__main__":
    unittest.main()
