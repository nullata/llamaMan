# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""GPU stats for Intel cards: the xe driver (Arc B-series / Battlemage) and
i915 (Arc A-series / Alchemist).

Intel's drivers have none of the sysfs files the AMD path reads
(mem_info_vram_*, gpu_busy_percent), so these cards showed 0% and
0.0 / 0.0 GB under the name "Intel GPU". VRAM now comes from the driver's
memory-region query on the render node, load from the render GT's idle
residency counter, and the name from the PCI device ID. The tests build a
fake sysfs tree and fake the ioctls, so they run without an Intel GPU.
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


class FakeIntel:
    """A fake /sys/class/drm + /dev/dri with Intel cards, and a fake ioctl that
    answers the xe and i915 memory-region queries the way the kernel does."""

    def __init__(self, root):
        self.root = root
        self.drm = os.path.join(root, "sys", "class", "drm")
        self.dev = os.path.join(root, "dev", "dri")
        os.makedirs(self.drm)
        os.makedirs(self.dev)
        self.vram = {}        # render node path -> (total, used)
        self.ioctls = 0
        self.fail = False     # make every ioctl fail, as a hung card would

    def add_card(self, n, driver="xe", vram=(16 * GIB, 4 * GIB), render_node=True, pci_id=None):
        device = os.path.join(self.root, "sys", "devices", f"pci{n}")
        os.makedirs(device)
        _write(os.path.join(device, "vendor"), "0x8086\n")
        _write(os.path.join(device, "device"), (pci_id or ("0xe212" if driver == "xe" else "0x56a6")) + "\n")
        os.makedirs(os.path.join(self.root, "drivers", driver), exist_ok=True)
        os.symlink(os.path.join(self.root, "drivers", driver), os.path.join(device, "driver"))
        _write(os.path.join(device, "power", "runtime_status"), "active\n")
        _write(os.path.join(device, "hwmon", "hwmon1", "temp2_input"), "54000\n")
        _write(os.path.join(device, "hwmon", "hwmon1", "temp2_label"), "pkg\n")
        render = f"renderD{128 + n}"
        os.makedirs(os.path.join(device, "drm", render))
        os.makedirs(os.path.join(device, "drm", f"card{n}"))
        if render_node:
            _write(os.path.join(self.dev, render), "")
            self.vram[os.path.join(self.dev, render)] = (driver, vram)
        if driver == "xe":
            _write(os.path.join(device, "tile0", "gt0", "gtidle", "name"), "gt0-rc\n")
            _write(os.path.join(device, "tile0", "gt1", "gtidle", "name"), "gt1-mc\n")
            self.set_idle(device, 0, gt=1)
        self.set_idle(device, 0)
        os.makedirs(os.path.join(self.drm, f"card{n}"))
        os.symlink(device, os.path.join(self.drm, f"card{n}", "device"))
        return device

    def set_idle(self, device, idle_ms, gt=0):
        if os.path.basename(os.readlink(os.path.join(device, "driver"))) == "xe":
            path = os.path.join(device, "tile0", f"gt{gt}", "gtidle", "idle_residency_ms")
        else:
            card = [n for n in os.listdir(os.path.join(device, "drm")) if n.startswith("card")][0]
            path = os.path.join(device, "drm", card, "gt", f"gt{gt}", "rc6_residency_ms")
        _write(path, f"{idle_ms}\n")

    def suspend(self, device):
        _write(os.path.join(device, "power", "runtime_status"), "suspended\n")

    def resume(self, device):
        _write(os.path.join(device, "power", "runtime_status"), "active\n")

    def runtime_pm(self, device, control="auto", delay_ms=10000):
        """The card's runtime-PM settings; i915 sets a 10 s delay, xe 1 s."""
        _write(os.path.join(device, "power", "control"), control + "\n")
        _write(os.path.join(device, "power", "autosuspend_delay_ms"), f"{delay_ms}\n")

    def _ioctl(self, fd, request, arg):
        self.ioctls += 1
        if self.fail:
            raise OSError(5, "Input/output error")
        driver, (total, used) = self.vram[os.readlink(f"/proc/self/fd/{fd}")]
        if driver == "xe":
            assert request == gpu._XE_IOCTL_DEVICE_QUERY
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
            return
        assert request == gpu._I915_IOCTL_QUERY
        # class 0 = system memory, class 1 = the card's own memory
        regions = [(0, 0, 0, 64 * GIB, 64 * GIB), (1, 0, 0, total, total - used)]
        reply = struct.pack("=I12x", len(regions)) + b"".join(
            gpu._I915_MEM_REGION.pack(*r) for r in regions)
        num_items, _, items_ptr = gpu._I915_QUERY.unpack(arg)
        assert num_items == 1
        item = ctypes.string_at(items_ptr, gpu._I915_QUERY_ITEM.size)
        query_id, length, flags, data = gpu._I915_QUERY_ITEM.unpack(item)
        assert query_id == gpu._I915_QUERY_MEMORY_REGIONS
        if length:
            assert length == len(reply)
            ctypes.memmove(data, reply, length)
        ctypes.memmove(items_ptr, gpu._I915_QUERY_ITEM.pack(query_id, len(reply), flags, data),
                       gpu._I915_QUERY_ITEM.size)

    def patches(self):
        return (patch.object(gpu, "_DRM_CLASS_DIR", self.drm),
                patch.object(gpu, "_DEV_DRI_DIR", self.dev),
                patch.object(gpu, "_PCI_IDS_PATHS", (os.path.join(self.root, "pci.ids"),)),
                patch.object(gpu, "_ioctl", side_effect=self._ioctl))


class IntelTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.fake = FakeIntel(self._tmp.name)
        self.clock = [100.0]
        for p in self.fake.patches() + (
                patch.object(gpu.time, "monotonic", side_effect=lambda: self.clock[0]),):
            p.start()
            self.addCleanup(p.stop)
        gpu._intel_idle_samples.clear()
        gpu._intel_last.clear()
        gpu._intel_hinted.clear()
        gpu._pci_ids_name.cache_clear()
        self.addCleanup(gpu._pci_ids_name.cache_clear)

    def poll(self, after_s=0):
        self.clock[0] += after_s
        return gpu.query_intel_sysfs()


class KernelAbiTests(unittest.TestCase):
    def test_the_xe_layouts_match_the_kernel_uapi(self):
        # sizeof(struct drm_xe_device_query) == 40, drm_xe_mem_region == 88,
        # and _IOWR('d', 0x40, 40) == 0xC0286440 (checked against xe_drm.h).
        self.assertEqual(gpu._XE_DEVICE_QUERY.size, 40)
        self.assertEqual(gpu._XE_MEM_REGION.size, 88)
        self.assertEqual(gpu._XE_IOCTL_DEVICE_QUERY, (3 << 30) | (40 << 16) | (ord("d") << 8) | 0x40)

    def test_the_i915_layouts_match_the_kernel_uapi(self):
        # sizeof(struct drm_i915_query) == 16, drm_i915_query_item == 24,
        # drm_i915_memory_region_info == 88, and _IOWR('d', 0x79, 16) ==
        # 0xC0106479 (checked against i915_drm.h).
        self.assertEqual(gpu._I915_QUERY.size, 16)
        self.assertEqual(gpu._I915_QUERY_ITEM.size, 24)
        self.assertEqual(gpu._I915_MEM_REGION.size, 88)
        self.assertEqual(gpu._I915_IOCTL_QUERY, (3 << 30) | (16 << 16) | (ord("d") << 8) | 0x79)

    def test_the_module_does_not_need_fcntl_to_load(self):
        # fcntl is POSIX only; importing it at module level would break
        # core.gpu (NVIDIA and AMD included) where it doesn't exist.
        self.assertFalse(hasattr(gpu, "fcntl"))


class XeTests(IntelTestCase):
    def test_vram_comes_from_the_memory_region_query(self):
        self.fake.add_card(0, vram=(16 * GIB, 4 * GIB))
        [card] = self.poll()
        self.assertEqual(card["memory_total_mb"], 16 * GIB // MIB)
        self.assertEqual(card["memory_used_mb"], 4 * GIB // MIB)
        self.assertEqual(card["memory_free_mb"], 12 * GIB // MIB)
        self.assertEqual(card["temperature_c"], 54)

    def test_each_card_reports_its_own_vram(self):
        self.fake.add_card(0, vram=(16 * GIB, 10 * GIB))
        self.fake.add_card(1, vram=(16 * GIB, 2 * GIB))
        cards = self.poll()
        self.assertEqual([c["memory_used_mb"] for c in cards], [10 * 1024, 2 * 1024])
        self.assertEqual([c["index"] for c in cards], [0, 1])

    def test_load_is_the_render_gt_awake_share_since_the_last_poll(self):
        device = self.fake.add_card(0)
        self.assertEqual(self.poll()[0]["utilization_pct"], 0)  # first sample
        # 10 s later the render GT was idle 2.5 s (75% awake); the media GT,
        # idle throughout, must not drag the figure down.
        self.fake.set_idle(device, 2500)
        self.fake.set_idle(device, 10000, gt=1)
        self.assertEqual(self.poll(10)[0]["utilization_pct"], 75)

    def test_back_to_back_polls_reuse_the_last_figure(self):
        device = self.fake.add_card(0)
        self.poll()
        self.fake.set_idle(device, 5000)
        self.assertEqual(self.poll(10)[0]["utilization_pct"], 50)
        ioctls = self.fake.ioctls
        self.assertEqual(self.poll(0.05)[0]["utilization_pct"], 50)
        self.assertEqual(self.fake.ioctls, ioctls)

    def test_a_suspended_card_is_not_woken(self):
        device = self.fake.add_card(0, vram=(16 * GIB, 3 * GIB))
        self.poll()
        ioctls = self.fake.ioctls
        self.fake.suspend(device)
        with patch.object(gpu, "_intel_busy_pct") as busy:
            [card] = self.poll(10)
        busy.assert_not_called()
        self.assertEqual(self.fake.ioctls, ioctls)
        self.assertEqual(card["utilization_pct"], 0)
        self.assertEqual(card["memory_used_mb"], 3 * 1024)  # last known figures

    def test_without_dev_dri_load_still_works_and_vram_stays_unknown(self):
        device = self.fake.add_card(0, render_node=False)
        self.poll()
        self.fake.set_idle(device, 3000)
        [card] = self.poll(4)
        self.assertEqual(card["utilization_pct"], 25)
        self.assertEqual((card["memory_total_mb"], card["memory_used_mb"]), (0, 0))
        self.assertEqual(self.fake.ioctls, 0)

    def test_vram_use_hidden_by_an_older_kernel_counts_as_unknown(self):
        # Before 6.18, "used" is 0 without CAP_PERFMON. Reporting the total
        # with 0 used would look like an empty card.
        self.fake.add_card(0, vram=(16 * GIB, 0))
        [card] = self.poll()
        self.assertEqual((card["memory_total_mb"], card["memory_used_mb"]), (0, 0))

    def test_a_query_that_starts_failing_clears_the_figures(self):
        # Showing the last good numbers forever would be worse than unknown.
        self.fake.add_card(0, vram=(16 * GIB, 4 * GIB))
        self.assertEqual(self.poll()[0]["memory_total_mb"], 16 * 1024)
        self.fake.fail = True
        [card] = self.poll(10)
        self.assertEqual((card["memory_total_mb"], card["memory_used_mb"]), (0, 0))

    def test_no_fcntl_means_no_vram_but_load_still_works(self):
        device = self.fake.add_card(0)
        with patch.object(gpu, "_ioctl", side_effect=ImportError("No module named 'fcntl'")):
            self.poll()
            self.fake.set_idle(device, 1000)
            [card] = self.poll(2)
        self.assertEqual(card["utilization_pct"], 50)
        self.assertEqual(card["memory_total_mb"], 0)


class I915Tests(IntelTestCase):
    def test_vram_comes_from_the_memory_region_query(self):
        # With CAP_PERFMON the driver reports what is unallocated.
        self.fake.add_card(0, driver="i915", vram=(4 * GIB, 1 * GIB))
        [card] = self.poll()
        self.assertEqual((card["memory_total_mb"], card["memory_used_mb"], card["memory_free_mb"]),
                         (4096, 1024, 3072))

    def test_vram_use_hidden_without_perfmon_counts_as_unknown(self):
        # Without CAP_PERFMON i915 reports everything as unallocated.
        self.fake.add_card(0, driver="i915", vram=(4 * GIB, 0))
        [card] = self.poll()
        self.assertEqual((card["memory_total_mb"], card["memory_used_mb"]), (0, 0))

    def test_load_comes_from_rc6_residency(self):
        device = self.fake.add_card(0, driver="i915")
        self.assertEqual(self.poll()[0]["utilization_pct"], 0)
        self.fake.set_idle(device, 1000)
        self.assertEqual(self.poll(5)[0]["utilization_pct"], 80)

    def test_the_32_bit_rc6_counter_wrapping_is_not_a_spike(self):
        device = self.fake.add_card(0, driver="i915")
        self.fake.set_idle(device, (1 << 32) - 3000)
        self.poll()
        self.fake.set_idle(device, 5000)  # wrapped: 8 s idle in 10 s
        self.assertEqual(self.poll(10)[0]["utilization_pct"], 20)

    def test_an_older_kernel_without_gt_sysfs_uses_the_card_counter(self):
        device = self.fake.add_card(0, driver="i915")
        card_dir = os.path.join(device, "drm", "card0")
        os.remove(os.path.join(card_dir, "gt", "gt0", "rc6_residency_ms"))
        _write(os.path.join(card_dir, "power", "rc6_residency_ms"), "0\n")
        self.poll()
        _write(os.path.join(card_dir, "power", "rc6_residency_ms"), "6000\n")
        self.assertEqual(self.poll(10)[0]["utilization_pct"], 40)


class I915SuspendTests(IntelTestCase):
    """Reading i915's load counter restarts the card's 10 s autosuspend countdown,
    and llamaMan polls every 5 s. Read it on every poll and an idle card never
    suspends, so after an idle reading the read waits for the countdown to end."""

    def setUp(self):
        super().setUp()
        reads = patch.object(gpu, "_intel_busy_pct", wraps=gpu._intel_busy_pct)
        self.reads = reads.start()
        self.addCleanup(reads.stop)
        self.idle_ms = 0

    def step(self, *devices, after_s=5, busy_s=0):
        """Poll after_s later, the render GT having been busy for busy_s of it."""
        self.idle_ms += round((after_s - busy_s) * 1000)
        for device in devices:
            self.fake.set_idle(device, self.idle_ms)
        return self.poll(after_s)

    def i915(self, n=0, **runtime_pm):
        device = self.fake.add_card(n, driver="i915")
        self.fake.runtime_pm(device, **runtime_pm)
        return device

    def test_an_idle_card_is_left_to_suspend(self):
        device = self.i915()
        self.poll()
        self.assertEqual(self.step(device)[0]["utilization_pct"], 0)  # read at 105 s
        self.step(device)
        self.step(device)  # 10 s after the read: the countdown is just running out
        self.assertEqual(self.reads.call_count, 2)
        self.fake.suspend(device)
        self.step(device)
        self.assertEqual(self.reads.call_count, 2)

    def test_vram_is_still_read_while_load_waits(self):
        # i915's VRAM query doesn't wake the card, so its figure stays fresh.
        device = self.i915()
        self.poll()
        self.step(device)
        self.fake.vram[os.path.join(self.fake.dev, "renderD128")] = ("i915", (4 * GIB, 3 * GIB))
        self.assertEqual(self.step(device)[0]["memory_used_mb"], 3 * 1024)
        self.assertEqual(self.reads.call_count, 2)

    def test_load_is_read_on_the_first_poll_after_work_wakes_the_card(self):
        device = self.i915()
        self.poll()
        self.step(device)
        self.fake.suspend(device)
        self.step(device)
        self.step(device)
        self.fake.resume(device)
        self.assertEqual(self.step(device, busy_s=3)[0]["utilization_pct"], 20)  # 3 s of 15
        self.assertEqual(self.reads.call_count, 3)

    def test_a_card_that_stays_awake_is_read_again_after_the_delay(self):
        # Something else keeps it awake (a display, another process).
        device = self.i915()
        self.poll()
        self.step(device)
        self.step(device)
        self.step(device)
        self.assertEqual(self.step(device, busy_s=3)[0]["utilization_pct"], 20)
        self.assertEqual(self.reads.call_count, 3)

    def test_a_busy_card_is_read_every_poll(self):
        device = self.i915()
        self.poll()
        for _ in range(3):
            self.assertEqual(self.step(device, busy_s=4)[0]["utilization_pct"], 80)
        self.assertEqual(self.reads.call_count, 4)

    def test_a_card_that_never_runtime_suspends_is_read_every_poll(self):
        devices = (self.i915(0, control="on"), self.i915(1, delay_ms=-1))
        self.poll()
        self.step(*devices)
        self.step(*devices)
        self.assertEqual(self.reads.call_count, 6)

    def test_xe_is_read_every_poll(self):
        # xe suspends 1 s after the read, well before the next poll.
        device = self.fake.add_card(0)
        self.fake.runtime_pm(device, delay_ms=1000)
        self.poll()
        self.step(device)
        self.step(device)
        self.assertEqual(self.reads.call_count, 3)


class VramHintTests(IntelTestCase):
    """VRAM needs setup the user has to do by hand, so the log says what."""

    def hints(self, polls=3):
        with self.assertLogs("llamaman", level="INFO") as logs:
            gpu.logger.info("marker")  # assertLogs needs at least one record
            for _ in range(polls):
                self.poll(5)
        return [m for m in logs.output if "VRAM isn't shown" in m]

    def test_hidden_vram_use_names_the_capability_once(self):
        self.fake.add_card(0, driver="i915", vram=(4 * GIB, 0))
        [hint] = self.hints()
        self.assertIn("Intel Arc A310", hint)
        self.assertIn("--cap-add=PERFMON", hint)

    def test_the_card_carries_the_note_for_the_dashboard(self):
        self.fake.add_card(0, driver="i915", vram=(4 * GIB, 0))
        self.fake.add_card(1, render_node=False)
        perfmon, no_device = self.poll()
        self.assertIn("--cap-add=PERFMON", perfmon["memory_note"])
        self.assertIn("Pass /dev/dri", no_device["memory_note"])
        self.assertEqual(self.poll(0.05)[0]["memory_note"], perfmon["memory_note"])  # cached polls too

    def test_the_note_goes_away_once_vram_reads(self):
        self.fake.add_card(0, driver="i915", vram=(4 * GIB, 0))
        self.assertIn("memory_note", self.poll()[0])
        self.fake.vram[os.path.join(self.fake.dev, "renderD128")] = ("i915", (4 * GIB, 1 * GIB))
        self.assertNotIn("memory_note", self.poll(5)[0])

    def test_no_dev_dri_says_to_pass_it_once(self):
        self.fake.add_card(0, render_node=False)
        [hint] = self.hints()
        self.assertIn("Pass /dev/dri", hint)

    def test_a_card_that_reports_vram_logs_nothing(self):
        self.fake.add_card(0)
        self.assertEqual(self.hints(), [])
        self.assertNotIn("memory_note", self.poll(5)[0])

    def test_an_integrated_gpu_without_vram_logs_nothing(self):
        self.fake.add_card(0, vram=(0, 0))
        self.assertEqual(self.hints(), [])

    def open_fails(self, error):
        """os.open fails with `error` on the render nodes, as the device cgroup
        makes it when /dev/dri is mounted as a volume instead of a device."""
        real_open = os.open

        def fake_open(path, *args, **kwargs):
            if str(path).startswith(self.fake.dev):
                raise error
            return real_open(path, *args, **kwargs)
        return patch.object(gpu.os, "open", side_effect=fake_open)

    def test_dev_dri_that_cant_be_opened_says_to_pass_it_as_a_device(self):
        self.fake.add_card(0)
        with self.open_fails(PermissionError(1, "Operation not permitted")):
            [hint] = self.hints()
            [card] = self.poll(5)
        self.assertIn("as a device, not a volume", hint)
        self.assertIn("--device /dev/dri", card["memory_note"])
        self.assertEqual(self.fake.ioctls, 0)

    def test_other_errors_opening_dev_dri_have_no_note(self):
        # Nothing the user can change in the container would help.
        self.fake.add_card(0)
        with self.open_fails(OSError(19, "No such device")):
            self.assertEqual(self.hints(), [])
            self.assertNotIn("memory_note", self.poll(5)[0])


class UnknownVramTests(IntelTestCase):
    """A card whose VRAM can't be read reports 0 MB like a card with no VRAM of
    its own (an integrated GPU). memory_unknown tells them apart."""

    def test_cards_whose_vram_cant_be_read_are_marked(self):
        self.fake.add_card(0, render_node=False)                 # no /dev/dri
        self.fake.add_card(1, driver="i915", vram=(4 * GIB, 0))  # no PERFMON
        self.fake.add_card(2, vram=(16 * GIB, 4 * GIB))          # readable
        self.fake.add_card(3, vram=(0, 0))                       # integrated
        self.assertEqual([c.get("memory_unknown", False) for c in self.poll()],
                         [True, True, False, False])

    def test_a_query_that_starts_failing_marks_the_card(self):
        self.fake.add_card(0)
        self.assertNotIn("memory_unknown", self.poll()[0])
        self.fake.fail = True
        self.assertTrue(self.poll(5)[0]["memory_unknown"])

    def test_a_card_asleep_since_startup_is_unknown_until_read(self):
        device = self.fake.add_card(0)
        self.fake.suspend(device)
        self.assertTrue(self.poll()[0]["memory_unknown"])
        self.fake.resume(device)
        self.assertNotIn("memory_unknown", self.poll(5)[0])

    def test_a_card_that_sleeps_after_a_read_keeps_its_figures(self):
        device = self.fake.add_card(0)
        self.poll()
        self.fake.suspend(device)
        self.assertNotIn("memory_unknown", self.poll(5)[0])


class NameTests(IntelTestCase):
    def test_arc_cards_are_named(self):
        self.fake.add_card(0, pci_id="0xe212")
        self.fake.add_card(1, driver="i915", pci_id="0x56a6")
        self.assertEqual([c["name"] for c in self.poll()],
                         ["Intel Arc Pro B50", "Intel Arc A310"])

    def test_a_card_missing_from_the_table_is_looked_up_in_pci_ids(self):
        _write(gpu._PCI_IDS_PATHS[0],
               "# comment\n"
               "1002  Advanced Micro Devices, Inc. [AMD/ATI]\n"
               "\tf00d  Not This One [Radeon]\n"
               "8086  Intel Corporation\n"
               "\tf00d  Celestial G41 [Arc C770]\n"
               "\t\t8086 1114  A subsystem line\n"
               "\tf00e  Some Bridge\n"
               "\tf00f  Lake Something [Intel Graphics]\n"
               "8087  Intel Corporation\n"
               "\tf010  Wrong Vendor\n")
        for n, pci_id in enumerate(("0xf00d", "0xf00e", "0xf00f", "0xf010")):
            self.fake.add_card(n, pci_id=pci_id)
        self.assertEqual([c["name"] for c in self.poll()],
                         ["Intel Arc C770", "Intel Some Bridge", "Intel Graphics", "Intel GPU"])

    def test_an_unknown_card_without_pci_ids_keeps_the_generic_name(self):
        self.fake.add_card(0, pci_id="0xffff")
        self.assertEqual(self.poll()[0]["name"], "Intel GPU")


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

    def fits(self, gpus):
        from core import monitoring
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model:
            model.truncate(64 * MIB)
            inst = {"id": "x", "model_path": model.name, "config": {}}
            with patch("core.gpu.query_gpus", return_value=gpus):
                return monitoring._eager_wake_fits_vram(inst)

    def test_one_unreadable_card_makes_the_free_vram_unknown(self):
        # Counting it as 0 MB free would block a wake that may well fit.
        full = {"index": 0, "name": "Intel Arc Pro B50", "memory_used_mb": 16384,
                "memory_total_mb": 16384, "memory_free_mb": 0}
        unreadable = {"index": 1, "name": "Intel Arc Pro B50", "memory_used_mb": 0,
                      "memory_total_mb": 0, "memory_free_mb": 0, "memory_unknown": True}
        self.assertTrue(self.fits([full, unreadable]))

    def test_an_integrated_gpu_next_to_a_full_card_still_blocks_the_wake(self):
        # No VRAM of its own isn't unknown VRAM: the full card decides.
        full = {"index": 0, "name": "Intel Arc A310", "memory_used_mb": 4096,
                "memory_total_mb": 4096, "memory_free_mb": 0}
        integrated = {"index": 1, "name": "Intel Graphics", "memory_used_mb": 0,
                      "memory_total_mb": 0, "memory_free_mb": 0}
        self.assertFalse(self.fits([full, integrated]))
        self.assertTrue(self.fits([dict(full, memory_used_mb=0, memory_free_mb=4096), integrated]))


if __name__ == "__main__":
    unittest.main()
