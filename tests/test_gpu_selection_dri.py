# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""GPU selection on Intel and Vulkan (#171).

NVIDIA picks GPUs with device_requests and ROCm with ROCR_VISIBLE_DEVICES.
Intel (SYCL) and Vulkan got all of /dev/dri, so "GPUs instances may use" and
an instance's GPU Devices did nothing there: a Vulkan node with an RX 9070 XT
and the CPU's iGPU always gave instances both. With GPUs chosen, the container
now gets only their /dev/dri card and render nodes, numbered like the GPU
tiles on the dashboard.
"""

import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.instances as instances_api
import core.gpu as gpu
from core.state import instances, instances_lock

AMD, INTEL = "0x1002", "0x8086"


class FakeDrm:
    """A fake /sys/class/drm: card<n> -> a PCI device dir holding vendor,
    product_name and drm/card<n> + drm/renderD<128+n>."""

    def __init__(self, root):
        self.root = root
        self.drm = os.path.join(root, "class", "drm")
        os.makedirs(self.drm)

    def add(self, n, vendor, name, vram=("1024", "8192")):
        device = os.path.join(self.root, "devices", f"pci{n}")
        os.makedirs(os.path.join(device, "drm", f"card{n}"))
        os.makedirs(os.path.join(device, "drm", f"renderD{128 + n}"))
        for fname, text in (("vendor", vendor), ("product_name", name),
                            ("mem_info_vram_used", vram[0]), ("mem_info_vram_total", vram[1])):
            with open(os.path.join(device, fname), "w") as f:
                f.write(text + "\n")
        os.makedirs(os.path.join(self.drm, f"card{n}"))
        os.symlink(device, os.path.join(self.drm, f"card{n}", "device"))
        return device


class DrmTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fake = FakeDrm(tmp.name)
        p = patch.object(gpu, "_DRM_CLASS_DIR", self.fake.drm)
        p.start()
        self.addCleanup(p.stop)

    def the_reported_desktop(self):
        """#171: an RX 9070 XT and the Ryzen's iGPU, in Vulkan mode."""
        self.fake.add(0, AMD, "RX 9070 XT")
        self.fake.add(1, AMD, "iGPU", vram=("100", "2048"))


class DriNodesTests(DrmTestCase):
    def test_a_chosen_gpu_gives_its_card_and_render_node(self):
        self.the_reported_desktop()
        self.assertEqual(gpu.dri_nodes("vulkan", [0]), ["/dev/dri/card0", "/dev/dri/renderD128"])
        self.assertEqual(gpu.dri_nodes("vulkan", [1]), ["/dev/dri/card1", "/dev/dri/renderD129"])

    def test_the_numbers_are_the_ones_on_the_gpu_tiles(self):
        # Sorted by name, card10 comes before card2: whatever the order, GPU
        # stats and selection must count the same way.
        for n, name in ((2, "second"), (10, "tenth"), (3, "third")):
            self.fake.add(n, AMD, name)
        for tile in gpu.query_amd_sysfs():
            card = {"second": 2, "tenth": 10, "third": 3}[tile["name"]]
            self.assertIn(f"/dev/dri/card{card}", gpu.dri_nodes("vulkan", [tile["index"]]))

    def test_vulkan_numbers_amd_cards_and_skips_intel_ones(self):
        # As query_gpus does in Vulkan mode: AMD first, Intel only without AMD.
        self.fake.add(0, INTEL, "Intel iGPU")
        self.fake.add(1, AMD, "RX 9070 XT")
        self.assertEqual(gpu.dri_nodes("vulkan", [0]), ["/dev/dri/card1", "/dev/dri/renderD129"])

    def test_vulkan_on_an_intel_only_host_numbers_intel_cards(self):
        self.fake.add(0, INTEL, "Arc Pro B50")
        self.fake.add(1, INTEL, "Arc Pro B50")
        self.assertEqual(gpu.dri_nodes("vulkan", [1]), ["/dev/dri/card1", "/dev/dri/renderD129"])

    def test_intel_numbers_intel_cards(self):
        self.fake.add(0, AMD, "Radeon")
        self.fake.add(1, INTEL, "Arc A310")
        self.assertEqual(gpu.dri_nodes("intel", [0]), ["/dev/dri/card1", "/dev/dri/renderD129"])

    def test_several_gpus_in_the_order_given_without_repeats(self):
        self.the_reported_desktop()
        self.assertEqual(gpu.dri_nodes("vulkan", [1, 0, 1]),
                         ["/dev/dri/card1", "/dev/dri/renderD129",
                          "/dev/dri/card0", "/dev/dri/renderD128"])

    def test_a_number_that_isnt_a_gpu_is_refused(self):
        self.the_reported_desktop()
        with self.assertRaisesRegex(ValueError, r"GPU 2 isn't on this node \(it has GPUs 0-1\)"):
            gpu.dri_nodes("vulkan", [0, 2])

    def test_no_cards_to_list_is_none(self):
        # No /sys/class/drm mount: the caller falls back to all of /dev/dri.
        self.assertIsNone(gpu.dri_nodes("vulkan", [0]))

    def test_other_vendors_are_none(self):
        self.the_reported_desktop()
        for vendor in ("cuda", "rocm", None):
            self.assertIsNone(gpu.dri_nodes(vendor, [0]))

    def test_an_amd_card_with_unreadable_vram_keeps_its_number(self):
        # Skipping it would shift every card after it, so the tiles and the
        # selection would no longer agree.
        self.fake.add(0, AMD, "broken", vram=("garbage", "garbage"))
        self.fake.add(1, AMD, "RX 9070 XT")
        tiles = gpu.query_amd_sysfs()
        self.assertEqual([(t["index"], t["name"]) for t in tiles], [(0, "broken"), (1, "RX 9070 XT")])
        self.assertEqual(tiles[0]["memory_total_mb"], 0)


class RunContainerSelectionTests(DrmTestCase):
    """What _run_container hands Docker for each vendor and selection."""

    def run_container(self, vendor, gpu_devices=None, node_setting=""):
        client = Mock()
        config = {"n_gpu_layers": -1, "ctx_size": 4096}
        if gpu_devices is not None:
            config["gpu_devices"] = gpu_devices
        with patch("api.instances.get_docker_client", return_value=client), \
             patch("api.instances.ensure_docker_network"), \
             patch("api.instances._start_log_relay"), \
             patch("api.instances.get_vendor", return_value=vendor), \
             patch("api.instances.rs.gpu_devices", return_value=node_setting), \
             patch("core.gpu.resolve_render_gids", return_value=[44, 107]):
            _, err = instances_api._run_container(
                inst_id="inst-1", container_name="llamaman-inst-1",
                model_path="/models/chat.gguf", server_port=8000,
                config=config, log_file="/tmp/test.log")
        kwargs = client.containers.run.call_args.kwargs if client.containers.run.called else None
        return kwargs, err

    def test_vulkan_with_a_gpu_chosen_gets_only_that_gpu(self):
        self.the_reported_desktop()
        kwargs, err = self.run_container("vulkan", gpu_devices="0")
        self.assertIsNone(err)
        self.assertEqual(kwargs["devices"], ["/dev/dri/card0:/dev/dri/card0",
                                             "/dev/dri/renderD128:/dev/dri/renderD128"])
        self.assertEqual(kwargs["group_add"], ["44", "107"])

    def test_the_node_setting_applies_when_the_instance_has_none(self):
        self.the_reported_desktop()
        kwargs, _ = self.run_container("vulkan", node_setting="0")
        self.assertEqual(kwargs["devices"], ["/dev/dri/card0:/dev/dri/card0",
                                             "/dev/dri/renderD128:/dev/dri/renderD128"])

    def test_the_instance_choice_wins_over_the_node_setting(self):
        self.the_reported_desktop()
        kwargs, _ = self.run_container("vulkan", gpu_devices="1", node_setting="0")
        self.assertEqual(kwargs["devices"], ["/dev/dri/card1:/dev/dri/card1",
                                             "/dev/dri/renderD129:/dev/dri/renderD129"])

    def test_intel_with_gpus_chosen_gets_only_those(self):
        self.fake.add(0, INTEL, "Arc Pro B50")
        self.fake.add(1, INTEL, "Arc Pro B50")
        kwargs, _ = self.run_container("intel", gpu_devices="1")
        self.assertEqual(kwargs["devices"], ["/dev/dri/card1:/dev/dri/card1",
                                             "/dev/dri/renderD129:/dev/dri/renderD129"])

    def test_nothing_chosen_or_all_gets_every_gpu(self):
        self.the_reported_desktop()
        for vendor in ("vulkan", "intel"):
            for choice in (None, "", "all"):
                kwargs, _ = self.run_container(vendor, gpu_devices=choice)
                self.assertEqual(kwargs["devices"], ["/dev/dri:/dev/dri"], (vendor, choice))

    def test_a_gpu_that_isnt_on_the_node_fails_the_launch(self):
        self.the_reported_desktop()
        kwargs, err = self.run_container("vulkan", gpu_devices="0,5")
        self.assertIsNone(kwargs)  # never reached Docker
        self.assertIn("GPU 5 isn't on this node", err)

    def test_a_choice_that_isnt_gpu_numbers_fails_the_launch(self):
        self.the_reported_desktop()
        kwargs, err = self.run_container("vulkan", gpu_devices="0,a")
        self.assertIsNone(kwargs)
        self.assertIn("GPU Devices must be GPU numbers", err)

    def test_without_sysfs_every_gpu_is_passed_and_the_log_says_so(self):
        with self.assertLogs("llamaman", level="WARNING") as logs:
            kwargs, err = self.run_container("vulkan", gpu_devices="0")
        self.assertIsNone(err)
        self.assertEqual(kwargs["devices"], ["/dev/dri:/dev/dri"])
        self.assertIn("not applied", "\n".join(logs.output))

    def test_rocm_is_unchanged(self):
        self.the_reported_desktop()
        kwargs, _ = self.run_container("rocm", gpu_devices="0")
        self.assertEqual(kwargs["devices"], ["/dev/kfd:/dev/kfd", "/dev/dri:/dev/dri"])
        self.assertEqual(kwargs["environment"]["ROCR_VISIBLE_DEVICES"], "0")


class GpuLabelTests(unittest.TestCase):
    """The instance card names the GPUs an instance runs on, now on Intel and
    Vulkan too (Intel used to always name GPU 0, Vulkan nothing)."""

    GPUS = [{"index": 0, "name": "RX 9070 XT"}, {"index": 1, "name": "iGPU"}]

    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(instances_api.bp)
        self.client = app.test_client()
        with instances_lock:
            self._saved = {k: dict(v) for k, v in instances.items()}
            instances.clear()
        self.addCleanup(self._restore)

    def _restore(self):
        with instances_lock:
            instances.clear()
            instances.update(self._saved)

    def labels(self, vendor, gpu_devices="", **config):
        with instances_lock:
            instances["inst-1"] = {"id": "inst-1", "status": "healthy", "container_id": "c1",
                                   "config": {"gpu_devices": gpu_devices, **config}}
        docker_client = Mock()
        docker_client.containers.get.side_effect = Exception("no docker here")
        with patch("core.gpu.get_vendor", return_value=vendor), \
             patch("core.gpu.query_gpus", return_value=self.GPUS), \
             patch("api.instances.rs.gpu_devices", return_value=""), \
             patch("api.instances.get_docker_client", return_value=docker_client):
            return self.client.get("/api/instances/container-stats").get_json()["inst-1"]["gpus"]

    def test_vulkan_and_intel_name_the_chosen_gpus(self):
        for vendor in ("vulkan", "intel"):
            self.assertEqual(self.labels(vendor, "0"), ["RX 9070 XT [0]"], vendor)
            self.assertEqual(self.labels(vendor), ["RX 9070 XT [0]", "iGPU [1]"], vendor)

    def test_an_instance_given_no_gpu_names_none(self):
        # The engine's own rule, as at launch: llama.cpp with GPU Layers 0,
        # whisper.cpp with CPU Only (#227), which used to name every GPU.
        self.assertEqual(self.labels("cuda", n_gpu_layers=0), [])
        self.assertEqual(self.labels("cuda", engine="whisper", whisper_cpu_only=True), [])
        self.assertEqual(self.labels("cuda", "1", engine="whisper"), ["iGPU [1]"])


if __name__ == "__main__":
    unittest.main()
