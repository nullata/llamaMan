# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""AMD card names (#172).

AMD's sysfs has product_name on some cards only, so a desktop RX 9070 XT and
most integrated GPUs showed as "AMD GPU". They are now named from libdrm's
amdgpu.ids by device ID and revision: the host's copy if mounted, then the copy
shipped in core/hwdata, then the system's pci.ids, then "AMD GPU".
"""

import os
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.gpu as gpu

SHIPPED = os.path.join(REPO_ROOT, "core", "hwdata", "amdgpu.ids")


class AmdNameTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.drm = os.path.join(self.root, "class", "drm")
        os.makedirs(self.drm)
        self.host_ids = os.path.join(self.root, "host", "amdgpu.ids")
        self.pci_ids = os.path.join(self.root, "pci.ids")
        for p in (patch.object(gpu, "_DRM_CLASS_DIR", self.drm),
                  patch.object(gpu, "_AMDGPU_IDS_PATHS", (self.host_ids, SHIPPED)),
                  patch.object(gpu, "_PCI_IDS_PATHS", (self.pci_ids,))):
            p.start()
            self.addCleanup(p.stop)
        for cached in (gpu._amdgpu_ids_name, gpu._pci_ids_name):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def card(self, n, device, revision, product_name=None):
        dev = os.path.join(self.root, "devices", f"pci{n}")
        os.makedirs(dev)
        files = {"vendor": "0x1002", "device": device, "revision": revision,
                 "mem_info_vram_used": "0", "mem_info_vram_total": "0"}
        if product_name is not None:
            files["product_name"] = product_name
        for name, text in files.items():
            with open(os.path.join(dev, name), "w") as f:
                f.write(text + "\n")
        os.makedirs(os.path.join(self.drm, f"card{n}"))
        os.symlink(dev, os.path.join(self.drm, f"card{n}", "device"))

    def names(self):
        return [g["name"] for g in gpu.query_amd_sysfs()]

    def write(self, path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def test_the_revision_tells_the_9070_cards_apart(self):
        # One device ID, three cards: the shipped list names each.
        for n, rev in enumerate(("0xc0", "0xc3", "0xc2")):
            self.card(n, "0x7550", rev)
        self.assertEqual(self.names(), ["AMD Radeon RX 9070 XT", "AMD Radeon RX 9070",
                                        "AMD Radeon RX 9070 GRE"])

    def test_product_name_from_sysfs_wins(self):
        self.card(0, "0x7550", "0xc0", product_name="AMD Radeon AI PRO R9700")
        self.assertEqual(self.names(), ["AMD Radeon AI PRO R9700"])

    def test_the_hosts_copy_is_read_first(self):
        self.write(self.host_ids, "# host\n\n1.0.0\n7550,\tC0,\tAMD Radeon RX 9070 XT (host)\n")
        self.card(0, "0x7550", "0xc0")
        self.assertEqual(self.names(), ["AMD Radeon RX 9070 XT (host)"])

    def test_a_card_missing_from_an_older_host_copy_is_found_in_the_shipped_one(self):
        self.write(self.host_ids, "1.0.0\n73BF,\tC0,\tAMD Radeon RX 6900 XT\n")
        self.card(0, "0x7550", "0xc3")
        self.assertEqual(self.names(), ["AMD Radeon RX 9070"])

    def test_a_card_in_neither_list_is_named_from_pci_ids(self):
        # #171's iGPU (Granite Ridge) isn't in amdgpu.ids 2.4.134.
        self.write(self.pci_ids,
                   "1002  Advanced Micro Devices, Inc. [AMD/ATI]\n"
                   "\t13c0  Granite Ridge [Radeon Graphics]\n"
                   "\tfff0  Something [AMD Thing]\n"
                   "1022  Advanced Micro Devices, Inc. [AMD]\n")
        self.card(0, "0x13c0", "0xc5")
        self.card(1, "0xfff0", "0x00")
        self.assertEqual(self.names(), ["AMD Radeon Graphics", "AMD Thing"])

    def test_a_card_in_no_list_stays_amd_gpu(self):
        self.card(0, "0xfff1", "0x00")
        self.assertEqual(self.names(), ["AMD GPU"])

    def test_a_card_without_a_revision_file_still_tries_pci_ids(self):
        self.write(self.pci_ids, "1002  AMD\n\t7550  Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]\n")
        self.card(0, "0x7550", "0xc0")
        os.remove(os.path.join(self.root, "devices", "pci0", "revision"))
        self.assertEqual(self.names(), ["AMD Radeon RX 9070/9070 XT/9070 GRE"])

    def test_the_shipped_list_is_there_and_readable(self):
        with open(SHIPPED) as f:
            entries = [line for line in f if line[:1].isalnum() and line.count(",") >= 2]
        self.assertGreater(len(entries), 500)


if __name__ == "__main__":
    unittest.main()
