# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""core/self_container.py (issue #124): the Docker network and published ports
read from llamaMan's own container, and the startup warnings."""

import os
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from core import self_container as sc


def fake(networks, ports):
    c = Mock()
    c.attrs = {"NetworkSettings": {"Networks": {n: {} for n in networks}, "Ports": ports}}
    return c


class SelfContainerTests(unittest.TestCase):
    def setUp(self):
        sc._cache.clear()
        p = patch.dict(os.environ, {}, clear=False)
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop("LLAMA_NETWORK", None)
        self.addCleanup(sc._cache.clear)

    def _with(self, container):
        sc._cache["container"] = container

    def test_network_from_own_container(self):
        self._with(fake(["bridge", "llm-docker"], {}))
        self.assertEqual(sc.llama_network(), "llm-docker")

    def test_default_network_preferred_and_fallback(self):
        self._with(fake(["zzz", "llamaman-net"], {}))
        self.assertEqual(sc.llama_network(), "llamaman-net")
        sc._cache.clear()
        self._with(None)
        self.assertEqual(sc.llama_network(), "llamaman-net")

    def test_explicit_network_wins(self):
        os.environ["LLAMA_NETWORK"] = "mine"
        self._with(fake(["other"], {}))
        self.assertEqual(sc.llama_network(), "mine")

    def test_published_ports(self):
        self._with(fake([], {"8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "12020"}],
                             "5000/tcp": [{"HostPort": "5005"}], "53/udp": [{"HostPort": "53"}],
                             "9000/tcp": None}))
        self.assertEqual(sc.published_ports(), {8000: [12020], 5000: [5005]})

    def test_warns_when_instance_ports_are_not_published(self):
        self._with(fake(["llm"], {"9000/tcp": [{"HostPort": "8000"}]}))
        with patch("config.PORT_RANGE_START", 8000), patch("config.PORT_RANGE_END", 8001), \
             patch.object(sc.logger, "warning") as warn:
            sc.startup_checks()
        self.assertTrue(any("aren't published" in str(c.args[0]) for c in warn.call_args_list))

    def test_no_warning_when_range_is_published(self):
        self._with(fake(["llm"], {"8000/tcp": [{"HostPort": "12020"}], "8001/tcp": [{"HostPort": "12021"}]}))
        with patch("config.PORT_RANGE_START", 8000), patch("config.PORT_RANGE_END", 8001), \
             patch.object(sc.logger, "warning") as warn:
            sc.startup_checks()
        warn.assert_not_called()

    def test_warns_when_explicit_network_is_not_attached(self):
        os.environ["LLAMA_NETWORK"] = "elsewhere"
        self._with(fake(["llm"], {}))
        with patch("config.PORT_RANGE_START", 1), patch("config.PORT_RANGE_END", 0), \
             patch.object(sc.logger, "warning") as warn:
            sc.startup_checks()
        self.assertIn("LLAMA_NETWORK", warn.call_args_list[0].args[0])


if __name__ == "__main__":
    unittest.main()
