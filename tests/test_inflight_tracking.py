# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""In-flight request counting per instance (proxy.track_inflight): the busy
signal the dashboard shows, for instances with or without a concurrency gate."""

import os
import unittest
from unittest.mock import Mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import proxy


class InflightTrackingTests(unittest.TestCase):
    def tearDown(self):
        proxy._inflight.clear()

    def test_counts_requests_without_a_gate(self):
        a = proxy.track_inflight("i1", None)
        b = proxy.track_inflight("i1", None)
        self.assertEqual(proxy.inflight_count("i1"), 2)
        self.assertTrue(a)  # truthy, so `if gate: gate.release()` still runs
        a.release()
        b.release()
        self.assertEqual(proxy.inflight_count("i1"), 0)

    def test_release_is_idempotent_and_releases_the_gate_once(self):
        gate = Mock()
        slot = proxy.track_inflight("i2", gate)
        slot.release()
        slot.release()
        self.assertEqual(proxy.inflight_count("i2"), 0)
        gate.release.assert_called_once()

    def test_instances_are_counted_separately(self):
        proxy.track_inflight("a", None)
        self.assertEqual(proxy.inflight_count("a"), 1)
        self.assertEqual(proxy.inflight_count("b"), 0)


if __name__ == "__main__":
    unittest.main()
