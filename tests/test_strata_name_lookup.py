# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A Strata name finds the instance that runs it (#164).

Every part of a split GGUF is a library file and each carries the Strata
name, so "strata/qwen-iq3_s" (or Strata's served name) can mean part 1 or
part 2. It must resolve to the file a running or sleeping instance was
launched from, otherwise to part 1 - never a later part, which no instance
runs from, or the model API thinks the model isn't running and launches it."""

import os
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman_api
from core.helpers import is_later_split_part
from core.state import instances, instances_lock

DIR = "/models/strata/iq3_s/IQ3_S"
PART1 = f"{DIR}/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
PART2 = f"{DIR}/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
STRATA = {"strata": "strata/qwen-IQ3_S"}
NAMES = ("strata/qwen-iq3_s", "strata/qwen-IQ3_S", "qwen3.8-flash-next-iq3_s")


def _entry(path):
    return {"name": os.path.basename(path)[:-5], "path": path, "type": "gguf",
            "engine_models": dict(STRATA)}


class SplitPartTests(unittest.TestCase):

    def test_later_parts(self):
        self.assertTrue(is_later_split_part(PART2))
        self.assertTrue(is_later_split_part("/m/x-00003-of-00004.GGUF"))

    def test_not_later_parts(self):
        for path in (PART1, "/m/plain.gguf", "/m/x-00001-of-00001.gguf", "", None, "/strata/qwen-IQ3_S"):
            self.assertFalse(is_later_split_part(path), path)


class LookupTests(unittest.TestCase):

    def setUp(self):
        # Part 2 first, as the library listed it on the node that hit this.
        p = patch("api.llamaman._library", return_value=[_entry(PART2), _entry(PART1)])
        p.start()
        self.addCleanup(p.stop)
        with instances_lock:
            saved = dict(instances)
            instances.clear()

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)

    def _instance(self, inst_id, status, source):
        with instances_lock:
            instances[inst_id] = {
                "id": inst_id, "status": status, "model_path": "/strata/qwen-IQ3_S", "port": 8000,
                "config": {"engine": "strata", "engine_source_path": source}}

    def _find(self, name):
        return llamaman_api._find_model_by_name(name)

    def test_without_an_instance_part_one_is_picked(self):
        for name in NAMES:
            m = self._find(name)
            self.assertEqual((m["path"], m["_engine"]), (PART1, "strata"), name)

    def test_the_running_instances_file_is_picked(self):
        self._instance("a", "healthy", PART1)
        for name in NAMES:
            self.assertEqual(self._find(name)["path"], PART1, name)

    def test_an_instance_launched_from_part_two_is_still_found(self):
        self._instance("a", "sleeping", PART2)
        self.assertEqual(self._find("strata/qwen-iq3_s")["path"], PART2)

    def test_a_live_instance_wins_over_a_stopped_one(self):
        self._instance("old", "stopped", PART2)
        self._instance("new", "healthy", PART1)
        self.assertEqual(self._find("strata/qwen-iq3_s")["path"], PART1)

    def test_a_request_reaches_the_running_instance(self):
        self._instance("a", "healthy", PART1)
        with patch("core.model_alias.resolve_to_path", return_value=None):
            for name in NAMES:
                inst, err = llamaman_api._ensure_model_running(name)
                self.assertIsNone(err, name)
                self.assertEqual(inst["id"], "a", name)

    def test_file_names_still_resolve_exactly(self):
        self.assertEqual(self._find("qwen3.8-flash-next-gsq-rco-iq3_s-00002-of-00002")["path"], PART2)
        self.assertNotIn("_engine", self._find("qwen3.8-flash-next-gsq-rco-iq3_s-00001-of-00002"))


if __name__ == "__main__":
    unittest.main()
