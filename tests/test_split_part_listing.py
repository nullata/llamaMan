# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A split GGUF is advertised once, under part 1 (#166).

Only part 1 is launched; the later parts load with it. /v1/models and
/api/tags list part 1 only, other nodes' later parts aren't listed or routed
to, and name lookups don't treat a later part as a model. The library (the
files on disk) still shows every part."""

import os
import unittest
from unittest.mock import patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.cluster_library as cluster_library
import api.llamaman as llamaman_api

PART1 = "/models/big/Big-Q4_K_M-00001-of-00003.gguf"
PART2 = "/models/big/Big-Q4_K_M-00002-of-00003.gguf"
PART3 = "/models/big/Big-Q4_K_M-00003-of-00003.gguf"
PLAIN = "/models/small/Small-Q8_0.gguf"


def _entry(path):
    return {"name": os.path.basename(path)[:-5], "path": path, "type": "gguf",
            "quant": "", "size_bytes": 1, "size_display": "1 B"}


class _Case(unittest.TestCase):

    def setUp(self):
        for target, value in (
            ("api.llamaman._library", lambda: [_entry(p) for p in (PART2, PART3, PART1, PLAIN)]),
            ("api.llamaman._remote_library_entries", lambda taken, builder, **_kw: []),
            ("api.llamaman._cluster_group_entries", lambda taken, builder: []),
            ("api.llamaman._gguf_meta_for", lambda *_a, **_k: {}),
            ("core.model_alias.resolve_to_path", lambda _name: None),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(llamaman_api.bp)
        self.client = app.test_client()


class ListingTests(_Case):

    def test_openai_models(self):
        ids = [m["id"] for m in self.client.get("/v1/models").get_json()["data"]]
        self.assertEqual(sorted(ids), ["big-q4_k_m-00001-of-00003", "small-q8_0"])

    def test_ollama_tags(self):
        names = [m["name"] for m in self.client.get("/api/tags").get_json()["models"]]
        self.assertEqual(len(names), 2)
        self.assertFalse([n for n in names if "-00002-" in n or "-00003-" in n], names)


class LookupTests(_Case):

    def test_a_later_part_is_no_model(self):
        self.assertIsNone(llamaman_api._find_model_by_name("big-q4_k_m-00002-of-00003"))

    def test_a_partial_name_finds_part_one(self):
        self.assertEqual(llamaman_api._find_model_by_name("big-q4_k_m")["path"], PART1)

    def test_part_one_and_plain_files(self):
        self.assertEqual(llamaman_api._find_model_by_name("big-q4_k_m-00001-of-00003")["path"], PART1)
        self.assertEqual(llamaman_api._find_model_by_name("small-q8_0")["path"], PLAIN)


class PeerTests(unittest.TestCase):

    def test_other_nodes_later_parts_are_not_listed_or_routed_to(self):
        node = {"snapshot": {"models": [_entry(PART2), _entry(PART1), _entry(PLAIN)]}}
        self.assertEqual([m["path"] for m in cluster_library._peer_models(node)], [PART1, PLAIN])
        self.assertIsNone(cluster_library.peer_has_model(node, "big-q4_k_m-00002-of-00003"))


if __name__ == "__main__":
    unittest.main()
