# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Each engine's description carries what the UI needs to show it without
naming it in the page's code (#206, step 2): whether it is the default engine,
what its server is called, its own launch options, its default image, and the
hint for a model it can't run. A fake third engine gets all of it from the
base Engine and shows up in /api/engines."""

import os
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from flask import Flask

import api.engines as engines_api
from core import runtime_settings as rs
from core.engines import ENGINES, describe_engines
from core.engines.base import Engine
from core.engines.strata import StrataEngine


class DummyEngine(Engine):
    name = "dummy"
    label = "Dummy"
    option_keys = ("dummy_mode",)

    def default_image(self) -> str:
        return "dummy:latest"


class NamedServerEngine(DummyEngine):
    name = "named"
    label = "Named"
    server_label = "named-server"


def _describe(name):
    with patch.dict(ENGINES, {"dummy": DummyEngine(), "named": NamedServerEngine()}):
        return next(d for d in describe_engines("cuda") if d["name"] == name)


class DescriptionTests(unittest.TestCase):

    def test_a_new_engine_is_described_from_the_base(self):
        d = _describe("dummy")
        self.assertEqual(d["label"], "Dummy")
        self.assertFalse(d["default"])
        self.assertEqual(d["server_label"], "Dummy")       # its label when it names no server
        self.assertEqual(d["option_keys"], ["dummy_mode"])
        self.assertEqual(d["image"], "dummy:latest")
        self.assertEqual(d["model_hint"], "Dummy can't run this model")

    def test_an_engine_can_name_its_server(self):
        self.assertEqual(_describe("named")["server_label"], "named-server")

    def test_llamacpp_is_the_default_and_runs_llama_server(self):
        d = _describe("llamacpp")
        self.assertTrue(d["default"])
        self.assertEqual(d["server_label"], "llama-server")
        self.assertEqual(d["option_keys"], [])
        self.assertEqual(d["image"], rs.llama_image())

    def test_strata_keeps_its_own_options_and_hint(self):
        d = _describe("strata")
        self.assertFalse(d["default"])
        self.assertEqual(d["server_label"], "Strata")
        self.assertEqual(d["option_keys"], list(StrataEngine.option_keys))
        self.assertIn("recommended models", d["model_hint"])

    def test_exactly_one_default(self):
        with patch.dict(ENGINES, {"dummy": DummyEngine()}):
            self.assertEqual([d["name"] for d in describe_engines("cuda") if d["default"]], ["llamacpp"])


class EngineListTests(unittest.TestCase):

    def test_a_new_engine_shows_up_in_the_engine_list(self):
        app = Flask(__name__)
        app.register_blueprint(engines_api.bp)
        with patch.dict(ENGINES, {"dummy": DummyEngine()}), \
             patch("api.engines.get_vendor", return_value="cuda"):
            data = app.test_client().get("/api/engines").get_json()
        d = next(e for e in data["engines"] if e["name"] == "dummy")
        self.assertEqual((d["label"], d["available"], d["default"]), ("Dummy", True, False))


if __name__ == "__main__":
    unittest.main()
