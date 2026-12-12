# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Requests reach a Strata instance under Strata's own model name (#165).

Strata's server answers only to its served name (setup.py: f"{family}-{size}")
and 404s any other with "is not loaded; currently serving ...". llamaman
routes a request to it by file name, queue group, name@node or Display Name,
so the model is renamed on the way to the server - on the model API (OpenAI
and Ollama routes) and the instance's own port. llama.cpp takes any name and
is left alone."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman_api
from core.engines import ENGINES, upstream_body
from proxy import _apply_upstream_model_name

SERVED = "qwen3.8-flash-next-iq3_s"
STRATA = {"id": "s", "port": 8000, "status": "healthy", "model_path": "/strata/qwen-IQ3_S",
          "config": {"engine": "strata",
                     "engine_source_path": "/models/strata/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"}}
LLAMA = {"id": "l", "port": 8001, "status": "healthy", "model_path": "/models/chat/chat.gguf", "config": {}}
CLIENT_NAMES = ("qwen-3.8-flash-next", "qwen3.8-flash-next-gsq-rco-iq3_s-00001-of-00002@node-b",
                "strata/qwen-iq3_s", "My Display Name")


class EngineTests(unittest.TestCase):

    def test_strata_serves_family_and_size(self):
        self.assertEqual(ENGINES["strata"].upstream_model_name("/strata/qwen-IQ3_S"), SERVED)
        self.assertEqual(ENGINES["strata"].upstream_model_name("strata/qwen-IQ2_XS"), "qwen3.8-flash-next-iq2_xs")

    def test_its_served_name_is_one_it_answers_to(self):
        self.assertIn(SERVED, ENGINES["strata"].served_model_names("/strata/qwen-IQ3_S"))

    def test_llamacpp_takes_any_name(self):
        self.assertIsNone(ENGINES["llamacpp"].upstream_model_name("/models/chat/chat.gguf"))

    def test_unknown_strata_path(self):
        self.assertIsNone(ENGINES["strata"].upstream_model_name("/strata/nothing-X"))


class UpstreamBodyTests(unittest.TestCase):

    def test_every_name_becomes_stratas(self):
        for name in CLIENT_NAMES:
            body = {"model": name, "messages": []}
            sent = upstream_body(body, STRATA)
            self.assertEqual(sent["model"], SERVED, name)
            self.assertEqual(body["model"], name)        # the client's body is not changed

    def test_llamacpp_body_untouched(self):
        body = {"model": "anything"}
        self.assertIs(upstream_body(body, LLAMA), body)

    def test_already_right_or_not_a_dict(self):
        body = {"model": SERVED}
        self.assertIs(upstream_body(body, STRATA), body)
        self.assertEqual(upstream_body([1], STRATA), [1])
        self.assertEqual(upstream_body({"model": "x"}, None), {"model": "x"})


class ProxyPortTests(unittest.TestCase):

    def test_renamed_on_the_instance_port(self):
        raw = json.dumps({"model": "qwen-3.8-flash-next", "stream": True}).encode()
        self.assertEqual(json.loads(_apply_upstream_model_name(raw, STRATA)),
                         {"model": SERVED, "stream": True})

    def test_left_alone(self):
        raw = json.dumps({"model": "x"}).encode()
        self.assertIs(_apply_upstream_model_name(raw, LLAMA), raw)
        for data in (b"", b"not json", b"[1, 2]", json.dumps({"prompt": "no model"}).encode()):
            self.assertEqual(_apply_upstream_model_name(data, STRATA), data)
        self.assertIs(_apply_upstream_model_name(raw, None), raw)


class ModelApiTests(unittest.TestCase):

    def _post(self, path, body, inst):
        app = Flask(__name__)
        app.register_blueprint(llamaman_api.bp)
        with patch("api.llamaman._ensure_model_running", return_value=(dict(inst), None)), \
             patch("api.llamaman.get_gate", return_value=None), \
             patch("api.llamaman.record_request", return_value=None) as record, \
             patch("api.llamaman._proxy_non_streaming") as proxy_fwd, \
             patch("api.llamaman.request_local_worker") as worker:
            proxy_fwd.return_value = {"model": "m", "message": {"role": "assistant", "content": "ok"}, "done": True}
            worker.return_value = Mock(status_code=200, headers={},
                                       json=lambda: {"model": SERVED, "choices": []})
            app.test_client().post(path, json=body)
        sent = proxy_fwd.call_args.args[2] if proxy_fwd.call_args else worker.call_args.kwargs["json"]
        return sent, record

    def test_openai_chat(self):
        sent, record = self._post("/v1/chat/completions",
                                  {"model": "qwen-3.8-flash-next", "messages": [{"role": "user", "content": "hi"}]},
                                  STRATA)
        self.assertEqual(sent["model"], SERVED)
        self.assertEqual(record.call_args.kwargs["model"], "qwen-3.8-flash-next")

    def test_ollama_chat(self):
        sent, _ = self._post("/api/chat", {"model": "qwen-3.8-flash-next", "stream": False,
                                           "messages": [{"role": "user", "content": "hi"}]}, STRATA)
        self.assertEqual(sent["model"], SERVED)

    def test_completions_passthrough(self):
        sent, _ = self._post("/v1/completions", {"model": "strata/qwen-iq3_s", "prompt": "hi"}, STRATA)
        self.assertEqual(sent["model"], SERVED)

    def test_llamacpp_keeps_the_clients_name(self):
        sent, _ = self._post("/v1/chat/completions",
                             {"model": "chat-group", "messages": [{"role": "user", "content": "hi"}]}, LLAMA)
        self.assertEqual(sent["model"], "chat-group")


if __name__ == "__main__":
    unittest.main()
