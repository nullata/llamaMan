# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Error bodies on the model API, per client family (#201).

  Ollama     {"error": "<message>"}
  OpenAI     {"error": {"message": "<message>", "code": "<code>"}}
  Anthropic  {"type": "error", "error": {"type": "<by status>", "message": "<message>",
                                         "details": {"error_code": "<code>"}}}

The family comes from the route in the pipeline, and from the request path
everywhere else (auth, the cluster, the gate).
"""

import os
import unittest
from unittest.mock import patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman
from core.api_errors import anthropic_error_type, error_payload, family_for_path


class AnthropicErrorType(unittest.TestCase):

    def test_error_type_follows_status(self):
        for status, kind in (
            (400, "invalid_request_error"),
            (401, "authentication_error"),
            (403, "permission_error"),
            (404, "not_found_error"),
            (413, "request_too_large"),
            (422, "invalid_request_error"),
            (429, "rate_limit_error"),
            (500, "api_error"),
            (502, "api_error"),
            (503, "overloaded_error"),
            (504, "timeout_error"),
            (529, "overloaded_error"),
        ):
            with self.subTest(status=status):
                self.assertEqual(anthropic_error_type(status), kind)

    def test_other_4xx_is_invalid_request_and_other_5xx_is_api_error(self):
        self.assertEqual(anthropic_error_type(409), "invalid_request_error")
        self.assertEqual(anthropic_error_type(501), "api_error")


class ErrorPayload(unittest.TestCase):

    def test_ollama_payload_is_a_plain_string(self):
        self.assertEqual(error_payload("ollama", "boom", 500, code="x"), {"error": "boom"})

    def test_openai_payload_nests_the_message_and_adds_the_code(self):
        self.assertEqual(error_payload("openai", "boom", 503), {"error": {"message": "boom"}})
        self.assertEqual(error_payload("openai", "boom", 503, code="model_limit"),
                         {"error": {"message": "boom", "code": "model_limit"}})

    def test_anthropic_payload_shape(self):
        self.assertEqual(error_payload("anthropic", "boom", 400), {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "boom"},
        })

    def test_anthropic_payload_puts_the_code_in_details(self):
        self.assertEqual(error_payload("anthropic", "full", 503, code="model_limit"), {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "full",
                      "details": {"error_code": "model_limit"}},
        })


class FamilyForPath(unittest.TestCase):

    def test_path_picks_the_family(self):
        for path, family in (
            ("/api/chat", "ollama"),
            ("/api/generate", "ollama"),
            ("/v1/messages", "anthropic"),
            ("/v1/messages/count_tokens", "anthropic"),
            ("/v1/chat/completions", "openai"),
            ("/v1/completions", "openai"),
            ("/completion", "openai"),
            ("/v1/embeddings", "openai"),
            ("/rerank", "openai"),
            ("/v1/messagesfoo", "openai"),
        ):
            with self.subTest(path=path):
                self.assertEqual(family_for_path(path), family)


def _route(family):
    return llamaman._Route(endpoint="t", family=family, prepare=llamaman._as_sent,
                           forward=lambda call, stream: (None, False))


class RouteErrors(unittest.TestCase):
    """_Route's own errors and model errors, by family."""

    def setUp(self):
        self.ctx = Flask(__name__).test_request_context()
        self.ctx.push()
        self.addCleanup(self.ctx.pop)

    def test_route_error_uses_its_family_shape(self):
        for family, expected in (
            ("ollama", {"error": "bad"}),
            ("openai", {"error": {"message": "bad"}}),
            ("anthropic", {"type": "error",
                           "error": {"type": "invalid_request_error", "message": "bad"}}),
        ):
            with self.subTest(family=family):
                resp, status = _route(family).error("bad", 422)
                self.assertEqual(status, 422)
                self.assertEqual(resp.get_json(), expected)

    def test_model_not_found_is_500_on_ollama_503_on_openai_404_on_anthropic(self):
        err = llamaman.ModelNotFound("model 'nope' not found")
        for family, status, body in (
            ("ollama", 500, {"error": "model 'nope' not found"}),
            ("openai", 503, {"error": {"message": "model 'nope' not found"}}),
            ("anthropic", 404, {"type": "error", "error": {
                "type": "not_found_error", "message": "model 'nope' not found"}}),
        ):
            with self.subTest(family=family):
                resp = _route(family).model_error(err)
                self.assertEqual(resp.status_code, status)
                self.assertEqual(resp.get_json(), body)

    def test_anthropic_typed_model_error_keeps_its_status_and_code(self):
        err = llamaman.ModelUnavailable("model_limit", "limit reached", http_status=503)
        resp = _route("anthropic").model_error(err)
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.get_json(), {"type": "error", "error": {
            "type": "overloaded_error", "message": "limit reached",
            "details": {"error_code": "model_limit"}}})

    def test_anthropic_launch_failure_is_503_like_openai(self):
        resp = _route("anthropic").model_error("docker said no")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.get_json()["error"]["type"], "overloaded_error")

    def test_anthropic_follows_the_openai_eviction_toggle(self):
        for on in (False, True):
            with self.subTest(toggle=on), \
                    patch.object(llamaman, "_openai_can_evict_admin_instances", return_value=on):
                self.assertEqual(_route("anthropic").ensure_kwargs(),
                                 _route("openai").ensure_kwargs())
                self.assertEqual(_route("anthropic").ensure_kwargs(),
                                 {"allow_eviction": on, "can_evict_admin": on})
        self.assertEqual(_route("ollama").ensure_kwargs(), {})


class NotFoundIsTyped(unittest.TestCase):

    def test_unknown_model_comes_back_as_model_not_found(self):
        with patch("core.model_alias.resolve_to_path", return_value="/models/x.gguf"), \
                patch.object(llamaman, "_find_model_by_name", return_value=None), \
                patch("api.cluster.group_unroutable_error", return_value=None):
            inst, err = llamaman._ensure_model_running("nope")
        self.assertIsNone(inst)
        self.assertIsInstance(err, llamaman.ModelNotFound)
        self.assertEqual(err, "model 'nope' not found")


if __name__ == "__main__":
    unittest.main()
