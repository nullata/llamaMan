# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Client API keys on the model API and the proxy ports (#201).

The Anthropic SDK sends its key in `x-api-key`; OpenAI and Ollama clients send
`Authorization: Bearer`. Both are accepted on the model API (port 42069) and on
each instance's proxy port. The management API stays Bearer or session only.
A refusal comes in the client family's error shape: Anthropic's on
/v1/messages, the plain {"error": "..."} everywhere else, as before.
"""

import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from flask import Blueprint, Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from api import auth
import proxy

GOOD = "llm-good-key"


class _Storage:
    def verify_api_key(self, raw_key):
        return raw_key == GOOD

    def get_api_key_id(self, raw_key):
        return "k1" if raw_key == GOOD else None

    def touch_api_key(self, key_id, day):
        pass

    def get_api_keys(self):
        return [{"id": "k1"}]

    def get_settings(self):
        return {}


class _AuthCase(unittest.TestCase):

    def setUp(self):
        for target, value in (
            ("api.auth.get_storage", lambda: _Storage()),
            ("api.auth.is_require_auth_enabled", lambda: self.require_auth),
            ("api.auth.is_cluster_peer_request", lambda: False),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        self.require_auth = True


class VerifyClientToken(_AuthCase):

    def test_bearer_is_accepted(self):
        self.assertIsNone(auth.verify_client_token({"Authorization": f"Bearer {GOOD}"}))

    def test_x_api_key_is_accepted(self):
        self.assertIsNone(auth.verify_client_token({"x-api-key": GOOD}))

    def test_a_wrong_x_api_key_is_refused(self):
        self.assertEqual(auth.verify_client_token({"x-api-key": "nope"}), "Invalid API key")

    def test_bearer_is_read_first_when_both_are_sent(self):
        self.assertEqual(
            auth.verify_client_token({"Authorization": "Bearer nope", "x-api-key": GOOD}),
            "Invalid API key")
        self.assertIsNone(
            auth.verify_client_token({"Authorization": f"Bearer {GOOD}", "x-api-key": "nope"}))

    def test_no_key_is_refused(self):
        self.assertEqual(auth.verify_client_token({}), "API key required")


def _app():
    """The auth hook in front of stand-ins for the model API's routes, and one
    management route."""
    app = Flask(__name__)
    app.secret_key = "test"
    model_api = Blueprint("llamaman", __name__)
    for path in ("/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/api/chat"):
        model_api.add_url_rule(path, path, lambda: "ok", methods=["POST"])
    model_api.add_url_rule("/v1/models", "/v1/models", lambda: "ok")
    app.register_blueprint(model_api)
    app.add_url_rule("/api/instances", "instances", lambda: "ok")
    auth.init_auth(app)
    return app.test_client()


class ModelApi(_AuthCase):

    def test_model_api_accepts_a_valid_x_api_key(self):
        r = _app().post("/v1/messages", json={}, headers={"x-api-key": GOOD})
        self.assertEqual(r.status_code, 200)

    def test_model_api_rejects_a_wrong_x_api_key(self):
        r = _app().post("/v1/chat/completions", json={}, headers={"x-api-key": "nope"})
        self.assertEqual(r.status_code, 401)

    def test_401_on_v1_messages_is_anthropic_shaped(self):
        for path in ("/v1/messages", "/v1/messages/count_tokens"):
            with self.subTest(path=path):
                r = _app().post(path, json={}, headers={"x-api-key": "nope"})
                self.assertEqual(r.status_code, 401)
                self.assertEqual(r.get_json(), {"type": "error", "error": {
                    "type": "authentication_error", "message": "Invalid API key"}})

    def test_401_elsewhere_is_unchanged(self):
        for path in ("/v1/chat/completions", "/api/chat"):
            with self.subTest(path=path):
                r = _app().post(path, json={})
                self.assertEqual(r.status_code, 401)
                self.assertEqual(r.get_json(), {"error": "API key required"})

    def test_401_is_anthropic_shaped_when_the_client_sends_anthropic_version(self):
        # /v1/models serves both families; the Anthropic SDK always sends
        # anthropic-version, the same signal /v1/models/{id} reads.
        r = _app().get("/v1/models", headers={"x-api-key": "nope", "anthropic-version": "2023-06-01"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.get_json(), {"type": "error", "error": {
            "type": "authentication_error", "message": "Invalid API key"}})

    def test_401_on_v1_models_without_anthropic_version_is_unchanged(self):
        r = _app().get("/v1/models", headers={"Authorization": "Bearer nope"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.get_json(), {"error": "Invalid API key"})

    def test_auth_off_needs_no_key(self):
        self.require_auth = False
        r = _app().post("/v1/messages", json={})
        self.assertEqual(r.status_code, 200)

    def test_management_api_ignores_x_api_key(self):
        r = _app().get("/api/instances", headers={"x-api-key": GOOD})
        self.assertEqual(r.status_code, 401)
        r = _app().get("/api/instances", headers={"Authorization": f"Bearer {GOOD}"})
        self.assertEqual(r.status_code, 200)


def _environ(path, **headers):
    body = json.dumps({"model": "m"}).encode()
    env = {
        "REQUEST_METHOD": "POST", "PATH_INFO": path, "QUERY_STRING": "",
        "CONTENT_LENGTH": str(len(body)), "CONTENT_TYPE": "application/json",
        "wsgi.input": io.BytesIO(body),
    }
    env.update({f"HTTP_{k.upper().replace('-', '_')}": v for k, v in headers.items()})
    return env


class ProxyPort(_AuthCase):

    def test_proxy_port_accepts_x_api_key(self):
        self.assertFalse(proxy._check_proxy_auth(_environ("/v1/messages", **{"x-api-key": GOOD}),
                                                 MagicMock()))

    def test_proxy_port_still_accepts_bearer(self):
        env = _environ("/v1/chat/completions", Authorization=f"Bearer {GOOD}")
        self.assertFalse(proxy._check_proxy_auth(env, MagicMock()))

    def test_proxy_401_on_v1_messages_is_anthropic_shaped(self):
        start = MagicMock()
        app = proxy.make_proxy_app("inst-1", internal_port=9000, proxy_port=8000)
        body = b"".join(app(_environ("/v1/messages", **{"x-api-key": "nope"}), start))
        self.assertTrue(start.call_args[0][0].startswith("401"))
        self.assertEqual(json.loads(body), {"type": "error", "error": {
            "type": "authentication_error", "message": "Invalid API key"}})

    def test_proxy_401_is_anthropic_shaped_when_the_client_sends_anthropic_version(self):
        start = MagicMock()
        app = proxy.make_proxy_app("inst-1", internal_port=9000, proxy_port=8000)
        env = _environ("/v1/models", **{"x-api-key": "nope", "anthropic-version": "2023-06-01"})
        body = b"".join(app(env, start))
        self.assertTrue(start.call_args[0][0].startswith("401"))
        self.assertEqual(json.loads(body), {"type": "error", "error": {
            "type": "authentication_error", "message": "Invalid API key"}})

    def test_proxy_401_elsewhere_is_unchanged(self):
        start = MagicMock()
        app = proxy.make_proxy_app("inst-1", internal_port=9000, proxy_port=8000)
        body = b"".join(app(_environ("/v1/chat/completions"), start))
        self.assertTrue(start.call_args[0][0].startswith("401"))
        self.assertEqual(json.loads(body), {"error": "API key required"})


if __name__ == "__main__":
    unittest.main()
