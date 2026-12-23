# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A key's use is recorded wherever the key is accepted (#211).

The model API (Bearer or x-api-key), an instance's own port, the management
API and the knowledge-base MCP endpoint all record it. The stored date is
written at most once a day per key: a use is noted in memory and storage is
touched only when today's date isn't stored yet. A failed write never fails
the request, and the next use tries again.
"""

import importlib
import os
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from flask import Blueprint, Flask

from api import auth
import proxy

GOOD = "llm-good-key"


class _Storage:
    def __init__(self):
        self.touched = []
        self.fail = False
        self.settings = {}

    def get_api_key_id(self, raw_key):
        return "k1" if raw_key == GOOD else None

    def verify_api_key(self, raw_key):
        return raw_key == GOOD

    def touch_api_key(self, key_id, day):
        if self.fail:
            raise RuntimeError("database unreachable")
        self.touched.append((key_id, day))

    def get_api_keys(self):
        return [{"id": "k1"}]

    def get_settings(self):
        return self.settings

    def user_count(self):
        return 1


def _app():
    app = Flask(__name__)
    app.secret_key = "test"
    model_api = Blueprint("llamaman", __name__)
    model_api.add_url_rule("/v1/messages", "messages", lambda: "ok", methods=["POST"])
    app.register_blueprint(model_api)
    kb_mcp = Blueprint("kb-mcp", __name__)
    kb_mcp.add_url_rule("/mcp/knowledge", "mcp", lambda: "ok", methods=["POST"])
    app.register_blueprint(kb_mcp)
    app.add_url_rule("/api/instances", "instances", lambda: "ok")
    auth.init_auth(app)
    return app.test_client()


class RecordsUse(unittest.TestCase):

    def setUp(self):
        self.usage = importlib.import_module("core.api_key_usage")
        self.real_today = self.usage.today
        self.storage = _Storage()
        self.day = "2026-12-24"
        for target, value in (
            ("api.auth.get_storage", lambda: self.storage),
            ("api.auth.is_require_auth_enabled", lambda: True),
            ("api.auth.is_cluster_peer_request", lambda: False),
            ("core.api_key_usage.today", lambda: self.day),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        self.usage._written.clear()
        self.addCleanup(self.usage._written.clear)

    def test_a_bearer_key_records_its_use(self):
        r = _app().post("/v1/messages", json={}, headers={"Authorization": f"Bearer {GOOD}"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24")])

    def test_an_x_api_key_records_its_use(self):
        r = _app().post("/v1/messages", json={}, headers={"x-api-key": GOOD})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24")])

    def test_a_management_api_call_records_its_use(self):
        r = _app().get("/api/instances", headers={"Authorization": f"Bearer {GOOD}"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24")])

    def test_a_proxy_port_request_records_its_use(self):
        env = {"REQUEST_METHOD": "POST", "PATH_INFO": "/v1/chat/completions",
               "HTTP_AUTHORIZATION": f"Bearer {GOOD}"}
        self.assertIsNone(proxy._check_proxy_auth(env, MagicMock()))
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24")])

    def test_kb_mcp_per_key_records_its_use(self):
        self.storage.settings = {"kb_mcp_enabled": True, "kb_mcp_access": "per_key"}
        r = _app().post("/mcp/knowledge", json={}, headers={"Authorization": f"Bearer {GOOD}"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24")])

    def test_a_refused_key_records_nothing(self):
        r = _app().post("/v1/messages", json={}, headers={"x-api-key": "llm-wrong"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(self.storage.touched, [])

    def test_uses_on_the_same_day_write_once(self):
        client = _app()
        for _ in range(3):
            client.post("/v1/messages", json={}, headers={"x-api-key": GOOD})
        client.get("/api/instances", headers={"Authorization": f"Bearer {GOOD}"})
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24")])

    def test_the_next_day_writes_again(self):
        client = _app()
        client.post("/v1/messages", json={}, headers={"x-api-key": GOOD})
        self.day = "2026-12-25"
        client.post("/v1/messages", json={}, headers={"x-api-key": GOOD})
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24"), ("k1", "2026-12-25")])

    def test_a_failed_write_doesnt_fail_the_request(self):
        client = _app()
        self.storage.fail = True
        r = client.post("/v1/messages", json={}, headers={"x-api-key": GOOD})
        self.assertEqual(r.status_code, 200)
        self.storage.fail = False      # the next use tries again
        client.post("/v1/messages", json={}, headers={"x-api-key": GOOD})
        self.assertEqual(self.storage.touched, [("k1", "2026-12-24")])

    def test_today_is_the_utc_date(self):
        from datetime import datetime, timezone
        self.assertEqual(self.real_today(), datetime.now(timezone.utc).date().isoformat())


if __name__ == "__main__":
    unittest.main()
