# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""GET /v1/models answers OpenAI and Anthropic clients with one list (#201).

Every entry keeps OpenAI's fields (id, object, created, owned_by, plus the
context_length extension) and also carries Anthropic's (type, display_name,
created_at, max_input_tokens). The list carries Anthropic's paging fields
(has_more, first_id, last_id) next to OpenAI's object. Each client reads its
own fields and ignores the rest. GET /v1/models/{id} answers one entry.
"""

import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman


def _model(path):
    return {"path": path, "name": os.path.basename(path), "type": "gguf"}


class _Case(unittest.TestCase):

    def setUp(self):
        self.library = []
        self.remote = []
        self.groups = []
        self.ctx = 0
        for target, value in (
            ("api.llamaman._advertised_library", lambda: self.library),
            ("api.llamaman._gguf_meta_for", lambda *_a: {}),
            ("api.llamaman._effective_ctx_for_model", lambda *_a: self.ctx),
            ("api.llamaman._remote_library_entries", lambda taken, builder: list(self.remote)),
            ("api.llamaman._cluster_group_entries", lambda taken, builder: list(self.groups)),
            ("api.cluster_library.advertise_tag", lambda: False),
            ("core.model_alias.pretty_name_for_path", lambda _p: ""),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(llamaman.bp)
        self.client = app.test_client()

    def models(self):
        return self.client.get("/v1/models").get_json()


class ModelList(_Case):

    def test_v1_models_keeps_the_openai_fields(self):
        self.library = [_model("/models/qwen3-8b.gguf")]
        self.ctx = 8192
        body = self.models()
        self.assertEqual(body["object"], "list")
        entry = body["data"][0]
        for key, value in (("id", "qwen3-8b"), ("object", "model"), ("created", 0),
                           ("owned_by", "local"), ("context_length", 8192), ("max_model_len", 8192)):
            self.assertEqual(entry[key], value, key)

    def test_v1_models_adds_the_anthropic_fields(self):
        self.library = [_model("/models/qwen3-8b.gguf"), _model("/models/gemma-4b.gguf")]
        self.ctx = 8192
        body = self.models()
        entry = body["data"][0]
        self.assertEqual(entry["type"], "model")
        self.assertEqual(entry["display_name"], "qwen3-8b")
        self.assertEqual(entry["created_at"], "1970-01-01T00:00:00Z")
        self.assertEqual(entry["max_input_tokens"], 8192)
        self.assertIs(body["has_more"], False)
        self.assertEqual((body["first_id"], body["last_id"]), ("qwen3-8b", "gemma-4b"))

    def test_created_at_is_created_in_rfc_3339(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            self.library = [_model(f.name)]
            entry = self.models()["data"][0]
        expected = datetime.fromtimestamp(entry["created"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.assertGreater(entry["created"], 0)
        self.assertEqual(entry["created_at"], expected)

    def test_no_context_means_no_max_input_tokens(self):
        self.library = [_model("/models/qwen3-8b.gguf")]
        self.assertNotIn("max_input_tokens", self.models()["data"][0])

    def test_an_empty_list_has_no_first_or_last_id(self):
        body = self.models()
        self.assertEqual(body["data"], [])
        self.assertEqual((body["has_more"], body["first_id"], body["last_id"]), (False, None, None))

    def test_cluster_and_group_entries_get_the_same_fields(self):
        self.remote = [{"id": "remote-b", "object": "model", "created": 0, "owned_by": "b"}]
        self.groups = [{"id": "team", "object": "model", "created": 0, "owned_by": "cluster",
                        "context_length": 4096, "max_model_len": 4096}]
        data = self.models()["data"]
        self.assertEqual([e["id"] for e in data], ["remote-b", "team"])
        for entry in data:
            with self.subTest(id=entry["id"]):
                self.assertEqual((entry["type"], entry["display_name"]), ("model", entry["id"]))
                self.assertEqual(entry["created_at"], "1970-01-01T00:00:00Z")
        self.assertEqual(data[1]["max_input_tokens"], 4096)


class OneModel(_Case):

    def test_v1_models_by_id_returns_one_model(self):
        self.library = [_model("/models/qwen3-8b.gguf"), _model("/models/gemma-4b.gguf")]
        r = self.client.get("/v1/models/gemma-4b")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json(), self.models()["data"][1])

    def test_an_id_with_a_node_tag_or_a_slash(self):
        self.remote = [{"id": "same@b", "object": "model", "created": 0, "owned_by": "b"},
                       {"id": "org/model", "object": "model", "created": 0, "owned_by": "b"}]
        for model_id in ("same@b", "org/model"):
            with self.subTest(model_id=model_id):
                r = self.client.get(f"/v1/models/{model_id}")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.get_json()["id"], model_id)

    def test_v1_models_by_id_unknown_is_404_in_the_family_shape(self):
        r = self.client.get("/v1/models/nope")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.get_json(), {"error": {"message": "model 'nope' not found"}})
        # The Anthropic SDK always sends anthropic-version.
        r = self.client.get("/v1/models/nope", headers={"anthropic-version": "2023-06-01"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.get_json(), {"type": "error", "error": {
            "type": "not_found_error", "message": "model 'nope' not found"}})


if __name__ == "__main__":
    unittest.main()
