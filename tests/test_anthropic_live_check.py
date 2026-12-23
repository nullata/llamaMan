# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""scripts/anthropic-live-check.py checks the Anthropic Messages API (#201)
on a live instance with the official SDK. Here it runs against the model API
served over real HTTP, auth included, with a fake model server behind it.

The checks that need the SDK are skipped when it isn't installed: CI installs
requirements.txt only, and the SDK isn't one of llamaMan's dependencies.
"""

import contextlib
import importlib.util
import io
import json
import os
import threading
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from flask import Flask
from werkzeug.serving import WSGIRequestHandler, make_server

import api.llamaman as llamaman
from api import auth
from core.state import instances, instances_lock

try:
    import anthropic
except ImportError:
    anthropic = None

SCRIPT = os.path.join(REPO_ROOT, "scripts", "anthropic-live-check.py")
GOOD = "llm-good-key"
CHECKS = [
    "models list and lookup",
    "chat, key in x-api-key",
    "chat, key as Bearer",
    "streamed chat",
    "count_tokens",
    "tool call round trip",
    "tool call streamed",
    "thinking",
    "unknown model is a 404",
    "wrong key is a 401",
]


def _load():
    spec = importlib.util.spec_from_file_location("anthropic_live_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WithoutTheSDK(unittest.TestCase):

    def test_it_says_how_to_install_it_and_exits_2(self):
        check = _load()
        err = io.StringIO()
        with patch.object(check, "anthropic", None), contextlib.redirect_stderr(err):
            code = check.main(["--model", "m"])
        self.assertEqual(code, 2)
        self.assertIn("pip install anthropic", err.getvalue())


# --- a fake model server behind the real model API ---------------------------

class _Upstream:
    """Enough of a requests.Response for the model API's forwarders."""

    def __init__(self, payload=None, chunks=None):
        self.status_code = 200
        self._payload, self._chunks = payload, chunks or []
        self.headers = {"Content-Type": "text/event-stream" if chunks else "application/json"}
        self.text = json.dumps(payload) if payload is not None else b"".join(self._chunks).decode()
        self.raw, self.encoding, self.closed = None, None, False

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=None):
        yield from self._chunks

    def iter_lines(self, decode_unicode=True):
        yield from self.text.splitlines()

    def close(self):
        self.closed = True


def _event(data):
    return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n".encode()


def _sse(message):
    """The Messages stream llama.cpp and Strata send for `message`."""
    out = [_event({"type": "message_start", "message": {
        **message, "content": [], "stop_reason": None,
        "usage": {"input_tokens": 7, "output_tokens": 1}}})]
    for i, block in enumerate(message["content"]):
        if block["type"] == "text":
            start, deltas = {"type": "text", "text": ""}, [
                {"type": "text_delta", "text": block["text"][:3]},
                {"type": "text_delta", "text": block["text"][3:]}]
        elif block["type"] == "thinking":
            start, deltas = {"type": "thinking", "thinking": "", "signature": ""}, [
                {"type": "thinking_delta", "thinking": block["thinking"]},
                {"type": "signature_delta", "signature": "sig"}]
        else:
            raw = json.dumps(block["input"])
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": raw[:5]},
                      {"type": "input_json_delta", "partial_json": raw[5:]}]
        out.append(_event({"type": "content_block_start", "index": i, "content_block": start}))
        out += [_event({"type": "content_block_delta", "index": i, "delta": d}) for d in deltas]
        out.append(_event({"type": "content_block_stop", "index": i}))
    out.append(_event({"type": "message_delta", "usage": {"output_tokens": 9},
                       "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None}}))
    out.append(_event({"type": "message_stop"}))
    return out


class _Quiet(WSGIRequestHandler):
    def log(self, *args):
        pass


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


@unittest.skipIf(anthropic is None, "the anthropic SDK isn't installed")
class AgainstTheModelAPI(unittest.TestCase):

    def setUp(self):
        self.text = "Hello from the fake model."
        self.stop = "end_turn"
        self.sent = []
        self.calls_tools = True
        self.thinks = True
        self.require_auth = True
        inst = {"id": "inst-1", "port": 8001, "status": "healthy", "_server_host": "h",
                "_server_port": 8080, "_internal_port": 8080, "_last_request_at": 0,
                "started_at": 0, "model_path": "/models/m.gguf", "stats": {}, "config": {}}

        def ensure(name, *a, **kw):
            if name in ("m", "strata/m"):    # the second as Strata's names for a file
                return inst, None
            return None, llamaman.ModelNotFound(f"model '{name}' not found")

        handle = Mock()
        for target, value in (
            ("api.auth.get_storage", lambda: _Storage()),
            ("api.auth.is_require_auth_enabled", lambda: self.require_auth),
            ("api.auth.is_cluster_peer_request", lambda: False),
            ("api.cluster.dispatch_inference", Mock(return_value=None)),
            ("api.llamaman._openai_can_evict_admin_instances", Mock(return_value=False)),
            ("api.llamaman._ensure_model_running", ensure),
            ("api.llamaman.record_request", Mock(return_value=handle)),
            ("api.llamaman.finalize_async", Mock()),
            ("api.llamaman.request_local_worker", self.upstream),
            ("api.llamaman._advertised_library",
             lambda: [{"path": "/models/m.gguf", "name": "m.gguf", "type": "gguf"}]),
            ("api.llamaman._gguf_meta_for", lambda *_a: {}),
            ("api.llamaman._effective_ctx_for_model", lambda *_a: 8192),
            ("api.llamaman._remote_library_entries", lambda taken, builder: []),
            ("api.llamaman._cluster_group_entries", lambda taken, builder: []),
            ("api.cluster_library.advertise_tag", lambda: False),
            ("core.model_alias.pretty_name_for_path", lambda _p: ""),
            ("proxy.drain_gate", Mock()),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        with instances_lock:
            saved = dict(instances)
            instances["inst-1"] = inst
        self.addCleanup(lambda: (instances.clear(), instances.update(saved)))

        app = Flask(__name__)
        auth.init_auth(app)
        app.register_blueprint(llamaman.bp)
        server = make_server("127.0.0.1", 0, app, threaded=True, request_handler=_Quiet)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        self.check = _load()

    def upstream(self, url, *, method="POST", json=None, data=None, headers=None, stream=False):
        self.sent.append((url, json))
        if url.endswith("/v1/messages/count_tokens"):
            return _Upstream(payload={"input_tokens": 5})
        content, stop = [{"type": "text", "text": self.text}], self.stop
        last = json["messages"][-1]["content"]
        answering_a_tool = isinstance(last, list) and last[0].get("type") == "tool_result"
        if json.get("tools") and self.calls_tools and not answering_a_tool:
            content, stop = [{"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                              "input": {"city": "Paris"}}], "tool_use"
        if json.get("thinking") and self.thinks:
            content = [{"type": "thinking", "thinking": "391 = 17 * 23", "signature": "sig"}] + content
        message = {"id": "msg_1", "type": "message", "role": "assistant", "model": json["model"],
                   "content": content, "stop_reason": stop, "stop_sequence": None,
                   "usage": {"input_tokens": 7, "output_tokens": 9}}
        return _Upstream(chunks=_sse(message)) if json.get("stream") else _Upstream(payload=message)

    def rows(self, model="m"):
        return {name: status for status, name, _detail in self.check.run(self.base, model, GOOD)}

    def main(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.check.main(["--base-url", self.base, "--model", "m", "--key", GOOD])
        return code, out.getvalue()

    def test_every_check_passes_against_a_model_that_does_everything(self):
        self.assertEqual(self.rows(), {name: "PASS" for name in CHECKS})

    def test_main_prints_each_check_and_a_summary_and_exits_0(self):
        code, out = self.main()
        self.assertEqual(code, 0)
        for name in CHECKS:
            self.assertIn(f"PASS  {name}", out)
        self.assertIn("10 passed, 0 failed, 0 info", out)

    def test_a_model_that_skips_the_tool_or_thinking_is_info_not_a_fail(self):
        self.calls_tools = False
        self.thinks = False
        rows = self.rows()
        for name in ("tool call round trip", "tool call streamed", "thinking"):
            self.assertEqual(rows[name], "INFO", name)
        code, _out = self.main()
        self.assertEqual(code, 0)

    def test_an_empty_reply_fails_and_main_exits_1(self):
        self.text = ""
        rows = self.rows()
        for name in ("chat, key in x-api-key", "chat, key as Bearer", "streamed chat"):
            self.assertEqual(rows[name], "FAIL", name)
        code, out = self.main()
        self.assertEqual(code, 1)
        self.assertIn("FAIL  streamed chat", out)

    def test_the_chat_checks_leave_room_for_a_model_that_thinks_first(self):
        self.rows()
        limits = [body["max_tokens"] for url, body in self.sent if url.endswith("/v1/messages")]
        self.assertTrue(limits)
        self.assertGreaterEqual(min(limits), 1024)

    def test_a_reply_cut_by_max_tokens_before_any_text_is_info(self):
        self.text = ""
        self.stop = "max_tokens"
        rows = self.rows()
        for name in ("chat, key in x-api-key", "chat, key as Bearer", "streamed chat"):
            self.assertEqual(rows[name], "INFO", name)

    def test_a_name_the_list_doesnt_show_is_info_and_the_rest_still_runs(self):
        # Strata's names for a file (strata/<tag>) reach its instance, but
        # /v1/models lists the file's own name.
        rows = self.rows("strata/m")
        self.assertEqual(rows["models list and lookup"], "INFO")
        self.assertEqual({n: s for n, s in rows.items() if n != "models list and lookup"},
                         {n: "PASS" for n in CHECKS[1:]})

    def test_the_wrong_key_check_is_info_when_require_auth_is_off(self):
        self.require_auth = False
        rows = self.rows()
        self.assertEqual(rows["wrong key is a 401"], "INFO")
        self.assertEqual(rows["chat, key in x-api-key"], "PASS")


if __name__ == "__main__":
    unittest.main()
