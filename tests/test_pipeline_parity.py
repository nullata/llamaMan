# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""How every inference route behaves, pinned before the four copies of the
request pipeline in api/llamaman.py became one (#182), and kept since:

  Ollama       /api/chat, /api/generate
  OpenAI chat  /v1/chat/completions
  completions  /v1/completions, /completion, /v1/systemone
  JSON         /v1/embeddings, /v1/rerank (+ 2 aliases)
  Anthropic    /v1/messages, /v1/messages/count_tokens (#201)

Everything here goes through HTTP (Flask test client) against a fake model
server, so it pins what a client sees and what the node records, not how the
code is laid out. `KeptDifferences` holds where the routes still differ on
purpose; `ChangedByUnifying` what #182 made the same, each with what it did
before.
"""

import base64
import json
import os
import unittest
from unittest.mock import Mock, patch

import requests
from flask import Flask, Response

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman
import proxy
from core.state import instances, instances_lock

INST = "inst-1"

CHAT_MESSAGES = [{"role": "user", "content": "hi"}]

# route -> how to call it and what it should reach upstream.
ROUTES = {
    "ollama_chat": {"path": "/api/chat", "family": "ollama", "upstream": "/v1/chat/completions",
                    "body": {"model": "m", "messages": CHAT_MESSAGES}},
    "ollama_generate": {"path": "/api/generate", "family": "ollama", "upstream": "/v1/chat/completions",
                        "body": {"model": "m", "prompt": "hi"}},
    "openai_chat": {"path": "/v1/chat/completions", "family": "openai", "upstream": "/v1/chat/completions",
                    "body": {"model": "m", "messages": CHAT_MESSAGES}},
    "openai_completions": {"path": "/v1/completions", "family": "openai", "upstream": "/v1/completions",
                           "body": {"model": "m", "prompt": "hi"}},
    "llamacpp_completion": {"path": "/completion", "family": "openai", "upstream": "/completion",
                            "body": {"model": "m", "prompt": "hi"}},
    "systemone": {"path": "/v1/systemone", "family": "openai", "upstream": "/v1/systemone",
                  "body": {"model": "m", "questions": [{"q": "x"}]}},
    "openai_embed": {"path": "/v1/embeddings", "family": "openai", "upstream": "/v1/embeddings",
                     "body": {"model": "m", "input": "hi"}, "config": {"embedding_model": True}},
    "rerank": {"path": "/v1/rerank", "family": "openai", "upstream": "/v1/rerank",
               "body": {"model": "m", "query": "q", "documents": ["a"]}},
    "rerank_v1_reranking": {"path": "/v1/reranking", "family": "openai", "upstream": "/v1/rerank",
                            "body": {"model": "m", "query": "q", "documents": ["a"]}, "label": "rerank"},
    "rerank_bare": {"path": "/rerank", "family": "openai", "upstream": "/v1/rerank",
                    "body": {"model": "m", "query": "q", "documents": ["a"]}, "label": "rerank"},
    "anthropic_messages": {"path": "/v1/messages", "family": "anthropic", "upstream": "/v1/messages",
                           "body": {"model": "m", "max_tokens": 64, "messages": CHAT_MESSAGES}},
    "anthropic_count_tokens": {"path": "/v1/messages/count_tokens", "family": "anthropic",
                               "upstream": "/v1/messages/count_tokens",
                               "body": {"model": "m", "messages": CHAT_MESSAGES}},
}

OLLAMA = ("ollama_chat", "ollama_generate")
ANTHROPIC = ("anthropic_messages", "anthropic_count_tokens")
STREAMING = ("ollama_chat", "ollama_generate", "openai_chat",
             "openai_completions", "llamacpp_completion", "anthropic_messages")
JSON_ONLY = ("openai_embed", "rerank", "rerank_v1_reranking", "rerank_bare",
             "anthropic_count_tokens")
GENERATION = ("ollama_chat", "ollama_generate", "openai_chat",
              "openai_completions", "llamacpp_completion", "anthropic_messages")

CHAT_REPLY = {"choices": [{"message": {"role": "assistant", "content": "ok"},
                           "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
TEXT_REPLY = {"choices": [{"text": "ok"}], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
MESSAGES_REPLY = {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                  "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                  "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 2}}
REPLIES = {
    "ollama_chat": CHAT_REPLY, "ollama_generate": CHAT_REPLY, "openai_chat": CHAT_REPLY,
    "openai_completions": TEXT_REPLY, "llamacpp_completion": TEXT_REPLY,
    "systemone": {"answers": [{"p": 0.9}]},
    "openai_embed": {"data": [{"embedding": [0.1]}]},
    "rerank": {"results": [{"index": 0}]}, "rerank_v1_reranking": {"results": [{"index": 0}]},
    "rerank_bare": {"results": [{"index": 0}]},
    "anthropic_messages": MESSAGES_REPLY, "anthropic_count_tokens": {"input_tokens": 3},
}

SSE_CHAT = [
    b'data: {"choices":[{"delta":{"content":"o"}}]}\n\n',
    b'data: {"choices":[{"delta":{"content":"k"}}]}\n\n',
    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2}}\n\n',
    b"data: [DONE]\n\n",
]
SSE_TEXT = [
    b'data: {"choices":[{"text":"o"}]}\n\n',
    b'data: {"choices":[{"text":"k"}]}\n\n',
    b"data: [DONE]\n\n",
]


def _sse_event(data: dict) -> bytes:
    return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n".encode()


SSE_MESSAGES = [_sse_event(e) for e in (
    {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                                          "content": [], "model": "m", "stop_reason": None,
                                          "stop_sequence": None,
                                          "usage": {"input_tokens": 1, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "o"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "k"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 2}},
    {"type": "message_stop"},
)]


class FakeUpstream:
    """Enough of a requests.Response for the request paths."""

    def __init__(self, status=200, payload=None, text=None, chunks=None,
                 content_type="application/json"):
        self.status_code = status
        self.headers = {"Content-Type": content_type, "Transfer-Encoding": "chunked"}
        self._payload = payload
        self._chunks = list(chunks or [])
        self.text = text if text is not None else (
            json.dumps(payload) if payload is not None else b"".join(self._chunks).decode())
        self.raw = None
        self.encoding = None
        self.closed = False

    def json(self):
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload

    def iter_content(self, chunk_size=None):
        yield from self._chunks

    def iter_lines(self, decode_unicode=True):
        yield from b"".join(self._chunks).decode().splitlines()

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeHandle:
    """A request-log handle that remembers what it was told."""

    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.response = None
        self.error = None
        self.finalized = None

    def mark_first_token(self):
        pass

    def set_metrics(self, **kw):
        pass

    def set_response(self, text="", usage=None, status_code=None):
        self.response = {"text": text, "usage": usage, "status": status_code}

    def set_error(self, status, message):
        self.error = (status, message)

    def finalize(self, streamed=False):
        self.finalized = {"streamed": streamed}


def _inst(**config):
    return {"id": INST, "port": 8001, "status": "healthy",
            "_server_host": "llamaman-inst-1", "_server_port": 8080,
            "_internal_port": 8080, "_last_request_at": 0, "started_at": 0,
            "model_path": "/models/m.gguf", "stats": {}, "config": dict(config)}


class _Case(unittest.TestCase):

    def setUp(self):
        self.app = Flask(__name__)
        self.app.register_blueprint(llamaman.bp)
        with instances_lock:
            saved = dict(instances)
        self.addCleanup(lambda: (instances.clear(), instances.update(saved)))

        self.handles = []

        def _record(body, **kw):
            h = FakeHandle(kw.get("endpoint"))
            self.handles.append(h)
            return h

        def _finalize_async(handle, streamed=False):
            handle.finalize(streamed=streamed)

        self.ensure = Mock(side_effect=lambda *a, **kw: (self.inst, None))
        self.drain = Mock()
        for target, value in (
            ("api.cluster.dispatch_inference", Mock(return_value=None)),
            ("api.llamaman._openai_can_evict_admin_instances", Mock(return_value=False)),
            ("api.llamaman._ensure_model_running", self.ensure),
            ("api.llamaman.record_request", Mock(side_effect=_record)),
            ("api.llamaman.finalize_async", Mock(side_effect=_finalize_async)),
            ("proxy.drain_gate", self.drain),
            ("core.runtime_settings.request_timeout", lambda: 0.05),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._assert_no_inflight_leaks)

    def _assert_no_inflight_leaks(self):
        with proxy._inflight_lock:
            leaked = dict(proxy._inflight)
        self.assertEqual(leaked, {}, f"in-flight leak: {leaked}")

    def use(self, route, **config):
        """Make the instance the route expects and return the route's spec."""
        spec = ROUTES[route]
        self.inst = _inst(**{**spec.get("config", {}), **config})
        with instances_lock:
            instances[INST] = self.inst
        return spec

    def gate(self, max_concurrent=1, depth=200):
        proxy.create_gate(INST, max_concurrent, depth, model_path=None, share_queue=False)
        self.addCleanup(lambda: proxy.remove_gate(INST))
        return proxy.get_gate(INST)

    def post(self, route, body=None, upstream=None, query="", stream=False,
             buffered=True, **body_extra):
        spec = ROUTES[route]
        body = dict(spec["body"] if body is None else body)
        if spec["family"] == "ollama" and "stream" not in body and not stream:
            body["stream"] = False      # Ollama streams unless told not to
        if stream:
            body["stream"] = True
        body.update(body_extra)
        if upstream is None:
            upstream = self.reply(route, stream=stream)
        worker = upstream if isinstance(upstream, Mock) else Mock(return_value=upstream)
        with patch.object(llamaman, "request_local_worker", worker):
            r = self.app.test_client().post(spec["path"] + query, json=body, buffered=buffered)
            if buffered:
                r.get_data()
        return r, worker

    @staticmethod
    def reply(route, stream=False):
        if not stream:
            return FakeUpstream(payload=REPLIES[route])
        chunks = SSE_TEXT if route in ("openai_completions", "llamacpp_completion") else SSE_CHAT
        if route in ANTHROPIC:
            chunks = SSE_MESSAGES
        return FakeUpstream(chunks=chunks, content_type="text/event-stream")

    def error_message(self, route, r):
        body = r.get_json()
        if ROUTES[route]["family"] == "ollama":
            self.assertIsInstance(body["error"], str)
            return body["error"]
        if ROUTES[route]["family"] == "anthropic":
            self.assertEqual(body["type"], "error")
            self.assertIsInstance(body["error"]["type"], str)
        return body["error"]["message"]

    def error_type(self, r):
        return r.get_json()["error"]["type"]

    def label(self, route):
        return ROUTES[route].get("label", route)

    def total_requests(self):
        with instances_lock:
            return (instances[INST].get("stats") or {}).get("total_requests", 0)


class SharedBehaviour(_Case):
    """What every route already does the same way."""

    def test_missing_model_is_400_in_the_family_error_shape(self):
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                r, worker = self.post(route, body={"model": ""})
                self.assertEqual(r.status_code, 400)
                self.assertEqual(self.error_message(route, r), "model is required")
                worker.assert_not_called()

    def test_non_stream_success_forwards_once_logs_and_releases(self):
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                self.handles.clear()
                r, worker = self.post(route)
                self.assertEqual(r.status_code, 200)
                worker.assert_called_once()
                self.assertEqual(worker.call_args.args[0],
                                 f"http://llamaman-inst-1:8080{ROUTES[route]['upstream']}")
                self.assertEqual(gate.active, 0)
                self.assertEqual([h.endpoint for h in self.handles], [self.label(route)])
                h = self.handles[0]
                self.assertEqual(h.response["status"], 200)
                self.assertEqual(h.finalized, {"streamed": False})
                proxy.remove_gate(INST)

    def test_every_route_forwards_the_engine_adjusted_body(self):
        for route in ROUTES:
            with self.subTest(route=route), \
                    patch.object(llamaman, "upstream_body",
                                 side_effect=lambda b, inst: {**b, "_engine": True}):
                self.use(route)
                r, worker = self.post(route)
                self.assertEqual(r.status_code, 200)
                self.assertTrue(worker.call_args.kwargs["json"].get("_engine"))

    def test_model_not_found_is_500_on_ollama_503_on_openai_404_on_anthropic(self):
        not_found = llamaman.ModelNotFound("model 'm' not found")
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                self.ensure.side_effect = lambda *a, **kw: (None, not_found)
                r, worker = self.post(route)
                self.assertEqual(r.status_code,
                                 500 if route in OLLAMA else 404 if route in ANTHROPIC else 503)
                self.assertEqual(self.error_message(route, r), "model 'm' not found")
                worker.assert_not_called()
                self.ensure.side_effect = lambda *a, **kw: (self.inst, None)

    def test_typed_model_error_uses_its_status_and_openai_adds_the_code(self):
        err = llamaman.ModelUnavailable("model_limit", "model limit reached", retry_elsewhere=False)
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                self.ensure.side_effect = lambda *a, **kw: (None, err)
                r, _ = self.post(route)
                self.assertEqual(r.status_code, 503)
                if route in ANTHROPIC:
                    self.assertEqual(self.error_type(r), "overloaded_error")
                    self.assertEqual(r.get_json()["error"]["details"], {"error_code": "model_limit"})
                elif route not in OLLAMA:
                    self.assertEqual(r.get_json()["error"]["code"], "model_limit")
                self.ensure.side_effect = lambda *a, **kw: (self.inst, None)

    def test_ollama_may_evict_openai_and_anthropic_follow_the_openai_toggle(self):
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                self.ensure.reset_mock()
                self.post(route)
                args, kwargs = self.ensure.call_args
                self.assertEqual(args, ("m",))
                if route in OLLAMA:
                    self.assertEqual(kwargs, {})
                else:
                    self.assertEqual(kwargs, {"allow_eviction": False, "can_evict_admin": False})

    def test_full_gate_is_504_and_nothing_is_forwarded_or_logged(self):
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                self.assertTrue(gate.acquire(timeout=1))
                self.handles.clear()
                r, worker = self.post(route)
                self.assertEqual(r.status_code, 504)
                self.assertEqual(self.error_message(route, r), "request timed out waiting for capacity")
                if route in ANTHROPIC:
                    self.assertEqual(self.error_type(r), "timeout_error")
                worker.assert_not_called()
                self.assertEqual(self.handles, [])
                gate.release()
                proxy.remove_gate(INST)

    def test_a_migrated_request_returns_the_peer_answer_unlogged(self):
        peer = Response("from-peer", status=200)
        for route in ROUTES:
            with self.subTest(route=route), \
                    patch("api.cluster.acquire_or_overflow", return_value=(False, peer, None)):
                self.use(route)
                self.gate()
                self.handles.clear()
                r, worker = self.post(route)
                self.assertEqual(r.get_data(as_text=True), "from-peer")
                worker.assert_not_called()
                self.assertEqual(self.handles, [])
                proxy.remove_gate(INST)

    def test_model_that_never_gets_healthy_is_500(self):
        for route in ROUTES:
            with self.subTest(route=route), \
                    patch.object(llamaman, "_wait_for_model_ready", return_value=False):
                self.use(route)
                self.inst["status"] = "starting"
                r, worker = self.post(route)
                self.assertEqual(r.status_code, 500)
                self.assertEqual(self.error_message(route, r),
                                 "model launched but did not become healthy in time")
                worker.assert_not_called()

    def test_model_that_gets_healthy_is_marked_healthy_and_served(self):
        for route in ROUTES:
            with self.subTest(route=route), \
                    patch.object(llamaman, "_wait_for_model_ready", return_value=True):
                self.use(route)
                self.inst["status"] = "starting"
                r, worker = self.post(route)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(instances[INST]["status"], "healthy")

    def test_embedding_model_is_refused_by_the_generation_routes(self):
        for route in GENERATION:
            with self.subTest(route=route):
                self.use(route, embedding_model=True)
                r, worker = self.post(route)
                self.assertEqual(r.status_code, 422)
                self.assertIn("embedding-only", self.error_message(route, r))
                worker.assert_not_called()

    def test_decision_model_is_refused_by_the_generation_routes(self):
        for route in GENERATION:
            with self.subTest(route=route), \
                    patch.object(llamaman, "model_decision_type", return_value="yes_no"):
                self.use(route)
                r, worker = self.post(route)
                self.assertEqual(r.status_code, 422)
                self.assertIn("decision model", self.error_message(route, r))
                worker.assert_not_called()

    def test_systemone_takes_any_model_and_logs_the_answers(self):
        with patch.object(llamaman, "model_decision_type", return_value="yes_no"):
            self.use("systemone", embedding_model=True)
            r, worker = self.post("systemone")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(json.loads(self.handles[0].response["text"]), [{"p": 0.9}])

    def test_embeddings_refuse_a_model_not_set_up_for_them(self):
        self.use("openai_embed", embedding_model=False)
        r, worker = self.post("openai_embed")
        self.assertEqual(r.status_code, 422)
        self.assertIn("not configured as an embedding model", r.get_json()["error"]["message"])
        worker.assert_not_called()

    def test_rerank_takes_any_model(self):
        for route in ("rerank", "rerank_v1_reranking", "rerank_bare"):
            with self.subTest(route=route), \
                    patch.object(llamaman, "model_decision_type", return_value="yes_no"):
                self.use(route, embedding_model=True)
                r, _ = self.post(route)
                self.assertEqual(r.status_code, 200)

    def test_sampling_overrides_apply_to_generation_only(self):
        applies = set(GENERATION)
        for route in ROUTES:
            # The Anthropic route writes only the fields that API has (#201).
            which = ("apply_anthropic_sampling_overrides" if route in ANTHROPIC
                     else "apply_proxy_sampling_overrides")
            with self.subTest(route=route), \
                    patch.object(llamaman, which,
                                 side_effect=lambda b, cfg: {**b, "_sampled": True}):
                self.use(route)
                r, worker = self.post(route)
                self.assertEqual(bool(worker.call_args.kwargs["json"].get("_sampled")),
                                 route in applies)

    def test_upstream_unreachable_drains_the_gate_on_generation_routes(self):
        for route in GENERATION + ("systemone",):
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                self.drain.reset_mock()
                r, _ = self.post(route, upstream=Mock(side_effect=requests.ConnectionError("refused")))
                self.assertEqual(r.status_code, 500)
                self.drain.assert_called_once_with(INST)
                self.assertEqual(gate.active, 0)
                self.assertEqual(self.handles[-1].error[0], 500)
                proxy.remove_gate(INST)


class Streaming(_Case):
    """The three routes that stream."""

    def test_stream_relays_logs_and_releases_after_the_last_chunk(self):
        for route in STREAMING:
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                self.handles.clear()
                r, worker = self.post(route, stream=True)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(worker.call_args.kwargs.get("stream"), True)
                self.assertEqual(gate.active, 0)
                self.assertEqual(self.handles[0].finalized, {"streamed": True})
                proxy.remove_gate(INST)

    def test_client_that_disconnects_mid_stream_frees_the_slot(self):
        for route in STREAMING:
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                r, _ = self.post(route, stream=True, buffered=False)
                with patch.object(llamaman, "request_local_worker",
                                  Mock(return_value=self.reply(route, stream=True))):
                    next(iter(r.response))
                    self.assertEqual(gate.active, 1)
                    r.close()
                self.assertEqual(gate.active, 0)
                proxy.remove_gate(INST)

    def test_stream_content_types(self):
        expected = {"ollama_chat": "application/x-ndjson", "ollama_generate": "application/x-ndjson",
                    "openai_chat": "text/event-stream", "anthropic_messages": "text/event-stream"}
        for route, mimetype in expected.items():
            with self.subTest(route=route):
                self.use(route)
                r, _ = self.post(route, stream=True)
                self.assertEqual(r.mimetype, mimetype)
        # The passthrough routes take the upstream's type.
        for route in ("openai_completions", "llamacpp_completion"):
            with self.subTest(route=route):
                self.use(route)
                r, _ = self.post(route, stream=True,
                                 upstream=FakeUpstream(chunks=SSE_TEXT, content_type="application/x-weird"))
                self.assertEqual(r.mimetype, "application/x-weird")

    def test_ollama_streams_by_default_openai_does_not(self):
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                body = dict(ROUTES[route]["body"])     # no "stream" key at all
                with patch.object(llamaman, "request_local_worker",
                                  Mock(return_value=self.reply(route, stream=route in OLLAMA))) as worker:
                    r = self.app.test_client().post(ROUTES[route]["path"], json=body)
                    r.get_data()
                self.assertEqual(bool(worker.call_args.kwargs.get("stream")), route in OLLAMA)

    def test_ollama_query_stream_false_wins_over_the_body(self):
        for route in OLLAMA:
            with self.subTest(route=route):
                self.use(route)
                r, worker = self.post(route, query="?stream=false", stream=True,
                                      upstream=self.reply(route))
                self.assertEqual(r.mimetype, "application/json")
                self.assertFalse(worker.call_args.kwargs.get("stream", False))

    def test_json_routes_never_stream(self):
        for route in JSON_ONLY:
            with self.subTest(route=route):
                self.use(route)
                r, worker = self.post(route, stream=True, upstream=self.reply(route))
                self.assertEqual(r.mimetype, "application/json")
                self.assertNotIn("stream", worker.call_args.kwargs)

    def test_loop_detection_cuts_the_stream_with_the_family_terminator(self):
        for route in STREAMING:
            with self.subTest(route=route), \
                    patch.object(llamaman, "_loop_detect_attach", return_value=object()), \
                    patch.object(llamaman, "_loop_detect_feed", return_value=True), \
                    patch.object(llamaman, "_loop_detect_detach"):
                self.use(route)
                gate = self.gate()
                r, _ = self.post(route, stream=True)
                out = r.get_data(as_text=True)
                self.assertIn("output loop detected", out)
                if route in OLLAMA:
                    last = json.loads(out.strip().splitlines()[-1])
                    self.assertEqual(last["done_reason"], "loop_detected")
                elif route in ANTHROPIC:
                    self.assertTrue(out.endswith('event: message_stop\ndata: {"type": "message_stop"}\n\n'))
                    self.assertNotIn("[DONE]", out)
                else:
                    self.assertTrue(out.rstrip().endswith("data: [DONE]"))
                self.assertEqual(gate.active, 0)
                proxy.remove_gate(INST)


class KeptDifferences(_Case):
    """Where the routes still differ, on purpose (#182 kept these)."""

    def test_stream_upstream_http_error_is_a_200_stream(self):
        # A streaming request whose upstream answers 400 gets a 200 response:
        # Ollama with one error line, the OpenAI routes with the upstream body.
        # (The Anthropic route keeps the status: AnthropicMessages.)
        for route in [r for r in STREAMING if r not in ANTHROPIC]:
            with self.subTest(route=route):
                self.use(route)
                up = FakeUpstream(status=400, chunks=[b'{"error":{"message":"too long"}}'],
                                  content_type="application/json")
                r, _ = self.post(route, stream=True, upstream=up)
                self.assertEqual(r.status_code, 200)
                self.assertIn("too long", r.get_data(as_text=True))

    def test_unreachable_upstream_while_streaming(self):
        # Ollama has already answered 200 and sends an error line (Ollama
        # clients read errors from the stream); the OpenAI routes fail before
        # answering, with a 500.
        for route in STREAMING:
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                self.drain.reset_mock()
                r, _ = self.post(route, stream=True,
                                 upstream=Mock(side_effect=requests.ConnectionError("refused")))
                if route in OLLAMA:
                    self.assertEqual(r.status_code, 200)
                    self.assertIn("Error:", r.get_data(as_text=True))
                else:
                    self.assertEqual(r.status_code, 500)
                self.drain.assert_called_once_with(INST)
                self.assertEqual(gate.active, 0)
                proxy.remove_gate(INST)

    def test_generate_keep_alive_zero_is_answered_without_the_model(self):
        self.use("ollama_generate")
        r, worker = self.post("ollama_generate", body={"model": "m", "keep_alive": 0})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["done"])
        self.ensure.assert_not_called()
        worker.assert_not_called()


class AnthropicMessages(_Case):
    """What only the Anthropic routes do (#201)."""

    def test_answer_comes_back_unchanged(self):
        for route in ANTHROPIC:
            with self.subTest(route=route):
                self.use(route)
                r, _ = self.post(route)
                self.assertEqual(r.get_json(), REPLIES[route])

    def test_body_is_forwarded_as_sent(self):
        body = {"model": "m", "max_tokens": 64, "system": "be brief",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                             {"role": "assistant", "content": [
                                 {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]},
                             {"role": "user", "content": [
                                 {"type": "tool_result", "tool_use_id": "t1", "content": "2"}]}],
                "tools": [{"name": "f", "input_schema": {"type": "object"}}],
                "tool_choice": {"type": "auto"}, "stop_sequences": ["END"],
                "temperature": 0.3, "metadata": {"user_id": "u"}}
        for route in ANTHROPIC:
            with self.subTest(route=route):
                self.use(route)
                r, worker = self.post(route, body=body)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(worker.call_args.kwargs["json"], body)

    def test_thinking_and_token_limits_apply_to_messages_only(self):
        with patch.object(llamaman, "apply_anthropic_thinking",
                          side_effect=lambda b, cfg: {**b, "_thinking": True}), \
                patch.object(llamaman, "apply_anthropic_token_limits",
                             side_effect=lambda b, cfg: {**b, "_limits": b.get("_thinking")}):
            for route in ANTHROPIC:
                with self.subTest(route=route):
                    self.use(route)
                    r, worker = self.post(route)
                    sent = worker.call_args.kwargs["json"]
                    applies = route == "anthropic_messages"
                    self.assertEqual(sent.get("_thinking", False), applies)
                    # Token limits after thinking, as on the proxy port.
                    self.assertEqual(sent.get("_limits", False), applies)

    def test_answer_logs_its_text_blocks(self):
        reply = {**MESSAGES_REPLY, "content": [
            {"type": "thinking", "thinking": "hmm", "signature": "s"},
            {"type": "text", "text": "a"},
            {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
            {"type": "text", "text": "b"}]}
        self.use("anthropic_messages")
        self.post("anthropic_messages", upstream=FakeUpstream(payload=reply))
        self.assertEqual(self.handles[0].response["text"], "ab")

    def test_usage_is_logged_in_openai_names_and_the_rate_uses_output_tokens(self):
        reply = {**MESSAGES_REPLY, "usage": {"input_tokens": 1, "cache_read_input_tokens": 4,
                                             "output_tokens": 7}}
        self.use("anthropic_messages")
        with patch.object(llamaman, "update_instance_stats") as stats:
            self.post("anthropic_messages", upstream=FakeUpstream(payload=reply))
        usage = self.handles[0].response["usage"]
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (5, 7))
        self.assertGreater(stats.call_args.kwargs["tokens_per_sec"], 0)

    def test_count_tokens_takes_any_model(self):
        with patch.object(llamaman, "model_decision_type", return_value="yes_no"):
            self.use("anthropic_count_tokens", embedding_model=True)
            r, _ = self.post("anthropic_count_tokens")
        self.assertEqual(r.get_json(), {"input_tokens": 3})

    def test_upstream_error_is_reshaped_with_its_status(self):
        for route in ANTHROPIC:
            with self.subTest(route=route):
                self.use(route)
                up = FakeUpstream(status=400, payload={"error": {
                    "code": 400, "message": "too long", "type": "invalid_request_error"}})
                r, _ = self.post(route, upstream=up)
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.get_json(), {"type": "error", "error": {
                    "type": "invalid_request_error", "message": "too long"}})

    def test_stream_upstream_http_error_keeps_its_status(self):
        # Not a 200 stream as on the OpenAI routes: the Anthropic SDK reads the
        # error from the status before any event.
        self.use("anthropic_messages")
        gate = self.gate()
        up = FakeUpstream(status=400, payload={"error": {"message": "too long"}})
        r, _ = self.post("anthropic_messages", stream=True, upstream=up)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.mimetype, "application/json")
        self.assertEqual(self.error_message("anthropic_messages", r), "too long")
        self.assertTrue(up.closed)
        self.assertEqual(gate.active, 0)
        self.assertEqual(self.handles[-1].error[0], 400)
        proxy.remove_gate(INST)

    def test_stream_is_relayed_as_it_came(self):
        self.use("anthropic_messages")
        r, _ = self.post("anthropic_messages", stream=True)
        self.assertEqual(r.get_data(), b"".join(SSE_MESSAGES))
        self.assertEqual(self.handles[0].response["text"], "ok")


class ChangedByUnifying(_Case):
    """What #182 made the same on every route. Each test says what it did
    before."""

    def test_upstream_http_error_is_passed_on_with_its_status(self):
        # Before: the Ollama routes answered 500 when llama-server refused a
        # request (e.g. a prompt too long for the context).
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                up = FakeUpstream(status=400, payload={"error": {"message": "too long"}})
                r, _ = self.post(route, upstream=up)
                self.assertEqual(r.status_code, 400)
                self.assertEqual(self.error_message(route, r), "too long")
                self.assertEqual(gate.active, 0)
                proxy.remove_gate(INST)

    def test_unreachable_upstream_on_json_routes_drains_and_stays_502(self):
        # Before: embeddings and rerank didn't drain, so requests queued on a
        # dead worker waited there instead of moving to a peer that has the
        # model. The status stays 502 (500 on the generation routes).
        for route in JSON_ONLY:
            with self.subTest(route=route):
                self.use(route)
                gate = self.gate()
                self.drain.reset_mock()
                r, _ = self.post(route, upstream=Mock(side_effect=requests.ConnectionError("refused")))
                self.assertEqual(r.status_code, 502)
                self.drain.assert_called_once_with(INST)
                self.assertEqual(gate.active, 0)
                self.assertEqual(self.handles[-1].error[0], 502)
                proxy.remove_gate(INST)

    def test_non_json_upstream_answer_is_passed_on(self):
        # Before: only embeddings and rerank passed it on; the others answered 500.
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                r, _ = self.post(route, upstream=FakeUpstream(status=404, text="Not Found"))
                self.assertEqual(r.status_code, 404)
                self.assertEqual(self.error_message(route, r), "Not Found")
                self.assertEqual(self.handles[-1].error[0], 404)
            with self.subTest(route=route, status=200):
                self.use(route)
                r, _ = self.post(route, upstream=FakeUpstream(status=200, text="<html>"))
                self.assertEqual(r.status_code, 502)

    def test_every_request_that_reached_the_model_is_counted(self):
        # Before: embeddings, rerank and System One weren't counted, nor an
        # Ollama stream that produced no tokens.
        for route in ROUTES:
            with self.subTest(route=route):
                self.use(route)
                self.post(route)
                self.assertEqual(self.total_requests(), 1)
        for route in STREAMING:
            with self.subTest(route=route, stream=True):
                self.use(route)
                self.post(route, stream=True)
                self.assertEqual(self.total_requests(), 1)
        for route in OLLAMA:
            with self.subTest(route=route, stream="empty"):
                self.use(route)
                self.post(route, stream=True,
                          upstream=FakeUpstream(chunks=[b"data: [DONE]\n\n"], content_type="text/event-stream"))
                self.assertEqual(self.total_requests(), 1)

    def test_load_time_is_recorded_on_every_route(self):
        # Before: not when an embeddings or rerank request was what woke the model.
        for route in ROUTES:
            with self.subTest(route=route), \
                    patch.object(llamaman, "_wait_for_model_ready", return_value=True):
                self.use(route)
                self.inst.update(status="starting", started_at=1.0)
                self.post(route)
                self.assertIn("model_load_time_s", instances[INST].get("stats") or {})

    def test_model_null_or_a_non_object_body_is_a_400(self):
        # Before: the Ollama and OpenAI chat routes crashed with a 500 on both,
        # and the completion routes on a JSON list.
        for route in ROUTES:
            with self.subTest(route=route, body="model null"):
                self.use(route)
                r, _ = self.post(route, body={"model": None})
                self.assertEqual(r.status_code, 400)
                self.assertEqual(self.error_message(route, r), "model is required")
            with self.subTest(route=route, body="model not a string"):
                r, _ = self.post(route, body={"model": 5})
                self.assertEqual(r.status_code, 400)
            with self.subTest(route=route, body="list"):
                with patch.object(llamaman, "request_local_worker", Mock()):
                    r = self.app.test_client().post(ROUTES[route]["path"], json=[1, 2])
                self.assertEqual(r.status_code, 400)

    def test_bad_pdf_is_refused_before_waiting_for_the_model(self):
        # Before: the Ollama routes waited for the model to load first.
        ollama_bad = base64.b64encode(b"%PDF-1.4\nthis is not a pdf\n%%EOF\n").decode()
        bad = "data:application/pdf;base64," + ollama_bad
        cases = {
            "ollama_chat": {"model": "m", "stream": False,
                            "messages": [{"role": "user", "content": "x", "images": [ollama_bad]}]},
            "openai_chat": {"model": "m", "messages": [{"role": "user", "content": [
                {"type": "file", "file": {"file_data": bad, "filename": "a.pdf"}}]}]},
        }
        for route, body in cases.items():
            with self.subTest(route=route), \
                    patch.object(llamaman, "_wait_for_model_ready", return_value=True) as wait:
                self.use(route, pdf_input_enabled=True)
                self.inst["status"] = "starting"
                r, worker = self.post(route, body=body)
                self.assertEqual(r.status_code, 400)
                self.assertIn("PDF", self.error_message(route, r))
                worker.assert_not_called()
                wait.assert_not_called()


if __name__ == "__main__":
    unittest.main()
