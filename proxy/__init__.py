# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import errno
import io
import json
import threading
import time

from werkzeug.serving import make_server
from werkzeug.wrappers import Request as WerkzeugRequest

from config import logger
from core import runtime_settings as rs
from core.helpers import iter_response_chunks, model_name_from_path, request_local_worker
from core.loop_detect import (
    AnthropicStreamTracker as _LoopDetectAnthropicTracker,
    SSETextExtractor as _LoopDetectSSEExtractor,
    attach as _loop_detect_attach,
    detach as _loop_detect_detach,
    feed as _loop_detect_feed,
    make_anthropic_sse_terminator as _loop_detect_anthropic_terminator,
    make_openai_sse_terminator as _loop_detect_openai_terminator,
)
from core.proxy_sampling import (
    ANTHROPIC_SAMPLING_PATHS, PROXY_SAMPLING_PATHS,
    apply_anthropic_sampling_overrides, apply_proxy_sampling_overrides,
)
from core.thinking import THINKING_PATHS, apply_thinking_for_path
from core.token_limits import TOKEN_LIMITS_PATHS, apply_token_limits_for_path
from core.request_log import record_request, SSEAccumulator
from core.state import instances, instances_lock


# ---------------------------------------------------------------------------
# Per-instance request gate (concurrency limiter)
# ---------------------------------------------------------------------------

_instance_gates: dict[str, "RequestGate"] = {}
_shared_queue_gates: dict[str, "RequestGate"] = {}  # model_path -> gate
_instance_gate_configs: dict[str, dict] = {}
_gates_lock = threading.Lock()


class RequestGate:
    """Concurrency limiter with a bounded waiting queue.

    - max_concurrent: how many requests may be in-flight at once.
    - max_queue_depth: how many additional requests may wait.
    Requests beyond the queue depth are rejected immediately (429).
    """

    def __init__(self, max_concurrent: int, max_queue_depth: int = 200):
        self.max_concurrent = max_concurrent
        self.max_queue_depth = max_queue_depth
        self._waiting = 0
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._closed = False
        self._draining = False
        self.active = 0
        self.queued = 0

    def acquire(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            # A draining gate (worker died) will never grant a local slot. With no
            # peer-migration path here (this is the non-cluster / max-hops path),
            # the only honest answer is "no slot" -> the caller 429s.
            if self._closed or self._draining:
                return False
            if self._waiting >= self.max_queue_depth:
                return False
            self._waiting += 1
            try:
                while not self._closed and not self._draining and self.active >= self.max_concurrent:
                    self.queued = self._waiting
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._condition.wait(timeout=remaining)

                if self._closed or self._draining:
                    return False

                self.active += 1
                return True
            finally:
                self._waiting -= 1
                self.queued = self._waiting

    def acquire_or_overflow(self, timeout: float, poll: float, find_target, do_forward):
        """Acquire a local slot, or migrate the request to a peer.

        The request stays counted in `queued` for its ENTIRE wait - including
        while find_target() searches for a free peer - so the metric never
        flickers to 0 just because a poll cycle happens to be mid-search.

        Each `poll` seconds without a local slot, find_target() runs without the
        lock (it may do network I/O) to look for a peer with capacity. Only when
        it returns one do we stop counting this request as queued (it's leaving
        the queue) and hand it to do_forward(), which performs the actual -
        possibly long, possibly blocking - forward. A request being served on a
        peer must not also show as queued here, so the uncount happens right
        before do_forward(), never before the search.

        Returns one of:
            ("acquired", None)        - got a local slot; caller serves and release()s
            ("overflow", value)       - migrated; relay do_forward()'s `value`
            ("rejected", reason)      - reason is one of: "closed", "queue_full",
                                        "deadline". Callers map: queue_full -> 429,
                                        deadline -> 504 (we waited and gave up),
                                        closed -> 503.

        Draining (the worker died): no local slot will ever come, so we skip the
        local-slot wait and go straight to find_target() each poll - pushing the
        dead worker's queued requests out to peers instead of rejecting them.
        """
        deadline = time.monotonic() + timeout
        admitted = False   # passed the queue-depth admission check (once)
        counted = False    # currently contributing to _waiting / queued
        try:
            while True:
                draining = False
                with self._condition:
                    if self._closed:
                        return ("rejected", "closed")
                    if not admitted:
                        if self._waiting >= self.max_queue_depth:
                            return ("rejected", "queue_full")
                        admitted = True
                    if not counted:
                        self._waiting += 1
                        counted = True
                        self.queued = self._waiting
                    if not self._draining:
                        slice_end = time.monotonic() + poll
                        while not self._closed and not self._draining and self.active >= self.max_concurrent:
                            remaining = min(slice_end, deadline) - time.monotonic()
                            if remaining <= 0:
                                break
                            self._condition.wait(timeout=remaining)
                        if self._closed:
                            return ("rejected", "closed")
                        if not self._draining and self.active < self.max_concurrent:
                            self.active += 1
                            return ("acquired", None)
                    draining = self._draining
                # Lock released. We stay COUNTED as queued while searching - the
                # request is still waiting here, so the metric stays honest.
                if time.monotonic() >= deadline:
                    return ("rejected", "deadline")
                target = find_target()
                if target is not None:
                    # Committing to a peer: uncount BEFORE the (possibly blocking)
                    # forward - the request is leaving this queue to be served away.
                    with self._condition:
                        self._waiting -= 1
                        self.queued = self._waiting
                        counted = False
                    result = do_forward(target)
                    if result is not None:
                        return ("overflow", result)
                    # Forward failed; fall through, re-count at the top, keep waiting.
                if draining:
                    # Worker dead - no local slot will ever come. Pace the
                    # search/forward retries so the deadline governs giving up
                    # (covers both "no peer yet" and "peer was full, 429'd").
                    time.sleep(poll)
        finally:
            if counted:
                with self._condition:
                    self._waiting -= 1
                    self.queued = self._waiting

    def release(self):
        with self._condition:
            self.active = max(0, self.active - 1)
            self._condition.notify()

    def cancel(self):
        """Wake queued waiters and prevent new acquires on this gate."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def drain(self):
        """The worker died: stop granting local slots and let queued requests
        migrate to peers (via on_overflow) instead of rejecting them. Distinct
        from cancel(), which hard-rejects. Wakes every waiter so they stop
        waiting on a slot that will never come and try a peer immediately."""
        with self._condition:
            self._draining = True
            self._condition.notify_all()


# ---------------------------------------------------------------------------
# In-flight requests per instance, for every instance - not only those with a
# concurrency gate (max_concurrent > 0). The UI shows an instance as busy while
# this is above zero.
# ---------------------------------------------------------------------------
_inflight: dict[str, int] = {}
_inflight_lock = threading.Lock()


class InflightSlot:
    """Counts one request as in flight on `inst_id` until release(), then
    releases the wrapped gate slot (if any). Request paths keep their existing
    `if gate: gate.release()` handling: the slot is always truthy, and
    release() is idempotent."""

    def __init__(self, inst_id: str, gate: "RequestGate | None"):
        self._inst_id = inst_id
        self._gate = gate
        self._released = False
        with _inflight_lock:
            _inflight[inst_id] = _inflight.get(inst_id, 0) + 1

    def release(self):
        if self._released:
            return
        self._released = True
        with _inflight_lock:
            n = _inflight.get(self._inst_id, 0) - 1
            if n > 0:
                _inflight[self._inst_id] = n
            else:
                _inflight.pop(self._inst_id, None)
        # The idle timeout counts from when the last request ended, not when it
        # started, or a long generation would be put to sleep as soon as it ends.
        with instances_lock:
            inst = instances.get(self._inst_id)
            if inst is not None:
                inst["_last_request_at"] = time.time()
        if self._gate is not None:
            self._gate.release()


def track_inflight(inst_id: str, gate: "RequestGate | None") -> InflightSlot:
    """Call once the request holds its gate slot (or has no gate)."""
    return InflightSlot(inst_id, gate)


def inflight_count(inst_id: str) -> int:
    with _inflight_lock:
        return _inflight.get(inst_id, 0)


def get_gate(inst_id: str) -> "RequestGate | None":
    with _gates_lock:
        return _instance_gates.get(inst_id)


def create_gate(inst_id: str, max_concurrent: int, max_queue_depth: int,
                model_path: str | None = None, share_queue: bool = False):
    if max_concurrent <= 0:
        return
    with _gates_lock:
        if share_queue and model_path:
            if model_path in _shared_queue_gates:
                gate = _shared_queue_gates[model_path]
            else:
                gate = RequestGate(max_concurrent, max_queue_depth)
                _shared_queue_gates[model_path] = gate
            _instance_gates[inst_id] = gate
        else:
            gate = RequestGate(max_concurrent, max_queue_depth)
            _instance_gates[inst_id] = gate
        _instance_gate_configs[inst_id] = {
            "max_concurrent": max_concurrent,
            "max_queue_depth": max_queue_depth,
            "model_path": model_path,
            "share_queue": share_queue,
        }


def remove_gate(inst_id: str):
    with _gates_lock:
        gate = _instance_gates.pop(inst_id, None)
        _instance_gate_configs.pop(inst_id, None)
        if gate is None:
            return
        still_used = any(other_gate is gate for other_gate in _instance_gates.values())
        if not still_used:
            stale_models = [
                model_path for model_path, shared_gate in _shared_queue_gates.items()
                if shared_gate is gate
            ]
            for model_path in stale_models:
                _shared_queue_gates.pop(model_path, None)
            gate.cancel()


def refresh_gate(inst_id: str):
    """Replace a gate with a fresh object after a stop/crash so stale queued
    state does not leak into the next launch on that instance/model."""
    with _gates_lock:
        gate = _instance_gates.get(inst_id)
        config = _instance_gate_configs.get(inst_id)
        if gate is None or not config:
            return

        related_ids = [iid for iid, other_gate in _instance_gates.items() if other_gate is gate]
        active_peer_exists = False
        with instances_lock:
            for iid in related_ids:
                if iid == inst_id:
                    continue
                peer = instances.get(iid)
                if peer and peer.get("status") not in ("stopped", "sleeping"):
                    active_peer_exists = True
                    break
        if active_peer_exists:
            return

        fresh_gate = RequestGate(
            config["max_concurrent"],
            config["max_queue_depth"],
        )
        for iid in related_ids:
            _instance_gates[iid] = fresh_gate

        if config.get("share_queue") and config.get("model_path"):
            _shared_queue_gates[config["model_path"]] = fresh_gate

        gate.cancel()


def drain_gate(inst_id: str):
    """A worker died: put its gate into drain mode so QUEUED requests migrate to
    peers (work-stealing) instead of being rejected, then detach it so the next
    launch builds a fresh gate.

    Unlike refresh_gate (which cancel()s the old gate, rejecting its waiters),
    this lets the parked requests find a free peer first. The draining waiters
    keep their own reference to the gate until they migrate out, so detaching it
    from the registry here is safe. No-op if a sibling local instance still
    shares the gate - it can keep serving the queue itself."""
    with _gates_lock:
        gate = _instance_gates.get(inst_id)
        config = _instance_gate_configs.get(inst_id)
        if gate is None:
            return

        related_ids = [iid for iid, other_gate in _instance_gates.items() if other_gate is gate]
        with instances_lock:
            for iid in related_ids:
                if iid == inst_id:
                    continue
                sibling = instances.get(iid)
                if sibling and sibling.get("status") not in ("stopped", "sleeping"):
                    return  # a live sibling shares this gate and can still serve

        gate.drain()
        # A relaunch of a share_queue model would otherwise reuse this drained
        # gate via _shared_queue_gates; drop it so create_gate() builds fresh.
        if config and config.get("share_queue") and config.get("model_path"):
            if _shared_queue_gates.get(config["model_path"]) is gate:
                _shared_queue_gates.pop(config["model_path"], None)
        for iid in related_ids:
            _instance_gates.pop(iid, None)


# ---------------------------------------------------------------------------
# Idle proxy servers: { inst_id: { server, thread, proxy_port, internal_port } }
# ---------------------------------------------------------------------------

idle_proxies: dict[str, dict] = {}
idle_proxies_lock = threading.Lock()

_GATED_PATHS = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/embeddings",
    "/completion", "/chat/completions",
    # Anthropic Messages, OpenAI Responses, and decision models (System One)
    "/v1/messages", "/v1/responses", "/v1/systemone",
    # Rerank (llama-server --reranking registers all three)
    "/v1/rerank", "/v1/reranking", "/rerank",
})


def _is_inference_request(environ: dict) -> bool:
    method = environ.get("REQUEST_METHOD", "GET").upper()
    if method != "POST":
        return False
    path = environ.get("PATH_INFO", "")
    return path in _GATED_PATHS


def _apply_proxy_sampling_request_overrides(req_data: bytes, path: str, config: dict | None) -> bytes:
    if (path not in PROXY_SAMPLING_PATHS and path not in THINKING_PATHS
            and path not in TOKEN_LIMITS_PATHS):
        return req_data

    try:
        body = json.loads(req_data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return req_data
    if not isinstance(body, dict):
        return req_data

    updated_body = body
    if path in PROXY_SAMPLING_PATHS:
        updated_body = apply_proxy_sampling_overrides(updated_body, config)
    elif path in ANTHROPIC_SAMPLING_PATHS:
        updated_body = apply_anthropic_sampling_overrides(updated_body, config)
    updated_body = apply_thinking_for_path(updated_body, path, config)
    # After the thinking pass on purpose: token_limits reads "did the client
    # choose" off this body, which is safe because thinking only writes
    # effort/template keys, never a budget or max-tokens key.
    updated_body = apply_token_limits_for_path(updated_body, path, config)
    if updated_body == body:
        return req_data
    return json.dumps(updated_body).encode("utf-8")


def _apply_upstream_model_name(req_data: bytes, inst: dict | None) -> bytes:
    """Rename the request's model to the one the instance's server requires
    (Strata), or return the bytes untouched (#165)."""
    if not inst or not req_data:
        return req_data
    from core.engines import get_engine, upstream_body
    if not get_engine(inst.get("config"), inst.get("model_path")).upstream_model_name(inst.get("model_path")):
        return req_data
    try:
        body = json.loads(req_data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return req_data
    if not isinstance(body, dict) or "model" not in body:
        return req_data
    updated = upstream_body(body, inst)
    return req_data if updated is body else json.dumps(updated).encode("utf-8")


def _check_proxy_auth(environ, start_response):
    """Enforce API key auth on proxy ports when require_auth is enabled. The
    key comes in `Authorization: Bearer` or, from the Anthropic SDK, `x-api-key`.

    Returns the 401 body to send if the request is blocked (its status already
    started), or None if the request is allowed to proceed.
    """
    from api.auth import auth_error_payload, is_require_auth_enabled, verify_client_token

    if not is_require_auth_enabled():
        return None

    error = verify_client_token({
        "Authorization": environ.get("HTTP_AUTHORIZATION", ""),
        "x-api-key": environ.get("HTTP_X_API_KEY", ""),
    })
    if not error:
        return None

    start_response("401 Unauthorized",
                   [("Content-Type", "application/json")])
    payload = auth_error_payload(environ.get("PATH_INFO", ""), error,
                                 environ.get("HTTP_ANTHROPIC_VERSION", ""))
    return [json.dumps(payload).encode()]


def _peek_inference_body(environ: dict) -> dict | None:
    """Parse the request body for inference endpoints, rewinding wsgi.input
    so the downstream proxy read still sees the bytes. Returns None for
    non-inference or unparseable requests.
    """
    if environ.get("REQUEST_METHOD", "GET").upper() != "POST":
        return None
    path = environ.get("PATH_INFO", "")
    if path not in _GATED_PATHS:
        return None
    try:
        content_length = int(environ.get("CONTENT_LENGTH") or 0)
        body = environ["wsgi.input"].read(content_length)
        environ["wsgi.input"] = io.BytesIO(body)
        return json.loads(body.decode("utf-8"))
    except Exception:
        return None


def _extract_model_from_request(environ: dict) -> str | None:
    data = _peek_inference_body(environ)
    if not data:
        return None
    model = data.get("model") if isinstance(data, dict) else None
    if isinstance(model, str):
        return model.strip() or None
    return None


def _model_matches(inst_model_path: str, requested_model: str) -> bool:
    """Check if a requested model name matches an instance's model path."""
    inst_model = model_name_from_path(inst_model_path)
    # A client that read the model id off /api/tags may be sending the pretty
    # name, so translate it to the file stem before the filename rules below.
    from core.model_alias import canonical_name
    req_model = canonical_name(requested_model).split(":")[0].lower()
    if req_model == inst_model or req_model in inst_model:
        return True
    # A virtual model (e.g. Strata) also answers to the name its engine
    # reports in its own /v1/models. Empty for GGUF files.
    from core.engines import get_engine
    return req_model in get_engine(None, inst_model_path).served_model_names(inst_model_path)


def _find_sleeping_instance_for_port(model_name: str, proxy_port: int) -> str | None:
    """Find a sleeping instance on this port whose model matches the request."""
    with instances_lock:
        for iid, inst in instances.items():
            if inst["status"] != "sleeping":
                continue
            if inst["port"] != proxy_port:
                continue
            if _model_matches(inst["model_path"], model_name):
                return iid
    return None


def make_proxy_app(inst_id: str, internal_port: int, proxy_port: int):
    """Create a WSGI app that proxies requests to the llama-server,
    waking it from sleep if necessary."""
    def proxy_app(environ, start_response):
        # Lazy import to break circular dependency
        from api.instances import relaunch_inactive_instance

        # Auth check - blocks the request if token is missing/invalid
        refused = _check_proxy_auth(environ, start_response)
        if refused:
            return refused

        # Parse body once for inference endpoints; used for both model
        # extraction and (optionally) the recording pipeline.
        parsed_body = _peek_inference_body(environ)
        if isinstance(parsed_body, dict):
            _m = parsed_body.get("model")
            requested_model = _m.strip() if isinstance(_m, str) and _m.strip() else None
        else:
            requested_model = None

        with instances_lock:
            inst = instances.get(inst_id)
            if inst:
                inst["_last_request_at"] = time.time()
                stats = inst.setdefault("stats", {})
                stats["total_requests"] = stats.get("total_requests", 0) + 1

        with instances_lock:
            inst = instances.get(inst_id)
            status = inst["status"] if inst else None

        wake_id = inst_id

        if status == "stopping":
            # Async stop is in flight - the docker SIGTERM grace is running in a
            # background thread and the container will be gone shortly. Don't
            # wake, don't proxy: report the honest transient state so callers can
            # retry against whatever comes next (a peer, or the same instance
            # after it lands in "stopped" and gets restarted).
            start_response("503 Service Unavailable",
                           [("Content-Type", "application/json")])
            return [json.dumps({"error": "instance is stopping"}).encode()]

        if status in ("sleeping", "stopped"):
            # If the request specifies a model, verify it matches before waking
            if requested_model and inst:
                if not _model_matches(inst["model_path"], requested_model):
                    start_response("404 Not Found",
                                   [("Content-Type", "application/json")])
                    return [json.dumps({"error": f"model '{requested_model}' is not loaded on this port"}).encode()]
            if not relaunch_inactive_instance(wake_id):
                from api.instances import wake_failed_message
                start_response("503 Service Unavailable",
                               [("Content-Type", "application/json")])
                return [json.dumps({"error": wake_failed_message(wake_id)}).encode()]
        elif status is None:
            # Instance record gone - try to find a sleeping instance by model + port
            if requested_model:
                found_id = _find_sleeping_instance_for_port(requested_model, proxy_port)
                if found_id:
                    wake_id = found_id
                    if not relaunch_inactive_instance(wake_id):
                        from api.instances import wake_failed_message
                        start_response("503 Service Unavailable",
                                       [("Content-Type", "application/json")])
                        return [json.dumps({"error": wake_failed_message(wake_id)}).encode()]
                else:
                    start_response("503 Service Unavailable",
                                   [("Content-Type", "application/json")])
                    return [json.dumps({"error": "no matching sleeping model found on this port"}).encode()]
            else:
                start_response("503 Service Unavailable",
                               [("Content-Type", "application/json")])
                return [json.dumps({"error": "instance no longer exists"}).encode()]
        elif status == "starting":
            from api.instances import wait_for_healthy
            from core.engines import load_timeout_for
            with instances_lock:
                _inst = instances.get(inst_id)
                _host = _inst.get("_server_host", "localhost") if _inst else "localhost"
                _port = (_inst.get("_server_port") or _inst.get("_internal_port") or internal_port) if _inst else internal_port
                _timeout = load_timeout_for(dict(_inst) if _inst else None)
            if not wait_for_healthy(_host, _port, timeout=_timeout):
                start_response("503 Service Unavailable",
                               [("Content-Type", "application/json")])
                return [json.dumps({"error": "model is loading but did not become healthy in time"}).encode()]

        # Resolve the effective instance and port (may differ if wake_id changed)
        effective_id = wake_id
        with instances_lock:
            effective_inst = instances.get(effective_id)
            if effective_inst:
                effective_host = effective_inst.get("_server_host", "localhost")
                effective_port = (effective_inst.get("_server_port")
                                  or effective_inst.get("_internal_port")
                                  or internal_port)
            else:
                effective_host = "localhost"
                effective_port = internal_port

        # Validate model name for all statuses (sleeping already validated above,
        # but healthy/starting instances need the same check for consistency)
        if requested_model and effective_inst:
            if not _model_matches(effective_inst["model_path"], requested_model):
                start_response("404 Not Found",
                               [("Content-Type", "application/json")])
                return [json.dumps({"error": f"model '{requested_model}' is not loaded on this port"}).encode()]

        gate = get_gate(effective_id) if _is_inference_request(environ) else None
        if gate:
            if not gate.acquire(timeout=rs.request_timeout()):
                start_response("429 Too Many Requests",
                               [("Content-Type", "application/json")])
                return [json.dumps({"error": "request queue full"}).encode()]
        if _is_inference_request(environ):
            gate = track_inflight(effective_id, gate)

        handle = record_request(
            parsed_body if isinstance(parsed_body, dict) else None,
            endpoint="proxy",
            path=environ.get("PATH_INFO", ""),
            inst_id=effective_id,
            model=requested_model or "",
        ) if _is_inference_request(environ) else None

        try:
            req = WerkzeugRequest(environ)
            target = f"http://{effective_host}:{effective_port}{req.path}"
            if req.query_string:
                target += f"?{req.query_string.decode()}"

            headers = {
                k: v for k, v in req.headers
                if k.lower() not in ("host", "content-length")
            }

            req_data = req.get_data()
            req_data = _apply_proxy_sampling_request_overrides(
                req_data,
                req.path,
                effective_inst.get("config", {}) if effective_inst else {},
            )
            req_data = _apply_upstream_model_name(req_data, effective_inst)
            try:
                resp = request_local_worker(
                    target,
                    method=req.method,
                    data=req_data,
                    headers=headers,
                    stream=True,
                )
            except Exception as e:
                if gate:
                    gate.release()
                    gate = None  # prevent double-release in except block
                if handle:
                    handle.set_error(502, str(e))
                    handle.finalize()
                start_response("502 Bad Gateway",
                               [("Content-Type", "application/json")])
                return [json.dumps({"error": str(e)}).encode()]

            resp_headers = [
                (k, v) for k, v in resp.headers.items()
                if k.lower() not in ("transfer-encoding", "connection")
            ]
            start_response(f"{resp.status_code} {resp.reason}", resp_headers)

            content_type = (resp.headers.get("Content-Type") or "").lower()
            is_sse = "text/event-stream" in content_type

            # Attach a loop-detection buffer if the preset opted in AND this
            # is an SSE (streaming) response - non-streaming replies produce
            # one JSON blob, so there's nothing to interrupt mid-generation.
            # attach() returns None when the feature is off; downstream calls
            # short-circuit on None so the hot path is unchanged for the
            # common case.
            #
            # SEPARATE from SSEAccumulator (which feeds request_log) - kept
            # separate so a detector bug can't corrupt the request log and
            # vice-versa. Both parse the same SSE bytes; the cost is small
            # (each does its own line-buffering) and the isolation is worth
            # more than the perf.
            loop_buf = None
            loop_extractor = None
            loop_client_is_openai = False
            loop_tracker = None
            if is_sse:
                inst_config = effective_inst.get("config", {}) if effective_inst else {}
                loop_buf = _loop_detect_attach(effective_id, inst_config)
                if loop_buf is not None:
                    loop_extractor = _LoopDetectSSEExtractor()
                    # The path here is the DOWNSTREAM request path (what the
                    # client sent). OpenAI vs llama.cpp-native decides the
                    # shape of the synthetic terminator we emit on detection.
                    _p = req.path
                    loop_client_is_openai = (
                        "/v1/chat/completions" in _p
                        or "/v1/completions" in _p
                    )
                    # An Anthropic stream is ended in its own events, so
                    # follow its blocks (#201).
                    if _p == "/v1/messages":
                        loop_tracker = _LoopDetectAnthropicTracker()

            def _relay_and_close():
                acc = SSEAccumulator() if (handle and is_sse) else None
                # Non-SSE capture: buffer up to a cap so we don't bloat memory
                # on large/binary responses. 256KB is enough for a typical
                # non-streaming chat/embeddings reply.
                buf: bytearray | None = bytearray() if (handle and not is_sse) else None
                BUF_CAP = 256 * 1024
                try:
                    for chunk in iter_response_chunks(resp):
                        if acc is not None:
                            if acc.feed(chunk):
                                handle.mark_first_token()
                        elif buf is not None and len(buf) < BUF_CAP:
                            buf.extend(chunk[: BUF_CAP - len(buf)])
                        yield chunk
                        # Loop-detection fork: feed text extracted from this
                        # chunk into the rolling buffer. On detection, emit a
                        # synthetic terminator and break - the finally: block
                        # closes the upstream socket, which stops llama-server's
                        # generation. All wrapped in try/except so a scan bug
                        # can never break the stream.
                        if loop_buf is not None and loop_extractor is not None and chunk:
                            try:
                                if loop_tracker is not None:
                                    loop_tracker.feed(chunk)
                                new_text = loop_extractor.extract(chunk)
                                if new_text and _loop_detect_feed(loop_buf, new_text):
                                    # Detected. Synthesize terminator and stop
                                    # relaying.
                                    if loop_tracker is not None:
                                        try:
                                            yield _loop_detect_anthropic_terminator(loop_tracker)
                                        except Exception as e:
                                            logger.warning(
                                                "loop_detect: anthropic terminator emit failed: %s", e,
                                            )
                                    elif loop_client_is_openai:
                                        try:
                                            model_name_hint = (
                                                effective_inst.get("model_name", "")
                                                if effective_inst else ""
                                            )
                                            yield _loop_detect_openai_terminator(model_name_hint)
                                        except Exception as e:
                                            logger.warning(
                                                "loop_detect: openai terminator emit failed: %s", e,
                                            )
                                    # For llama.cpp-native /completion SSE we
                                    # can't synthesize a strictly conformant
                                    # terminator - the format varies. Closing
                                    # the connection is enough; the client sees
                                    # a truncated stream, which is honest.
                                    break
                            except Exception as e:
                                logger.warning("loop_detect: fork failed: %s", e)
                finally:
                    resp.close()
                    _loop_detect_detach(loop_buf)
                    if gate:
                        gate.release()
                    if handle:
                        text = ""
                        usage = None
                        if acc is not None:
                            text, usage = acc.finish()
                        elif buf is not None:
                            try:
                                text = bytes(buf).decode("utf-8")
                            except UnicodeDecodeError:
                                text = f"<binary {len(buf)}B>"
                            # Best-effort usage extraction from JSON responses
                            try:
                                parsed = json.loads(text) if text else None
                                if isinstance(parsed, dict):
                                    u = parsed.get("usage")
                                    if isinstance(u, dict):
                                        usage = u
                            except (json.JSONDecodeError, ValueError):
                                pass
                        handle.set_response(text=text, usage=usage,
                                            status_code=resp.status_code)
                        handle.finalize(streamed=is_sse)
            return _relay_and_close()
        except Exception as e:
            if gate:
                gate.release()
            if handle:
                handle.set_error(500, str(e))
                handle.finalize()
            raise

    return proxy_app


def start_idle_proxy(inst_id: str, proxy_port: int, internal_port: int):
    proxy_app = make_proxy_app(inst_id, internal_port, proxy_port)
    try:
        server = make_server("0.0.0.0", proxy_port, proxy_app, threaded=True)
    except SystemExit as e:
        # werkzeug's make_server calls sys.exit(1) when the bind fails instead
        # of letting the OSError through. A SystemExit would sail past every
        # `except Exception` in the callers (and kill a gunicorn worker
        # outright); make it the ordinary OSError the launch/restart paths
        # already clean up after. The real errno is lost by werkzeug, so this
        # reports every bind failure as EADDRINUSE (issue #179).
        raise OSError(errno.EADDRINUSE, f"Port {proxy_port} is already in use") from e
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    with idle_proxies_lock:
        idle_proxies[inst_id] = {
            "server": server,
            "thread": thread,
            "proxy_port": proxy_port,
            "internal_port": internal_port,
        }
    logger.info("Idle proxy: port %d -> internal %d (instance %s)",
                proxy_port, internal_port, inst_id)


def stop_idle_proxy(inst_id: str):
    with idle_proxies_lock:
        proxy = idle_proxies.pop(inst_id, None)
    if proxy:
        try:
            # Phase-timed (LLAMAMAN_PERF_LOG=1) to settle whether shutdown()
            # ever blocks meaningfully on in-flight streams. werkzeug's
            # BaseServer.shutdown() signals the serve_forever loop and joins
            # only that loop thread (bounded by poll_interval), not the daemon
            # handler threads serving open streams — so this is expected to be
            # sub-second. Measure rather than assume.
            from core.perf import phase
            with phase("proxy.stop_idle_proxy.shutdown", inst=inst_id[:12]):
                proxy["server"].shutdown()
                # shutdown() only stops the accept loop and joins its thread;
                # the listening socket is closed by serve_forever's finally
                # block, on the serve thread, after shutdown() has already
                # returned. Close it here so a same-port re-claim by another
                # start can't race the departing listener (issue #179).
                proxy["server"].server_close()
        except Exception:
            pass
        logger.info("Idle proxy stopped for instance %s", inst_id)


def cleanup_orphan_idle_proxies(valid_instance_ids: set[str]) -> int:
    """Stop proxy listeners whose instance records no longer exist.

    `valid_instance_ids` is a snapshot taken earlier; a start that claimed
    between the snapshot and here would otherwise lose its brand-new listener,
    so each candidate is re-checked against the live records first (#179)."""
    with idle_proxies_lock:
        stale_ids = [inst_id for inst_id in idle_proxies if inst_id not in valid_instance_ids]

    stopped = 0
    for inst_id in stale_ids:
        with instances_lock:
            if inst_id in instances:
                continue
        stop_idle_proxy(inst_id)
        stopped += 1

    return stopped
