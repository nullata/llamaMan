# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import base64
import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Callable

import requests as http_requests
from flask import Blueprint, Response, jsonify, request
from werkzeug.formparser import FormDataParser

from config import (
    MODELS_DIR,
    VERSION,
    logger,
)
from core import runtime_settings as rs
from core.api_errors import error_payload
from core.helpers import (
    excluded_from_max_models,
    iter_response_chunks, iter_response_lines,
    is_container_running, is_later_split_part,
    model_name_from_path, model_names_from_path,
    request_local_worker,
)
from core.loop_detect import (
    AnthropicStreamTracker as _LoopDetectAnthropicTracker,
    SSETextExtractor as _LoopDetectSSEExtractor,
    attach as _loop_detect_attach,
    detach as _loop_detect_detach,
    feed as _loop_detect_feed,
    make_ollama_terminator as _loop_detect_ollama_terminator,
    make_anthropic_sse_terminator as _loop_detect_anthropic_terminator,
    make_openai_sse_terminator as _loop_detect_openai_terminator,
)
from core.engines import load_timeout_for, upstream_body
from core.proxy_sampling import apply_anthropic_sampling_overrides, apply_proxy_sampling_overrides
from core.thinking import apply_anthropic_thinking, apply_openai_thinking, ollama_think_to_openai
from core.token_limits import (
    apply_anthropic_token_limits, apply_completions_token_limits, apply_openai_chat_token_limits,
)
from core.request_log import record_request, finalize_async, normalize_usage, SSEAccumulator
from api.models import (
    cached_library,
    detect_quant,
    discover_models,
    estimate_model_vram,
    format_param_count,
    get_cached_gguf_metadata,
    model_decision_type,
)
from storage import get_storage
from core.state import instances, instances_lock, update_instance_stats, _claim_is_pending
from proxy import get_gate, track_inflight

bp = Blueprint("llamaman", __name__)

# Serialize model launch/evict so one request can't evict a model that
# another request is currently launching or waiting on.
_llamaman_lock = threading.Lock()


class _StartLock:
    """_llamaman_lock, held from `with` until release() or the end of the
    block, whichever comes first.

    The one rule for a start (#182): the lock covers the decision - what is
    running, what to evict, what to start - and the claim of what the start
    needs (port, model-limit slot, record). It is let go once the start holds
    that claim, before the model loads, so a slow load never holds up another
    model's start. A wake blocks until healthy, so it releases through
    relaunch_inactive_instance(on_claimed=...)."""

    def __enter__(self):
        _llamaman_lock.acquire()
        self._held = True
        return self

    def release(self):
        if self._held:
            self._held = False
            _llamaman_lock.release()

    def __exit__(self, *exc):
        self.release()


@bp.after_request
def _stamp_serving_node(resp):
    """Tag responses so server-vs-entry is unambiguous (cluster mode):

      X-Llamaman-Node  - the node that actually served the request. A forwarded
                         peer sets this first; setdefault preserves it as the
                         relay passes back through the entry node.
      X-Llamaman-Entry - the node the client hit. Only the entry request (no
                         dispatch header) sets it, and it always overwrites.
    """
    try:
        from core.cluster import is_cluster_enabled, get_node_id
        if is_cluster_enabled():
            name = get_node_id()
            resp.headers.setdefault("X-Llamaman-Node", name)
            if not request.headers.get("X-Cluster-Dispatch"):
                resp.headers["X-Llamaman-Entry"] = name
    except Exception:
        pass
    return resp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _library() -> list[dict]:
    """The model files on disk (see api.models.list_models), briefly cached
    (#181): this feeds every request path's model lookup, and a full
    discover_models walk per chat request is a syscall storm on a big library.
    Goes through this module's discover_models so tests patching it keep
    control - the cache is keyed on that function's identity, so a patched
    scan misses the cache automatically. See api.models.cached_library for
    the TTL, invalidation and race story."""
    return cached_library(MODELS_DIR, discover_models)


def _advertised_library() -> list[dict]:
    """The library as the model API lists it: a split GGUF once, under part
    1. Later parts load with it and can't be launched on their own (#166)."""
    return [m for m in _library() if not is_later_split_part(m["path"])]


def _find_model_by_name(name: str) -> dict | None:
    name_lower = name.split(":")[0].lower()
    models = _library()
    # Exact pretty-name match wins over every filename rule below. It's checked
    # first (and only exactly) so a cosmetic label can never be beaten by the
    # substring fallback, and so it resolves to precisely the file it was set on.
    from core.model_alias import resolve_to_path
    alias_path = resolve_to_path(name)
    if alias_path:
        for m in models:
            if m["path"] == alias_path or os.path.realpath(m["path"]) == os.path.realpath(alias_path):
                return m
    # Later parts of a split GGUF aren't models (#166); an engine's name for
    # one is still matched below, then resolved to part 1 or the file its
    # instance runs (#164).
    for m in models:
        if name_lower in model_names_from_path(m["path"]) and not is_later_split_part(m["path"]):
            return m
    # A downloaded file another engine runs also answers to that engine's
    # names for it (Strata's "strata/qwen-iq2_xs" or its served
    # "qwen3.8-flash-next-iq2_xs"); asked for by such a name it runs there.
    from core.engines import get_engine
    engine_hits = []
    for m in models:
        for engine, model_id in (m.get("engine_models") or {}).items():
            if name_lower in get_engine(engine).served_model_names(model_id):
                engine_hits.append({**m, "_engine": engine})
                break
    if engine_hits:
        return _pick_engine_file(engine_hits)
    for m in models:
        if name_lower in model_name_from_path(m["path"]) and not is_later_split_part(m["path"]):
            return m
    return None


def _pick_engine_file(hits: list[dict]) -> dict:
    """Of the library files an engine name (Strata's "strata/qwen-iq3_s") can
    mean, the one to run it from: the file an instance was launched from -
    a live one first - so the request reaches that instance; otherwise part 1
    of a split GGUF, never a later part, which carries the same name (#164)."""
    paths = {m["path"] for m in hits}
    with instances_lock:
        launched = [(inst.get("status") == "stopped", (inst.get("config") or {}).get("engine_source_path"))
                    for inst in instances.values()]
    for _stopped, src in sorted((s, p) for s, p in launched if p in paths):
        return next(m for m in hits if m["path"] == src)
    return next((m for m in hits if not is_later_split_part(m["path"])), hits[0])


def _resolve_group_to_local_model(name: str) -> dict | None:
    """When `name` is a cluster share_queue_group alias whose group has a member
    running on THIS node, return a `discover_models`-shape dict for that local
    representative file. Returns None when no such group exists or when the
    group runs only on peers (their GGUF isn't readable from here).

    This is what lets /api/show answer for a queue-group name that a client
    picked out of /api/tags: without it, _find_model_by_name would 404 because
    the alias doesn't overlap the filename (which is the whole point of an
    alias - pooling cross-quant/cross-name files under one clean name), and the
    Ollama client would fall back to the trained max instead of the runtime
    ctx llamaman is actually serving."""
    from api.cluster import cluster_group_models
    req = name.split(":")[0].lower()
    try:
        groups = cluster_group_models()
    except Exception:
        return None
    for g in groups:
        if (g.get("name") or "").lower() != req:
            continue
        path = g.get("path")
        if not path:
            return None  # peer-only group; no local file to read metadata from
        # Prefer the exact discover_models entry (carries `type`, `quant`, etc.)
        # so downstream helpers see the same shape they get from _find_model_by_name.
        # Through _library() (#181): same list the request paths already paid for.
        try:
            real = os.path.realpath(path)
        except OSError:
            real = path
        for m in _library():
            mp = m.get("path")
            if not mp:
                continue
            if mp == path or os.path.realpath(mp) == real:
                return m
        # Fallback: build a minimal entry so /api/show can still respond.
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        return {"name": Path(path).stem, "path": path, "type": "gguf",
                "quant": "", "size_bytes": size, "size_display": ""}
    return None


def _iter_group_members_across_cluster(name: str):
    """Yield every live (non-stopped/-stopping) instance in the cluster whose
    share_queue_group matches `name`, drawing from local instance state AND every
    peer's snapshot in the shared registry. Same data sources cluster_group_models
    uses, but per-member instead of dedup'd - callers can inspect each member's
    ctx / origin / node.

    Yields dicts of shape:
        {source, node_id, node_name, model_path, config, status, instance_id}

    Falls back silently on any storage/read error so a peer outage never breaks
    /api/show or the badge; the caller sees fewer members, not an exception.
    """
    from api.cluster import peer_is_routable
    from core import cluster as cl
    req = name.split(":")[0].lower()

    # Snapshot without instances_lock: this helper is transitively called from
    # _public_instance, and _public_instance itself is invoked by callers that
    # already hold instances_lock (heartbeat build_local_snapshot, GET
    # /api/instances, GET /api/instances/<id>). Re-acquiring a non-reentrant
    # Lock from the same thread deadlocks silently - no traceback, just a
    # frozen worker. dict.copy() is atomic under the GIL, which is what we
    # need: a stable value list to iterate; a concurrent add/remove that
    # sneaks in between the snapshot and the read just means we're one
    # heartbeat stale, which the min-ctx computation tolerates.
    local_snapshot = list(instances.copy().values())
    self_id = cl.get_node_id()
    for inst in local_snapshot:
        alias = ((inst.get("config") or {}).get("share_queue_group") or "").strip()
        if not alias or alias.lower() != req or not (inst.get("config") or {}).get("share_queue"):
            continue
        if inst.get("status") in ("stopped", "stopping"):
            continue
        yield {
            "source": "local",
            "node_id": self_id,
            "node_name": self_id,
            "model_path": inst.get("model_path", ""),
            "config": inst.get("config") or {},
            "status": inst.get("status") or "",
            "instance_id": inst.get("id", ""),
        }

    try:
        nodes = get_storage().list_nodes() or []
    except Exception:
        nodes = []
    for node in nodes:
        node_id = node.get("node_id")
        if not node_id or node_id == self_id or not peer_is_routable(node):
            continue  # an unroutable peer's members can't serve the name, so don't shape it
        snapshot = node.get("snapshot") or {}
        for inst in snapshot.get("instances") or []:
            alias = ((inst.get("config") or {}).get("share_queue_group") or "").strip()
            if not alias or alias.lower() != req or not (inst.get("config") or {}).get("share_queue"):
                continue
            if inst.get("status") in ("stopped", "stopping"):
                continue
            yield {
                "source": "peer",
                "node_id": node_id,
                "node_name": node.get("node_name") or node_id,
                "model_path": inst.get("model_path", ""),
                "config": inst.get("config") or {},
                "status": inst.get("status") or "",
                "instance_id": inst.get("id", ""),
            }


def _group_effective_ctx(name: str) -> tuple[int | None, str | None]:
    """Return (min_ctx_across_live_members, capping_member_label) for a group,
    or (None, None) when no member has a usable ctx.

    Per member, prefer the live config's ctx (the runtime value that was
    actually applied) over the preset row (the last-saved intent). A member
    whose ctx we can't determine at all is silently skipped - undercounting
    is safer than fabricating a 0 that would clamp the group to nothing.

    The min rule is what makes the advertised ctx safe for any dispatch target:
    a client sizing a prompt to it will fit regardless of which member the
    shared-queue dispatcher picks."""
    best_ctx: int | None = None
    best_label: str | None = None
    for m in _iter_group_members_across_cluster(name):
        ctx = None
        cfg_ctx = (m["config"] or {}).get("ctx_size")
        try:
            if cfg_ctx:
                ctx = int(cfg_ctx)
        except (TypeError, ValueError):
            ctx = None
        if ctx is None and m["model_path"]:
            try:
                from core.helpers import preset_path_for
                preset = get_storage().get_preset(preset_path_for(m["model_path"], m["config"])) or {}
            except Exception:
                preset = {}
            try:
                pctx = preset.get("ctx_size")
                if pctx:
                    ctx = int(pctx)
            except (TypeError, ValueError):
                ctx = None
        if ctx is None or ctx <= 0:
            continue
        if best_ctx is None or ctx < best_ctx:
            best_ctx = ctx
            stem = model_name_from_path(m["model_path"]) if m["model_path"] else "?"
            best_label = f"{m['node_name']}/{stem}"
    return best_ctx, best_label


def _details_from_peer_group_member(name: str) -> dict:
    """Ollama `details` block for a group whose members live only on peers.
    Same shape as _group_min_details today; extracted so a later patch can
    enrich it from a peer's snapshotted GGUF metadata without another rewrite."""
    return _group_min_details(name)


class ModelUnavailable(str):
    """_ensure_model_running's error, when the outcome isn't "no such model".
    A str, so the (inst, err) contract and the message stay as they were; the
    surfaces read `http_status` and `code`. `retry_elsewhere` says this node
    served nothing and a sibling might: see RETRY_ELSEWHERE_HEADER."""

    def __new__(cls, code: str, message: str, http_status: int = 503,
                retry_elsewhere: bool = True):
        self = super().__new__(cls, message)
        self.code = code
        self.http_status = http_status
        self.retry_elsewhere = retry_elsewhere
        return self


class ModelNotFound(str):
    """_ensure_model_running's error when no model has that name. Carries no
    status: Ollama and OpenAI answer it like any other plain error, and only
    the Anthropic API says 404."""


# The status of a model error that doesn't carry its own.
_MODEL_ERROR_STATUS = {"ollama": 500, "openai": 503, "anthropic": 503}


def _model_error_response(err: str, family: str):
    default = _MODEL_ERROR_STATUS[family]
    if family == "anthropic" and isinstance(err, ModelNotFound):
        default = 404
    status = getattr(err, "http_status", default)
    resp = jsonify(error_payload(family, str(err), status, code=getattr(err, "code", None)))
    resp.status_code = status
    if getattr(err, "retry_elsewhere", False):
        from api.cluster import RETRY_ELSEWHERE_HEADER, _request_hops
        # Only for a forwarding peer; a client has no "elsewhere" to try.
        if _request_hops() >= 1:
            resp.headers[RETRY_ELSEWHERE_HEADER] = "1"
    return resp


# Which member of a group serves its alias: never a sleeper while a sibling is
# up, and a member on its way down only when nothing else is left.
_ALIAS_STATUS_RANK = {"healthy": 0, "starting": 1, "sleeping": 2}


def _alias_of(inst: dict) -> str:
    return ((inst.get("config") or {}).get("share_queue_group") or "").strip().lower()


def _alias_request(name: str) -> str:
    return name.split(":")[0].lower()


def _find_running_instance_by_alias(name: str) -> dict | None:
    """The best non-stopped instance that opted into the cluster alias `name`.

    Without this, a client calling by an alias (e.g. "qwen2.5-14b" mapped to a
    Q4 file by share_queue_group) would only find the instance through cluster
    dispatch - direct calls to this node's compat endpoint would 404 on the
    name even when a running instance is honestly serving it via --alias.

    An exact alias wins. A partial name (peers route by substring, so one can
    arrive forwarded) resolves only when it points at a single alias; when it
    fits several, only an already healthy member answers, since waking one
    would be a guess."""
    req = _alias_request(name)
    exact, partial = [], []
    with instances_lock:
        for inst in instances.values():
            if inst.get("status") == "stopped":
                continue
            alias = _alias_of(inst)
            if alias == req and alias:
                exact.append(inst)
            elif alias and req in alias:
                partial.append(inst)

    def best(members):
        return min(members, key=lambda i: _ALIAS_STATUS_RANK.get(i.get("status"), 3))

    if exact:
        return best(exact)
    if len({_alias_of(i) for i in partial}) == 1:
        return best(partial)
    return next((i for i in partial if i.get("status") == "healthy"), None)


def _names_file_exactly(model: dict | None, name: str) -> bool:
    """`model` (from _find_model_by_name) was found by its exact file name or an
    engine's served name for it, not by the substring rule."""
    return bool(model) and (
        bool(model.get("_engine")) or _alias_request(name) in model_names_from_path(model["path"]))


def _stopped_alias_error(name: str, model: dict | None) -> "ModelUnavailable | None":
    """The error for an exact alias whose members on this node are all stopped;
    None when `name` isn't one. A stop is usually deliberate, so it doesn't wake
    them and must not launch some file the name happens to substring-match. The
    exception is a member's own file answering to that name: asking for a file
    by name wakes its stopped instance, alias or not."""
    req = _alias_request(name)
    with instances_lock:
        stopped = [i for i in instances.values()
                   if i.get("status") == "stopped" and _alias_of(i) == req]
    if not stopped or (model and any(_inst_runs_file(i, model["path"]) for i in stopped)):
        return None
    return ModelUnavailable("group_stopped", f"model '{name}' is stopped on this node")


def _serve_alias_member(name: str) -> tuple[dict | None, str | None]:
    """Bring up the best local member of alias `name`, which isn't healthy yet.

    Same as the file path: a `starting` member is returned for the caller to
    wait on, and the start lock is held from the re-check until the wake holds
    its claim (see _StartLock), so an eviction can't take the member in
    between. Concurrent wakes join (relaunch_inactive_instance is single-flight)."""
    from api.instances import relaunch_inactive_instance

    with _StartLock() as start_lock:
        inst = _find_running_instance_by_alias(name)
        if inst is None:
            return None, ModelUnavailable("group_stopped", f"model '{name}' is stopped on this node")
        with instances_lock:
            status = inst.get("status")
            inst["_last_request_at"] = time.time()

        if status in ("healthy", "starting"):
            return inst, None
        if status != "sleeping":
            return None, ModelUnavailable("model_stopping", f"model '{name}' is stopping on this node")
        if relaunch_inactive_instance(inst["id"], on_claimed=start_lock.release):
            return inst, None
    if inst.get("status") == "starting":
        return None, ModelUnavailable("wake_timeout", f"model '{name}' did not become healthy in time")
    from api.instances import wake_failed_message
    return None, ModelUnavailable("wake_failed", wake_failed_message(inst["id"]))


def _claim_healthy(inst: dict) -> bool:
    """Stamp a request on `inst` if it is still healthy, in one step under the
    lock: the idle reaper checks _last_request_at and sets "sleeping" under the
    same lock, so the instance either stays up for this request or reads as
    asleep here and the caller takes the wake path."""
    with instances_lock:
        live = instances.get(inst["id"])
        if live is None or live.get("status") != "healthy":
            return False
        live["_last_request_at"] = time.time()
        return True


def _inst_runs_file(inst: dict, model_path: str) -> bool:
    # A Strata instance is stored under its model id; the file it was
    # launched from is config.engine_source_path (launch_instance).
    return model_path in (inst.get("model_path"), (inst.get("config") or {}).get("engine_source_path"))


def _find_running_instance_for_model(model_path: str) -> dict | None:
    with instances_lock:
        for inst in instances.values():
            if _inst_runs_file(inst, model_path) and inst["status"] not in ("stopped",):
                return inst
    return None


def _find_any_instance_for_model(model_path: str) -> dict | None:
    with instances_lock:
        for inst in instances.values():
            if _inst_runs_file(inst, model_path):
                return inst
    return None


def _count_running_instances() -> int:
    """Count instances (not excluded from the cap) holding a slot against the model limit.

    Sleeping instances still count: the admin (or a prior auto-launch) claimed
    that slot for that model's config; sleep is a resource-saving pause, not a
    slot release. This is what makes "Allow OpenAI/Ollama API to evict
    admin-launched models" meaningful - without it, an API request for a NEW
    model must not displace an admin-launched sleeper. Only fully stopped
    records (port released) are excluded."""
    with instances_lock:
        return sum(
            1 for inst in instances.values()
            if inst["status"] not in ("stopped",)
            and not excluded_from_max_models(inst.get("config"))
        )


def _get_llamaman_managed_instances() -> list[dict]:
    """Return llamaman-managed instances sorted by LRU (eviction candidates).

    Sleeping is included: freeing an admin-launched (or auto-launched) sleeper's
    slot is a valid way to make room for a new model, and sleeping records
    naturally sort oldest under LRU."""
    with instances_lock:
        managed = [
            inst for inst in instances.values()
            if inst.get("_llamaman_managed")
            and inst["status"] not in ("stopped",)
            and not excluded_from_max_models(inst.get("config"))
            and not _claim_is_pending(inst)   # a pending claim is never a victim (#179)
        ]
    managed.sort(key=lambda i: i.get("_last_request_at", i["started_at"]))
    return managed


def _get_all_evictable_instances() -> list[dict]:
    """Return ALL not-excluded, not-fully-stopped instances sorted by LRU."""
    with instances_lock:
        all_insts = [
            inst for inst in instances.values()
            if inst["status"] not in ("stopped",)
            and not excluded_from_max_models(inst.get("config"))
            and not _claim_is_pending(inst)   # a pending claim is never a victim (#179)
        ]
    all_insts.sort(key=lambda i: i.get("_last_request_at", i["started_at"]))
    return all_insts


def _ollama_can_evict_admin_instances() -> bool:
    from core.node_settings import effective_from_settings
    return bool(effective_from_settings(get_storage().get_settings(), "allow_ollama_api_override_admin", False))


def _openai_can_evict_admin_instances() -> bool:
    from core.node_settings import effective_from_settings
    return bool(effective_from_settings(get_storage().get_settings(), "allow_openai_api_override_admin", False))


def _evict_llamaman_instances_if_needed(incoming_excluded: bool = False,
                                        can_evict_admin: bool | None = None) -> bool:
    """Evict oldest llamaman-managed instances to stay within limits.

    Returns True if there is room for a new instance after eviction (or if no
    limit is set). Returns False if the cap is still exceeded because admin-UI
    instances are blocking and the override setting is disabled.

    The limit is checked against ALL running instances (manual + managed),
    but only llamaman-managed instances are evicted by default.  Manually
    launched instances are never touched unless ``can_evict_admin`` is set.
    ``can_evict_admin`` defaults to the Ollama API override toggle
    (``allow_ollama_api_override_admin``) when left as ``None``; the OpenAI API
    passes its own toggle explicitly.
    """
    if can_evict_admin is None:
        can_evict_admin = _ollama_can_evict_admin_instances()
    from api.instances import stop_instance_by_id

    if rs.max_models() <= 0:
        return True  # 0 = no limit, never evict
    if incoming_excluded:
        return True  # an excluded model never counts toward the cap

    total = _count_running_instances()
    if total < rs.max_models():
        return True  # still under the limit

    # First pass: evict only Ollama-managed instances (LRU order).
    managed = _get_llamaman_managed_instances()
    to_free = total - rs.max_models() + 1
    freed = 0
    while managed and freed < to_free:
        victim = managed.pop(0)
        logger.info(
            "llamaman: evicting %s (port %d) to make room (%d/%d total, max %d)",
            victim["model_name"], victim["port"], total - freed, total, rs.max_models(),
        )
        stop_instance_by_id(victim["id"])
        freed += 1

    # Check if first pass freed enough slots.
    if _count_running_instances() < rs.max_models():
        return True

    # Still over limit - only proceed if the override setting allows evicting
    # admin-UI launched instances as well.
    if not can_evict_admin:
        return False

    # Second pass: also evict admin-UI instances (LRU order).
    remaining = _get_all_evictable_instances()
    while remaining and _count_running_instances() >= rs.max_models():
        victim = remaining.pop(0)
        logger.info(
            "llamaman: evicting admin-launched %s (port %d) - override enabled",
            victim["model_name"], victim["port"],
        )
        stop_instance_by_id(victim["id"])

    return _count_running_instances() < rs.max_models()


def _wait_for_model_ready(host: str, port: int, timeout: float) -> bool:
    """Poll the llama-server /health endpoint until it reports ready."""
    from api.instances import wait_for_healthy
    return wait_for_healthy(host, port, timeout=timeout)


def _ensure_model_running(
    model_name: str,
    allow_eviction: bool = True,
    can_evict_admin: bool | None = None,
) -> tuple[dict | None, str | None]:
    """Ensure a model instance exists and is at least launched.

    Returns the instance as soon as it is launched (status may still be
    ``"starting"``).  Callers are expected to use ``_wait_for_model_ready``
    on the server port before forwarding the actual request.

    allow_eviction controls whether LRU eviction may be used to free a slot.
    The Ollama API sets this True; the OpenAI API leaves it False by default so
    it never displaces a running model - it either finds a free slot or returns
    503 - unless its "evict admin-launched models" toggle is on.
    can_evict_admin is threaded into eviction to say whether admin-UI launched
    instances may also be evicted; None defers to the Ollama override toggle.
    """
    from api.instances import (
        launch_instance, launch_kwargs_from_config, relaunch_inactive_instance,
    )

    # Alias shortcut: when a running instance opted into share_queue_group
    # matching the requested name, route to it directly. The aliased instance
    # is honestly serving under that name (llama-server launched with --alias),
    # so we don't need a file by that name to exist. Skip the launch / file-
    # discovery path entirely in that case - even if a stale file with the
    # same stem happens to exist, the live aliased instance is what the
    # operator opted into. Cluster dispatch runs BEFORE this and may have
    # forwarded already; reaching here means we're serving locally.
    # ...but an exact pretty-name match is unambiguous and takes precedence.
    # _find_running_instance_by_alias matches share_queue_group by substring, so
    # without this a pretty name like "qwen" would be captured by an unrelated
    # group "qwen2.5-14b" and served by the wrong model.
    #
    # A member that isn't healthy is brought up the same way, or a sleeping group
    # 500s here: an alias usually names no file, and one that does by substring
    # would wake that unrelated file instead. Only a partial alias gives way, and
    # only to a file with exactly that name.
    # The library scan is lazy and shared (#181): an aliased name that isn't
    # healthy used to scan the whole MODELS_DIR twice in one request
    # (alias branch, then again below). A healthy aliased match still skips it
    # entirely, as before.
    model: dict | None = None
    model_resolved = False

    def _model_once() -> dict | None:
        nonlocal model, model_resolved
        if not model_resolved:
            model = _find_model_by_name(model_name)
            model_resolved = True
        return model

    from core.model_alias import resolve_to_path
    if not resolve_to_path(model_name):
        aliased = _find_running_instance_by_alias(model_name)
        if aliased and _claim_healthy(aliased):
            return aliased, None
        if aliased:
            if _alias_of(aliased) == _alias_request(model_name) \
                    or not _names_file_exactly(_model_once(), model_name):
                return _serve_alias_member(model_name)
        else:
            stopped_err = _stopped_alias_error(model_name, _model_once())
            if stopped_err:
                return None, stopped_err

    model = _model_once()
    # A group other nodes serve, none of which took this: say so, rather than
    # "not found", or launching a local file the name merely substring-matches.
    if not _names_file_exactly(model, model_name):
        from api.cluster import group_unroutable_error
        unroutable = group_unroutable_error(model_name)
        if unroutable:
            return None, ModelUnavailable(unroutable["code"], unroutable["message"],
                                          http_status=unroutable["http_status"], retry_elsewhere=False)
    if model is None:
        return None, ModelNotFound(f"model '{model_name}' not found")

    # Fast path: model is already healthy - no lock needed
    inst = _find_running_instance_for_model(model["path"])
    if inst and _claim_healthy(inst):
        return inst, None

    # Slow path: need to launch/relaunch/wait - serialize so concurrent
    # requests for different models don't evict each other's instances. The
    # lock goes once the start holds its claim, not after the load (#182).
    with _StartLock() as start_lock:
        # Re-check after acquiring lock (another thread may have launched it)
        inst = _find_running_instance_for_model(model["path"])
        if inst and inst["status"] in ("healthy", "starting"):
            with instances_lock:
                if inst["id"] in instances:
                    instances[inst["id"]]["_last_request_at"] = time.time()
            return inst, None

        existing = inst or _find_any_instance_for_model(model["path"])
        from api.presets import resolve_preset_for_node
        from core.cluster import get_node_id
        preset = resolve_preset_for_node(get_storage().get_preset(model["path"]) or {}, get_node_id())
        if model.get("_engine") and not preset.get("engine"):
            preset = {**preset, "engine": model["_engine"]}
        from core.engines import unknown_engine_error
        refused = unknown_engine_error(preset)
        if refused:
            # Before any eviction. A newer node may have the engine.
            return None, ModelUnavailable("unknown_engine", refused)
        incoming_excluded = excluded_from_max_models(preset)

        # Waking an existing sleeping/stopped instance for its own model does
        # NOT consume a new slot - that slot was already claimed at launch
        # time and sleep only pauses the container. The cap check (and any
        # eviction) is for adding a fresh model to the mix. Skipping it here
        # is what fixes the "cap saturated by sleepers, request for one of
        # those sleepers returns 503" bug without weakening the protection
        # the "Allow API to evict admin-launched" toggles are meant to give:
        # an API request for a DIFFERENT model still falls through to the
        # normal cap check below.
        would_wake_existing = bool(
            existing and existing["status"] in ("sleeping", "stopped")
        )
        # A stopped instance gave its slot back (#160): starting it again
        # claims one, like a new launch, so it goes through the cap check.
        needs_slot = not (would_wake_existing and existing["status"] == "sleeping")

        if needs_slot:
            if allow_eviction:
                # Evict LRU Ollama-managed instances (and admin-UI ones if the
                # override toggle is on) to stay within the model limit.
                room = _evict_llamaman_instances_if_needed(
                    incoming_excluded=incoming_excluded,
                    can_evict_admin=can_evict_admin,
                )
                if not room:
                    return None, ModelUnavailable(
                        "model_limit",
                        f"model limit reached ({rs.max_models()} at once); "
                        "admin-launched models cannot be evicted via the API",
                        retry_elsewhere=False,
                    )
            else:
                # OpenAI API: never evict - only proceed if there is already room.
                if not incoming_excluded and rs.max_models() > 0:
                    if _count_running_instances() >= rs.max_models():
                        return None, ModelUnavailable(
                            "model_limit",
                            f"model limit reached ({rs.max_models()} at once); "
                            "the OpenAI API does not evict running models",
                            retry_elsewhere=False,
                        )

        if would_wake_existing:
            # relaunch_inactive_instance blocks until healthy, letting the
            # start lock go once it holds its claim; if it succeeds the
            # instance is ready for requests immediately.
            if relaunch_inactive_instance(existing["id"], on_claimed=start_lock.release):
                return existing, None
            from api.instances import wake_failed_message
            return None, ModelUnavailable("wake_failed", wake_failed_message(existing["id"]))

        from core.engines import get_engine
        engine = get_engine(preset, model["path"])
        inst, err = launch_instance(
            model_path=model["path"],
            # port=None: pick it under the claim lock inside launch_instance,
            # so concurrent auto-launches can't choose the same one (#179).
            port=None,
            engine=engine.name,
            # The whole preset, not a hand-picked subset: image input
            # (mmproj), PDF, sampler and GPU-split settings all apply to
            # an API-launched instance exactly as to a UI-launched one.
            **launch_kwargs_from_config(preset, model["path"], engine.default_ctx_size),
        )
        if err:
            return None, err

        with instances_lock:
            if inst["id"] in instances:
                instances[inst["id"]]["_llamaman_managed"] = True
                instances[inst["id"]]["_last_request_at"] = time.time()

        logger.info("llamaman: auto-launched %s on port %s", model_name, inst.get("port"))

    # Return immediately - the model is launched but may still be loading.
    # The caller will poll for readiness before forwarding the request.
    return inst, None


def _gguf_meta_for(model_path: str, model_type: str | None) -> dict:
    from core.engines import ENGINES, engine_for_path
    owner = engine_for_path(model_path)
    if owner:
        # A virtual model has no file header; its engine describes it.
        return ENGINES[owner].model_metadata(model_path)
    if model_type and model_type != "gguf":
        return {}
    return get_cached_gguf_metadata(model_path)


def _details_from_gguf(model_path: str, model_type: str | None,
                       fallback_quant: str, gguf_meta: dict | None = None) -> dict:
    """Build the Ollama-style `details` block, sourcing family/parameter_size
    from GGUF metadata when available and falling back to filename heuristics."""
    name = model_name_from_path(model_path)
    if gguf_meta is None:
        gguf_meta = _gguf_meta_for(model_path, model_type)
    arch = (gguf_meta.get("general.architecture") or "").strip()
    if arch:
        family = arch
        families = [arch]
    else:
        family = name.split("-")[0] if "-" in name else name
        families = [family]
    size_label = (gguf_meta.get("general.size_label") or "").strip()
    if not size_label:
        size_label = format_param_count(gguf_meta.get("general.parameter_count"))
    return {
        "parent_model": "",
        "format": model_type or "gguf",
        "family": family,
        "families": families,
        "parameter_size": size_label,
        "quantization_level": fallback_quant or "",
    }


def _llamaman_model_entry(m: dict) -> dict:
    # Advertise the pretty name when one is set: it's what clients display AND
    # what they send back, and _find_model_by_name resolves it exactly.
    from core.model_alias import pretty_name_for_path
    name = pretty_name_for_path(m["path"]) or model_name_from_path(m["path"])
    mtime = datetime.fromtimestamp(
        Path(m["path"]).stat().st_mtime if Path(m["path"]).exists() else 0,
        tz=timezone.utc,
    ).isoformat()
    return {
        "name": name,
        "model": name,
        "modified_at": mtime,
        "size": m["size_bytes"],
        "digest": f"sha256:{uuid.uuid5(uuid.NAMESPACE_URL, m['path']).hex}",
        "details": _details_from_gguf(m["path"], m.get("type"), m.get("quant", "")),
    }


def _group_min_details(name: str) -> dict:
    """Ollama `details` for a cluster group with no representative file on this
    node - the members live only on peers, so there's no local GGUF to read."""
    family = name.split("-")[0] if "-" in name else name
    return {
        "parent_model": "",
        "format": "gguf",
        "family": family,
        "families": [family],
        "parameter_size": "",
        "quantization_level": "",
    }


def _llamaman_group_entry(group: dict) -> dict:
    """Ollama /api/tags entry for a cluster share-queue alias. Borrows a local
    member's GGUF metadata when the group runs on this node, else stays minimal
    (the members are peer-only and we can't read their files)."""
    name = group["name"]
    path = group.get("path")
    has_local = bool(path) and Path(path).exists()
    mtime = datetime.fromtimestamp(
        Path(path).stat().st_mtime if has_local else 0, tz=timezone.utc).isoformat()
    return {
        "name": name,
        "model": name,
        "modified_at": mtime,
        "size": Path(path).stat().st_size if has_local else 0,
        "digest": f"sha256:{uuid.uuid5(uuid.NAMESPACE_URL, 'group:' + name.lower()).hex}",
        "details": _details_from_gguf(path, "gguf", "") if has_local
                   else _group_min_details(name),
    }


def _cluster_group_entries(taken_lower: set[str], builder) -> list[dict]:
    """Build listing entries for cluster share-queue aliases not already listed.

    A group whose name collides with a file/pretty-name entry is skipped: the
    client already has that id, and dispatch routes the alias regardless of
    whether it appears here. `taken_lower` is updated so the two group aliases
    can't collide with each other either.
    """
    from api.cluster import cluster_group_models
    out = []
    try:
        groups = cluster_group_models()
    except Exception:
        return out
    for g in groups:
        key = g["name"].lower()
        if key in taken_lower:
            continue
        taken_lower.add(key)
        out.append(builder(g))
    return out


def _remote_library_entries(taken_lower: set[str], builder, text_only: bool = False) -> list[dict]:
    """Listing entries for other nodes' models ("Advertise remote node models",
    #150). A name already listed is skipped: without node tags the same model
    on two nodes is one entry, and the request is routed to one of them.
    `text_only` (the Ollama API) leaves speech models out."""
    from api.cluster_library import remote_models
    out = []
    try:
        found = remote_models()
    except Exception:
        return out
    for node, m, name in found:
        key = name.lower()
        if key in taken_lower or (text_only and _library_kind(m) != "text"):
            continue
        taken_lower.add(key)
        out.append(builder(node, m, name))
    return out


def _instance_container_alive(inst: dict) -> bool:
    container_id = inst.get("container_id")
    if not container_id:
        return False
    return is_container_running(container_id)


def _probe_server_ready(host: str, port: int) -> bool:
    try:
        resp = http_requests.get(
            f"http://{host}:{port}/health",
            timeout=rs.health_check_timeout(),
        )
        return resp.json().get("status") == "ok"
    except Exception:
        return False


_NEVER_EXPIRES_TS = 4102444800  # 2100-01-01, sentinel for instances with idle_timeout=0


def _llamaman_ps_entry(model_path: str, model_meta: dict | None = None,
                       started_at: float | None = None,
                       inst_config: dict | None = None,
                       last_request_at: float | None = None) -> dict:
    model_meta = model_meta or {}
    inst_config = inst_config or {}
    model_name = model_name_from_path(model_path)
    size_bytes = model_meta.get("size_bytes")
    if size_bytes is None:
        try:
            size_bytes = os.path.getsize(model_path)
        except OSError:
            size_bytes = 0

    gguf_meta = _gguf_meta_for(model_path, model_meta.get("type"))
    arch = (gguf_meta.get("general.architecture") or "").strip()

    # Active runtime context for this instance, baked at launch via --ctx-size.
    # Falls back to the model's trained max if config is somehow missing.
    ctx_size = inst_config.get("ctx_size")
    if not ctx_size and arch:
        ctx_size = gguf_meta.get(f"{arch}.context_length")
    try:
        context_length = int(ctx_size) if ctx_size else 0
    except (TypeError, ValueError):
        context_length = 0

    # Approximate VRAM from layer offload + GGUF block_count when partial.
    block_count = gguf_meta.get(f"{arch}.block_count") if arch else None
    try:
        block_count = int(block_count) if block_count else None
    except (TypeError, ValueError):
        block_count = None
    n_gpu_layers = inst_config.get("n_gpu_layers", -1)
    size_vram = estimate_model_vram(size_bytes, n_gpu_layers, block_count)

    # Honor the configured idle timeout for the unload deadline; if it's 0
    # (never reaped) emit a far-future sentinel so clients don't think the
    # model is about to disappear.
    idle_min = int(inst_config.get("idle_timeout_min") or 0)
    base_ts = last_request_at or started_at or time.time()
    expires_ts = base_ts + idle_min * 60 if idle_min > 0 else _NEVER_EXPIRES_TS

    details = _details_from_gguf(
        model_path,
        model_meta.get("type"),
        model_meta.get("quant", detect_quant(Path(model_path).stem)),
        gguf_meta=gguf_meta,
    )

    return {
        "name": model_name,
        "model": model_name,
        "size": size_bytes,
        "digest": f"sha256:{uuid.uuid5(uuid.NAMESPACE_URL, model_path).hex}",
        "details": details,
        "expires_at": datetime.fromtimestamp(expires_ts, tz=timezone.utc).isoformat(),
        "size_vram": size_vram,
        "context_length": context_length,
    }


def _list_loaded_models() -> list[dict]:
    model_index = {
        os.path.realpath(m["path"]): m
        for m in _library()
    }
    # A Strata instance runs under its model id, not a library file: its
    # size and metadata come from the engine's catalogue.
    from core.engines import ENGINES
    for eng in ENGINES.values():
        if eng.capabilities.get("virtual_models"):
            for m in eng.virtual_models():
                model_index.setdefault(os.path.realpath(m["path"]), m)
    live_by_path: dict[str, dict] = {}

    with instances_lock:
        tracked_instances = [dict(inst) for inst in instances.values()]

    for inst in tracked_instances:
        if not _instance_container_alive(inst):
            continue

        model_path = inst["model_path"]
        # Ollama lists text models only.
        if _library_kind(model_index.get(os.path.realpath(model_path))) != "text":
            continue
        server_host = inst.get("_server_host", "localhost")
        server_port = inst.get("_server_port") or inst.get("_internal_port") or inst["port"]
        ready = _probe_server_ready(server_host, server_port)
        key = os.path.realpath(model_path)
        existing = live_by_path.get(key)

        if existing and existing.get("ready") and not ready:
            continue

        live_by_path[key] = {
            "model_path": model_path,
            "started_at": inst.get("started_at"),
            "ready": ready,
            "config": inst.get("config") or {},
            "last_request_at": inst.get("_last_request_at"),
        }

    loaded = [
        _llamaman_ps_entry(
            entry["model_path"],
            model_meta=model_index.get(os.path.realpath(entry["model_path"])),
            started_at=entry.get("started_at"),
            inst_config=entry.get("config"),
            last_request_at=entry.get("last_request_at"),
        )
        for entry in live_by_path.values()
    ]
    loaded.sort(key=lambda item: item["name"])
    return loaded


# ---------------------------------------------------------------------------
# Ollama >> OpenAI translation
# ---------------------------------------------------------------------------

def _sniff_image_mime(b64: str) -> str:
    """Best-effort MIME type from a base64-encoded image's magic bytes.

    Ollama sends raw base64 with no media type, but llama.cpp's OpenAI endpoint
    wants a `data:` URI that carries one. Defaults to image/jpeg when the bytes
    aren't recognized.
    """
    try:
        header = base64.b64decode(b64[:32], validate=False)
    except Exception:
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"GIF8"):
        return "image/gif"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image/webp"
    if header.startswith(b"BM"):
        return "image/bmp"
    return "image/jpeg"


class _PDFExpansionError(Exception):
    """Wraps a core.pdf_input.PDFError with a client-facing message. Callers
    convert this into a 400 response so a broken PDF surfaces as a normal
    client error, not a 500."""


def _expand_pdf_in_openai_body(body: dict, inst_config: dict) -> dict:
    """Walk an OpenAI chat body and rewrite any PDF-carrying content blocks
    (image_url with application/pdf, or type=file with inline file_data) into
    text or image_url blocks before forwarding to llama-server.

    Safe to call unconditionally: expand_pdf_blocks is a no-op when
    inst_config.pdf_input_enabled is False or when a message has no PDFs."""
    from core.pdf_input import expand_pdf_blocks, PDFError
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            try:
                m["content"] = expand_pdf_blocks(content, inst_config)
            except PDFError as e:
                raise _PDFExpansionError(f"PDF input error: {e}")
    return body


def _translate_message(msg: dict, pdf_config: dict | None = None) -> dict:
    """Convert an Ollama-style message into an OpenAI one, lifting the native
    `images` array (base64 strings) into `image_url` content blocks so vision
    models served via llama.cpp's OpenAI endpoint actually see them.

    When PDFs appear in `images`, expand_ollama_images pulls them out and hands
    back ready-made content blocks (text if the text-layer shortcut is on,
    otherwise one image_url block per rasterized page). Real images stay in the
    returned list and go through the existing lifting loop below."""
    if not isinstance(msg, dict):
        return msg
    images = msg.get("images")
    if not images or not isinstance(images, list):
        # Copy, not alias: later in-place edits (PDF expansion writes
        # m["content"]) must not mutate the client body that record_request
        # serializes (#178).
        return dict(msg) if isinstance(msg, dict) else msg

    from core.pdf_input import expand_ollama_images
    images, pdf_blocks = expand_ollama_images(images, pdf_config or {})

    out = {k: v for k, v in msg.items() if k != "images"}
    content = out.get("content")
    blocks = list(content) if isinstance(content, list) else [
        {"type": "text", "text": content or ""}
    ]
    blocks.extend(pdf_blocks)
    for img in images:
        if not isinstance(img, str):
            continue
        url = img if img.startswith("data:") else \
            f"data:{_sniff_image_mime(img)};base64,{img}"
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    out["content"] = blocks
    return out


def _translate_to_openai(body: dict, pdf_config: dict | None = None) -> dict:
    openai_body = {
        "model": body.get("model", ""),
        "stream": body.get("stream", True),
    }

    msgs_in = body.get("messages")
    if isinstance(msgs_in, list):
        openai_body["messages"] = [_translate_message(m, pdf_config) for m in msgs_in]

    if "prompt" in body and "messages" not in body:
        msgs = []
        if body.get("system"):
            msgs.append({"role": "system", "content": body["system"]})
        # /api/generate carries images at the top level alongside the prompt.
        user_msg = {"role": "user", "content": body["prompt"]}
        if isinstance(body.get("images"), list) and body["images"]:
            user_msg["images"] = body["images"]
        msgs.append(_translate_message(user_msg, pdf_config))
        openai_body["messages"] = msgs

    # Bad input ("options": null, a string, ...) is a client mistake, not a
    # server error: translate it as "no options" instead of TypeError'ing
    # into a 500 (#178).
    opts = body.get("options")
    if not isinstance(opts, dict):
        opts = {}
    if "temperature" in opts:
        openai_body["temperature"] = opts["temperature"]
    if "top_k" in opts:
        openai_body["top_k"] = opts["top_k"]
    if "top_p" in opts:
        openai_body["top_p"] = opts["top_p"]
    if "presence_penalty" in opts:
        openai_body["presence_penalty"] = opts["presence_penalty"]
    if "seed" in opts:
        openai_body["seed"] = opts["seed"]
    if "stop" in opts:
        openai_body["stop"] = opts["stop"]
    if "num_predict" in opts:
        openai_body["max_tokens"] = opts["num_predict"]

    for key in ("temperature", "top_k", "top_p", "presence_penalty", "seed", "stop", "max_tokens"):
        if key in body and key not in openai_body:
            openai_body[key] = body[key]

    return openai_body


def _report_local_worker_unreachable(inst_id: str | None, err) -> None:
    """A forward to the local worker failed at the connection level after retries,
    so the worker is almost certainly dead (not merely slow). Drain its gate NOW
    so any QUEUED requests migrate to peers immediately instead of funneling into
    the dead worker for the few seconds until the background poller marks it
    stopped. Read-timeouts (a slow-but-alive worker mid-generation) are excluded
    on purpose - those are not a dead worker."""
    if not inst_id:
        return
    from requests.exceptions import ConnectionError as ReqConnError, ConnectTimeout
    if not isinstance(err, (ReqConnError, ConnectTimeout, ConnectionRefusedError)):
        return
    try:
        from proxy import drain_gate
        drain_gate(inst_id)
    except Exception:
        pass


def _stream_llamaman(host: str, port: int, openai_body: dict, model_name: str,
                     mode: str = "chat", inst_id: str | None = None,
                     handle=None):
    t_start = time.monotonic()
    t_first_token = None
    prompt_tokens = 0
    completion_tokens = 0
    accumulated: list[str] = []
    final_usage: dict | None = None
    final_status = 200

    # Loop-detection: attach a TurnBuffer if the instance's preset opted in.
    # The output-visible text (content + reasoning) is fed each iteration;
    # on detection we emit an Ollama-format terminator and stop. All calls
    # wrapped defensively - a detector fault can never break the stream.
    _loop_buf = None
    try:
        if inst_id:
            with instances_lock:
                _inst = instances.get(inst_id)
                _cfg = (_inst.get("config", {}) if _inst else {}) or {}
            _loop_buf = _loop_detect_attach(inst_id, _cfg)
    except Exception as e:
        logger.warning("loop_detect: attach in _stream_llamaman failed: %s", e)

    def _content_field(token: str, thinking: str = ""):
        if mode == "chat":
            msg = {"role": "assistant", "content": token}
            if thinking:
                msg["thinking"] = thinking
            return {"message": msg}
        return {"response": (thinking + token) if thinking else token}

    def _done_obj(finish_reason: str = "stop", usage: dict | None = None):
        usage = usage or {}
        elapsed_ns = int((time.monotonic() - t_start) * 1e9)
        p_tokens = usage.get("prompt_tokens", prompt_tokens)
        c_tokens = usage.get("completion_tokens", completion_tokens)
        prompt_dur = int((t_first_token - t_start) * 1e9) if t_first_token else 0
        eval_dur = elapsed_ns - prompt_dur if prompt_dur else elapsed_ns
        return {
            "model": model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **_content_field(""),
            "done": True,
            "done_reason": finish_reason,
            "total_duration": elapsed_ns,
            "load_duration": 0,
            "prompt_eval_count": p_tokens,
            "prompt_eval_duration": prompt_dur,
            "eval_count": c_tokens,
            "eval_duration": eval_dur,
        }

    resp = None
    try:
        try:
            resp = request_local_worker(
                f"http://{host}:{port}/v1/chat/completions",
                json=openai_body,
                stream=True,
            )
        except Exception as e:
            _report_local_worker_unreachable(inst_id, e)
            raise
        if resp.status_code >= 400:
            error_text = resp.text[:500] if resp.text else f"HTTP {resp.status_code}"
            final_status = resp.status_code
            accumulated.append(f"Error: {error_text}")
            error_obj = {
                "model": model_name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                **_content_field(f"Error: {error_text}"),
                "done": True,
                "done_reason": "stop",
            }
            yield json.dumps(error_obj, ensure_ascii=False) + "\n"
            return
        resp.encoding = "utf-8"

        for line in iter_response_lines(resp):
            if not line:
                continue
            if line.startswith("data: "):
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    yield json.dumps(_done_obj(), ensure_ascii=False) + "\n"
                    return

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                token = delta.get("content", "")
                thinking = delta.get("reasoning_content", "")
                finish = choices[0].get("finish_reason")

                if token or thinking:
                    if t_first_token is None:
                        t_first_token = time.monotonic()
                    completion_tokens += 1
                    if token:
                        accumulated.append(token)

                chunk_obj = {
                    "model": model_name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    **_content_field(token, thinking),
                    "done": False,
                }
                yield json.dumps(chunk_obj, ensure_ascii=False) + "\n"

                # Loop-detection fork: feed the CONTENT + THINKING text into
                # the rolling buffer. A thinking loop matters just as much
                # as a content loop, so both go in. Wrapped defensively -
                # any detector failure just lets the stream keep flowing.
                if _loop_buf is not None:
                    try:
                        loop_text = (thinking or "") + (token or "")
                        if loop_text and _loop_detect_feed(_loop_buf, loop_text):
                            # Detected. Emit an Ollama-shaped terminator with
                            # done_reason='loop_detected' and stop iterating.
                            # The finally: block closes upstream, which halts
                            # llama-server's generation.
                            try:
                                yield _loop_detect_ollama_terminator(model_name, mode)
                            except Exception as e:
                                logger.warning(
                                    "loop_detect: ollama terminator emit failed: %s", e,
                                )
                            return
                    except Exception as e:
                        logger.warning("loop_detect: fork in _stream_llamaman failed: %s", e)

                if finish:
                    final_usage = chunk.get("usage", {}) or None
                    yield json.dumps(_done_obj(finish, chunk.get("usage", {})), ensure_ascii=False) + "\n"
                    return

    except Exception as e:
        final_status = 500
        accumulated.append(f"Error: {e}")
        error_obj = {
            "model": model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **_content_field(f"Error: {e}"),
            "done": True,
            "done_reason": "stop",
        }
        yield json.dumps(error_obj, ensure_ascii=False) + "\n"
    finally:
        if resp is not None:
            resp.close()
        _loop_detect_detach(_loop_buf)
        tps = ttft = None
        if completion_tokens > 0:
            elapsed = time.monotonic() - t_start
            tps = completion_tokens / elapsed if elapsed > 0 else None
            ttft = ((t_first_token - t_start) * 1000) if t_first_token else None
        if inst_id:
            # Every request that reached the model counts, tokens or not (#182).
            update_instance_stats(inst_id, tokens_per_sec=tps, ttft_ms=ttft)
        if handle is not None:
            handle.set_metrics(tokens_per_sec=tps, ttft_ms=ttft)
            usage = final_usage or {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            handle.set_response(
                text="".join(accumulated),
                usage=usage,
                status_code=final_status,
            )


def _proxy_non_streaming(host: str, port: int, openai_body: dict, model_name: str,
                         mode: str = "chat", inst_id: str | None = None,
                         handle=None):
    t_start = time.monotonic()
    openai_body["stream"] = False
    try:
        resp = request_local_worker(
            f"http://{host}:{port}/v1/chat/completions",
            json=openai_body,
        )
    except Exception as e:
        _report_local_worker_unreachable(inst_id, e)
        raise
    # An error, or an answer that isn't JSON, goes back to the client with
    # the upstream's status and message (#182), as on the OpenAI routes.
    if resp.status_code >= 400:
        raise _UpstreamError(*_upstream_failure(resp))
    try:
        data = resp.json()
    except ValueError:
        raise _UpstreamError(*_upstream_failure(resp))
    elapsed_ns = int((time.monotonic() - t_start) * 1e9)
    choices = data.get("choices", [])
    usage = data.get("usage", {})

    result = {
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "done": True,
        "done_reason": choices[0].get("finish_reason", "stop") if choices else "stop",
        "total_duration": elapsed_ns,
        "load_duration": 0,
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "prompt_eval_duration": 0,
        "eval_count": usage.get("completion_tokens", 0),
        "eval_duration": elapsed_ns,
    }

    if mode == "chat":
        msg = choices[0]["message"] if choices else {"role": "assistant", "content": ""}
        reasoning = msg.pop("reasoning_content", "")
        if reasoning:
            msg["thinking"] = reasoning
        result["message"] = msg
    else:
        result["response"] = choices[0]["message"]["content"] if choices else ""

    elapsed = (time.monotonic() - t_start)
    c_tokens = usage.get("completion_tokens", 0)
    tps = c_tokens / elapsed if elapsed > 0 and c_tokens else None
    if inst_id:
        update_instance_stats(inst_id, tokens_per_sec=tps)

    if handle is not None:
        if mode == "chat":
            msg = result.get("message") or {}
            resp_text = msg.get("content") or ""
        else:
            resp_text = result.get("response") or ""
        handle.set_response(text=resp_text, usage=usage, status_code=200)
        handle.set_metrics(tokens_per_sec=tps)

    return result


# ---------------------------------------------------------------------------
# The inference pipeline (#182)
#
# Every inference route runs the same steps, in this order:
#
#   1. the model name                        400 when there is none
#   2. cluster routing                       a request routed to a peer ends here
#   3. the model running                     start, wake or evict
#   4. the route's refusals                  422: the wrong kind of model
#   5. the route's body                      translation, PDFs, sampling
#                                            overrides, token limits; 400 on a
#                                            bad PDF, before waiting for a load
#   6. the model healthy                     wait for a load in progress
#   7. a gate slot, or a peer with room      429/503/504, or the peer's answer
#   8. log, forward, answer                  the slot is freed when the answer
#                                            ends, streamed or not
#
# A route (_Route) says which API it answers as - Ollama or OpenAI error
# shapes and eviction rules - and supplies its own 4, 5 and 8. Nothing may
# sit between taking the slot in 7 and the try whose finally frees it: an
# exception there would lose the slot for good (#178).
# ---------------------------------------------------------------------------


class _BadRequest(Exception):
    """The request can't be served as sent: 400."""


class _UpstreamError(Exception):
    """The model's server answered with an error. Passed on with its status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _upstream_failure(resp) -> tuple[int, str]:
    """(status, message) for an upstream answer that is an error or not JSON:
    its own status when that is an error status, else 502; the message from
    its error object when it has one, else its text."""
    status = resp.status_code if resp.status_code >= 400 else 502
    try:
        data = resp.json()
    except ValueError:
        data = None
    message = ""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or "")
        elif isinstance(err, str):
            message = err
    return status, message or resp.text or f"upstream returned {resp.status_code}"


@dataclass(frozen=True)
class _Route:
    endpoint: str                      # request-log label
    family: str                        # "ollama", "openai" or "anthropic": error shape, eviction
    prepare: Callable                  # (body, inst) -> (body to log, body to forward)
    forward: Callable                  # (call, stream) -> (response, streamed)
    stream: Callable = lambda body: False
    check: Callable | None = None      # (inst, model_name) -> 422 message or None
    early: Callable | None = None      # (body, model_name) -> response before any model work
    log_returns: bool = False          # log each non-streamed answer (chat routes)
    kind: str = "text"                 # the models it serves (core.engines.FOLDER_KINDS)
    parse: Callable | None = None      # (route) -> (body, refusal): a body that isn't JSON

    def error(self, message: str, status: int):
        return jsonify(error_payload(self.family, message, status)), status

    def model_error(self, err: str):
        return _model_error_response(err, self.family)

    def ensure_kwargs(self) -> dict:
        # The Ollama API may evict; the OpenAI and Anthropic APIs follow the
        # OpenAI API's toggle.
        if self.family == "ollama":
            return {}
        evict = _openai_can_evict_admin_instances()
        return {"allow_eviction": evict, "can_evict_admin": evict}


@dataclass
class _Call:
    """One request on its way through step 8."""
    route: _Route
    inst: dict
    model_name: str
    upstream_json: dict
    gate: object                       # proxy.InflightSlot: frees the gate slot too
    host: str
    port: int
    handle: object = None              # request-log handle, None when logging is off

    @property
    def inst_id(self) -> str:
        return self.inst["id"]


def _mark_loaded(inst_id: str) -> None:
    """The model finished loading for this request: healthy, with its load time."""
    with instances_lock:
        live = instances.get(inst_id)
        if live is None:
            return
        live["status"] = "healthy"
        started = live.get("started_at", 0)
        if started:
            live.setdefault("stats", {})["model_load_time_s"] = round(time.time() - started, 1)


def _serve(route: _Route):
    if route.parse is not None:
        body, refused = route.parse(route)
        if refused is not None:
            return refused
    else:
        body = request.get_json(force=True)
    raw_name = body.get("model") if isinstance(body, dict) else None
    model_name = raw_name.strip() if isinstance(raw_name, str) else ""
    if not model_name:
        return route.error("model is required", 400)
    if route.early is not None:
        answered = route.early(body, model_name)
        if answered is not None:
            return answered

    # Cluster: a model shared across nodes goes to the least busy one first.
    from api.cluster_library import route_model_request
    model_name, forwarded = route_model_request(model_name, body)
    if forwarded is not None:
        return forwarded

    # A speech model on a text route, or the other way round: refused before
    # it is started for nothing.
    refusal = _kind_refusal(route, model_name)
    if refusal:
        return route.error(refusal, 422)

    inst, err = _ensure_model_running(model_name, **route.ensure_kwargs())
    if err:
        return route.model_error(err)
    if route.check is not None:
        refusal = route.check(inst, model_name)
        if refusal:
            return route.error(refusal, 422)

    # Before the wait, so a bad PDF is refused without waiting for a load.
    try:
        log_body, upstream_json = route.prepare(body, inst)
    except _BadRequest as e:
        return route.error(str(e), 400)

    inst_id = inst["id"]
    host = inst.get("_server_host", "localhost")
    port = inst.get("_server_port") or inst.get("_internal_port") or inst["port"]
    # A model that was just started or woken may still be loading: wait, so
    # the request isn't lost to a refused connection.
    if inst.get("status") != "healthy":
        if not _wait_for_model_ready(host, port, load_timeout_for(inst)):
            return route.error("model launched but did not become healthy in time", 500)
        _mark_loaded(inst_id)
    stream = route.stream(log_body)

    # A local slot, or a peer with room (work-stealing). Before logging, so a
    # request that moves to a peer isn't logged here.
    gate = get_gate(inst_id)
    if gate:
        from api.cluster import acquire_or_overflow, rejection_status
        acquired, overflow, reason = acquire_or_overflow(gate, model_name)
        if overflow is not None:
            return overflow
        if not acquired:
            status, msg = rejection_status(reason)
            return route.error(msg, status)
    gate = track_inflight(inst_id, gate)

    call = _Call(route, inst, model_name, upstream_json, gate, host, port)
    streamed = False
    try:
        call.handle = record_request(log_body, endpoint=route.endpoint,
                                     path=request.path, inst_id=inst_id, model=model_name)
        response, streamed = route.forward(call, stream)
        if route.log_returns and not streamed:
            from core.cluster import get_node_id
            logger.info("%s: handler returning node=%s inst=%s thread=%d",
                        route.endpoint, get_node_id(), inst_id, threading.get_ident())
        return response
    except Exception as e:
        if call.handle:
            call.handle.set_error(500, str(e))
        return route.error(str(e), 500)
    finally:
        # A stream frees its slot and finalizes its log when it ends.
        if not streamed:
            gate.release()
            if call.handle:
                finalize_async(call.handle, streamed=False)


def _library_kind(m: dict | None) -> str:
    """What a library entry holds: its engine's kind, text when none says."""
    return (m or {}).get("kind") or "text"


def _kind_refusal(route: _Route, model_name: str) -> str | None:
    """Why this node's model by that name can't be served on this route, or
    None (a model this node doesn't have is left to the usual lookup)."""
    m = _find_model_by_name(model_name)
    if m is None:
        return None
    kind = _library_kind(m)
    if kind == route.kind:
        return None
    if route.kind != "text":
        return f"model '{model_name}' is not a {route.kind} model"
    if kind == "speech-to-text":
        return f"model '{model_name}' is a speech-to-text model; send audio to /v1/audio/transcriptions"
    return f"model '{model_name}' is a {kind} model, not a text model"


def _generation_check(what: str):
    """Refuse the models that don't generate text: embedding and decision models."""
    def check(inst: dict, model_name: str):
        if inst.get("config", {}).get("embedding_model"):
            return f"model '{model_name}' is embedding-only and cannot {what}"
        if model_decision_type(inst.get("model_path", "")):
            return _decision_only_message(model_name)
        return None
    return check


# --- Ollama: /api/chat, /api/generate ---------------------------------------

def _ollama_prepare(body: dict, inst: dict):
    """The Ollama body as the OpenAI chat body llama-server takes. The client's
    body is what the log records. PDFs in images[] are rewritten to text or
    image_url blocks first: llama-server has no PDF support."""
    from api.cluster import effective_inference_config
    from core.pdf_input import PDFError
    config = inst.get("config", {})
    try:
        openai_body = _translate_to_openai(body, pdf_config=config)
        openai_body = _expand_pdf_in_openai_body(openai_body, config)
    except (_PDFExpansionError, PDFError) as e:
        raise _BadRequest(str(e))
    openai_body = ollama_think_to_openai(body, openai_body)
    inference_config = effective_inference_config(inst)
    openai_body = apply_proxy_sampling_overrides(openai_body, inference_config)
    openai_body = apply_openai_thinking(openai_body, inference_config)
    # Token limits after thinking (see core/token_limits.py). Ollama's own
    # options.num_predict became max_tokens in _translate_to_openai, so a
    # client that set it counts as choosing its cap.
    openai_body = apply_openai_chat_token_limits(openai_body, inference_config)
    return body, upstream_body(openai_body, inst)


def _ollama_stream(body: dict) -> bool:
    # Ollama streams unless told not to; ?stream=false wins over the body.
    if request.args.get("stream", "").lower() in ("false", "0", "no"):
        return False
    return body.get("stream", True)


def _ollama_forwarder(mode: str):
    def forward(call: _Call, stream: bool):
        if stream:
            def _gated_stream():
                try:
                    yield from _stream_llamaman(call.host, call.port, call.upstream_json,
                                                call.model_name, mode, inst_id=call.inst_id,
                                                handle=call.handle)
                finally:
                    call.gate.release()
                    if call.handle:
                        call.handle.finalize(streamed=True)
            return Response(_gated_stream(), mimetype="application/x-ndjson"), True
        try:
            result = _proxy_non_streaming(call.host, call.port, call.upstream_json,
                                          call.model_name, mode, inst_id=call.inst_id,
                                          handle=call.handle)
        except _UpstreamError as e:
            if call.handle:
                call.handle.set_error(e.status, e.message)
            return call.route.error(e.message, e.status), False
        return jsonify(result), False
    return forward


def _ollama_generate_unload(body: dict, model_name: str):
    """Ollama's unload call (keep_alive 0, no prompt): answered at once."""
    if body.get("keep_alive") == 0 and not body.get("prompt"):
        return jsonify({
            "model": model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "response": "",
            "done": True,
        })
    return None


_OLLAMA_CHAT = _Route(endpoint="ollama_chat", family="ollama", prepare=_ollama_prepare,
                      forward=_ollama_forwarder("chat"), stream=_ollama_stream,
                      check=_generation_check("handle chat completions"), log_returns=True)
_OLLAMA_GENERATE = _Route(endpoint="ollama_generate", family="ollama", prepare=_ollama_prepare,
                          forward=_ollama_forwarder("generate"), stream=_ollama_stream,
                          check=_generation_check("handle chat completions"),
                          early=_ollama_generate_unload, log_returns=True)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@bp.route("/api/tags", methods=["GET"])
def llamaman_tags():
    from api.cluster_library import advertise_tag, ollama_remote_entry, self_tag, tagged
    # The Ollama API serves text models only: speech models aren't listed.
    models = [m for m in _advertised_library() if _library_kind(m) == "text"]
    entries = [_llamaman_model_entry(m) for m in models]
    if advertise_tag():
        for e in entries:
            e["name"] = e["model"] = tagged(e["name"], self_tag())
    taken = {e["name"].lower() for e in entries}
    entries.extend(_remote_library_entries(taken, ollama_remote_entry, text_only=True))
    entries.extend(_cluster_group_entries(taken, _llamaman_group_entry))
    return jsonify({"models": entries})


@bp.route("/api/version", methods=["GET"])
def llamaman_version():
    return jsonify({"version": VERSION})


def _effective_ctx_for_model(model_path: str, gguf_meta: dict) -> int:
    """Resolve the context size a client would actually get for this model:
    a running instance's runtime ctx wins, then the saved preset, then the
    model's trained context_length from GGUF metadata. When the model is a
    member of a cluster share_queue_group, the group-wide min caps the result
    so /api/show by file-name and by group-name agree on one safe number."""
    base = 0
    group_name = ""
    with instances_lock:
        for inst in instances.values():
            if not _inst_runs_file(inst, model_path):
                continue
            if inst.get("status") in ("stopped", "stopping"):
                continue
            cfg = inst.get("config") or {}
            if not group_name:
                group_name = (cfg.get("share_queue_group") or "").strip()
            if not base:
                ctx = cfg.get("ctx_size")
                if ctx:
                    try:
                        base = int(ctx)
                    except (TypeError, ValueError):
                        pass
            if base and group_name:
                break
    if not base or not group_name:
        try:
            preset = get_storage().get_preset(model_path) or {}
        except Exception:
            preset = {}
        if not group_name:
            group_name = (preset.get("share_queue_group") or "").strip()
        if not base:
            ctx = preset.get("ctx_size")
            if ctx:
                try:
                    base = int(ctx)
                except (TypeError, ValueError):
                    pass
    if not base:
        arch = (gguf_meta.get("general.architecture") or "").strip()
        if arch:
            try:
                base = int(gguf_meta.get(f"{arch}.context_length") or 0)
            except (TypeError, ValueError):
                pass
    if group_name:
        group_min, _label = _group_effective_ctx(group_name)
        if group_min:
            return min(base, group_min) if base else group_min
    return base


@bp.route("/api/show", methods=["POST"])
def llamaman_show():
    body = request.get_json(force=True)
    model_name = body.get("model", body.get("name", "")).strip()
    # Another node's model (or name@node) is described by that node.
    from api.cluster_library import route_model_request
    model_name, forwarded = route_model_request(model_name, body, groups=False)
    if forwarded is not None:
        return forwarded
    model = _find_model_by_name(model_name)
    if _library_kind(model) != "text":
        return jsonify({"error": f"model '{model_name}' is a {_library_kind(model)} model; "
                                 "the Ollama API serves text models only"}), 422
    # A share_queue_group name wins over a file it only partially matches, the
    # same rule the request path follows (_ensure_model_running): asked for
    # "humanizer-12b", a node holding humanizer-12b-Q8_0.gguf must describe the
    # group that serves the request, not its own idle file's trained context.
    # A pretty name or a file named exactly that still wins.
    from core.model_alias import resolve_to_path
    if not resolve_to_path(model_name) and not _names_file_exactly(model, model_name):
        group_model = _resolve_group_to_local_model(model_name)
        if group_model is not None:
            model = group_model
        elif _group_effective_ctx(model_name)[0]:
            model = None   # peer-only group: answered below from its members
    if model is None:
        # Peer-only group: no local file to read GGUF from, but the peer's
        # instance state (via cluster snapshot) or the preset row (shared DB)
        # still tells us the runtime ctx. Serve a degraded response with the
        # min-ctx across live members instead of 404'ing; only the GGUF-derived
        # polish fields (arch/param count/template) come back blank.
        group_min, capping_label = _group_effective_ctx(model_name)
        if group_min:
            details = _details_from_peer_group_member(model_name)
            arch = details["family"]
            model_info = {
                "general.architecture": arch,
                f"{arch}.context_length": group_min,
            }
            return jsonify({
                # "cluster:" prefix (never a peer's real path) so a client that
                # tries to reopen the path can't be misled into thinking it's a
                # local file. Non-standard but harmless - clients read `template`
                # and `model_info`, not the modelfile string itself.
                "modelfile": f"FROM cluster:{model_name}",
                "parameters": "",
                "template": "",
                "details": details,
                "model_info": model_info,
                "capped_by": capping_label,
            })
        return jsonify({"error": f"model '{model_name}' not found"}), 404

    entry = _llamaman_model_entry(model)
    gguf_meta = _gguf_meta_for(model["path"], model.get("type"))
    arch = (gguf_meta.get("general.architecture") or "").strip()

    # model_info mirrors the GGUF header, but we override <arch>.context_length
    # to the size a client would actually get (preset cap or running instance
    # ctx) so callers like hermes don't read the trained max and over-allocate.
    model_info = dict(gguf_meta)
    effective_ctx = _effective_ctx_for_model(model["path"], gguf_meta)
    if arch and effective_ctx:
        model_info[f"{arch}.context_length"] = effective_ctx
    if "general.architecture" not in model_info:
        model_info["general.architecture"] = entry["details"]["family"]

    template = gguf_meta.get("tokenizer.chat_template", "") or ""

    return jsonify({
        "modelfile": f"FROM {model['path']}",
        "parameters": "",
        "template": template,
        "details": entry["details"],
        "model_info": model_info,
    })


@bp.route("/api/ps", methods=["GET"])
def llamaman_ps():
    return jsonify({"models": _list_loaded_models()})


@bp.route("/api/chat", methods=["POST"])
def llamaman_chat():
    return _serve(_OLLAMA_CHAT)


@bp.route("/api/generate", methods=["POST"])
def llamaman_generate():
    return _serve(_OLLAMA_GENERATE)


def _openai_model_entry(m: dict) -> dict:
    """Build a /v1/models entry. The OpenAI Model object proper is just
    id/object/created/owned_by; context window has no place in the spec. We add
    the two non-standard fields the OpenAI-compatible ecosystem actually reads -
    `context_length` (OpenRouter) and `max_model_len` (vLLM) - set to the
    *effective* runtime cap a client would get (running instance > preset > GGUF
    trained max), matching what /api/show publishes. Omitted when unknown so we
    never advertise a bogus 0."""
    from core.model_alias import pretty_name_for_path
    path = m["path"]
    entry = {
        "id": pretty_name_for_path(path) or model_name_from_path(path),
        "object": "model",
        "created": int(Path(path).stat().st_mtime) if Path(path).exists() else 0,
        "owned_by": "local",
    }
    gguf_meta = _gguf_meta_for(path, m.get("type"))
    ctx = _effective_ctx_for_model(path, gguf_meta)
    if ctx > 0:
        entry["context_length"] = ctx
        entry["max_model_len"] = ctx
    return entry


def _openai_group_entry(group: dict) -> dict:
    """/v1/models entry for a cluster share-queue alias. `owned_by` is "cluster"
    to distinguish it from a node-local file. Effective context comes from the
    local rep's file+overrides when a member runs on this node; otherwise it
    comes from the group-wide min across live members in shared storage (peer
    snapshot + preset), so an OpenAI client hitting a node with no local
    member still sees the truthful runtime cap instead of falling back to its
    own default (a client with a 128k built-in guess otherwise silently
    over-allocates against a 64k deployment)."""
    name = group["name"]
    path = group.get("path")
    has_local = bool(path) and Path(path).exists()
    entry = {
        "id": name,
        "object": "model",
        "created": int(Path(path).stat().st_mtime) if has_local else 0,
        "owned_by": "cluster",
    }
    if has_local:
        ctx = _effective_ctx_for_model(path, _gguf_meta_for(path, "gguf"))
    else:
        ctx, _label = _group_effective_ctx(name)
        ctx = ctx or 0
    if ctx and ctx > 0:
        entry["context_length"] = ctx
        entry["max_model_len"] = ctx
    return entry


def _with_anthropic_fields(entry: dict) -> dict:
    """An OpenAI model entry that an Anthropic client can read too (#201):
    Anthropic's names for the same facts, next to OpenAI's. Each SDK reads its
    own fields and ignores the rest."""
    created = entry.get("created") or 0
    entry["type"] = "model"
    entry["display_name"] = entry["id"]
    entry["created_at"] = datetime.fromtimestamp(created, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if entry.get("context_length"):
        entry["max_input_tokens"] = entry["context_length"]
    return entry


def _v1_model_entries() -> list[dict]:
    from api.cluster_library import advertise_tag, openai_remote_entry, self_tag, tagged
    models = _advertised_library()
    data = [_openai_model_entry(m) for m in models]
    if advertise_tag():
        for e in data:
            e["id"] = tagged(e["id"], self_tag())
    taken = {e["id"].lower() for e in data}
    data.extend(_remote_library_entries(taken, openai_remote_entry))
    data.extend(_cluster_group_entries(taken, _openai_group_entry))
    return [_with_anthropic_fields(e) for e in data]


@bp.route("/v1/models", methods=["GET"])
def llamaman_v1_models():
    data = _v1_model_entries()
    # OpenAI's list, with Anthropic's paging fields: it is all one page.
    return jsonify({"object": "list", "data": data, "has_more": False,
                    "first_id": data[0]["id"] if data else None,
                    "last_id": data[-1]["id"] if data else None})


@bp.route("/v1/models/<path:model_id>", methods=["GET"])
def llamaman_v1_model(model_id: str):
    for entry in _v1_model_entries():
        if entry["id"] == model_id:
            return jsonify(entry)
    # A GET has no path of its own to go by: the Anthropic SDK always sends
    # anthropic-version.
    family = "anthropic" if request.headers.get("anthropic-version") else "openai"
    return jsonify(error_payload(family, f"model '{model_id}' not found", 404)), 404


def _extract_completion_text(data) -> str:
    """Generated text from a non-streaming completion response, across all three
    shapes: OpenAI legacy (choices[].text), chat (choices[].message.content),
    llama.cpp native (top-level content)."""
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        c0 = choices[0]
        if isinstance(c0.get("text"), str):
            return c0["text"]
        msg = c0.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"]
    if isinstance(data.get("content"), str):
        return data["content"]
    return ""


def _completion_usage(data) -> dict | None:
    """Usage from a completion response: OpenAI `usage`, else llama.cpp native
    token counts mapped to the OpenAI shape."""
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if isinstance(usage, dict):
        return usage
    tp, te = data.get("tokens_predicted"), data.get("tokens_evaluated")
    if isinstance(tp, int) or isinstance(te, int):
        return {"completion_tokens": tp or 0, "prompt_tokens": te or 0,
                "total_tokens": (tp or 0) + (te or 0)}
    return None


def _decision_only_message(model_name: str) -> str:
    return (f"model '{model_name}' is a decision model: it answers typed questions "
            "on /v1/systemone and does not generate text")


# --- OpenAI-shaped routes: chat, completions, System One, embeddings, rerank ---

def _relay_openai_stream(call: _Call, resp, mimetype: str):
    """Relay an SSE stream as it arrives, with loop detection, then free the
    slot and finalize the log when it ends (or the client goes away)."""
    inst_id, handle, model_name = call.inst_id, call.handle, call.model_name
    # Attached outside the generator so an attach failure surfaces at once,
    # and the extractor and buffer live for the whole stream (same pattern as
    # proxy/__init__.py's sidecar).
    loop_buf = _loop_detect_attach(inst_id, call.inst.get("config", {}))
    extractor = _LoopDetectSSEExtractor() if loop_buf is not None else None
    # An Anthropic stream is ended in its own events, so follow its blocks.
    tracker = (_LoopDetectAnthropicTracker()
               if loop_buf is not None and call.route.family == "anthropic" else None)

    def _relay():
        acc = SSEAccumulator() if handle else None
        try:
            for chunk in iter_response_chunks(resp):
                if acc is not None and acc.feed(chunk):
                    handle.mark_first_token()
                yield chunk
                # Loop detected: send the family's end and stop relaying;
                # the finally closes upstream, which stops llama-server.
                if loop_buf is not None and extractor is not None and chunk:
                    try:
                        if tracker is not None:
                            tracker.feed(chunk)
                        new_text = extractor.extract(chunk)
                        if new_text and _loop_detect_feed(loop_buf, new_text):
                            try:
                                yield (_loop_detect_anthropic_terminator(tracker) if tracker is not None
                                       else _loop_detect_openai_terminator(model_name))
                            except Exception as e:
                                logger.warning("loop_detect: terminator emit failed: %s", e)
                            break
                    except Exception as e:
                        logger.warning("loop_detect: fork in %s failed: %s", call.route.endpoint, e)
        finally:
            resp.close()
            _loop_detect_detach(loop_buf)
            call.gate.release()
            # No token counts from a relayed stream, but the request counts.
            _touch_instance(inst_id)
            update_instance_stats(inst_id)
            if handle:
                text, usage = acc.finish() if acc else ("", None)
                handle.set_response(text=text, usage=usage, status_code=resp.status_code)
                handle.finalize(streamed=True)

    return Response(_relay(), mimetype=mimetype, headers={"Cache-Control": "no-cache"})


def _anthropic_upstream_error(call: _Call, resp):
    """An upstream error on an Anthropic route: its status, in Anthropic's
    shape, whatever shape the engine answered in."""
    _touch_instance(call.inst_id)
    status, message = _upstream_failure(resp)
    if call.handle:
        call.handle.set_error(status, message[:500])
    return call.route.error(message, status)


def _openai_answer(call: _Call, resp, t_start: float, log_text: Callable, usage_of: Callable):
    """A non-streamed upstream answer, passed on with its status."""
    inst_id, handle = call.inst_id, call.handle
    if call.route.family == "anthropic" and resp.status_code >= 400:
        return _anthropic_upstream_error(call, resp)
    _touch_instance(inst_id)
    try:
        data = resp.json()
    except ValueError:
        # Not JSON (e.g. an older llama-server's plain 404): passed on as an
        # error with its status, 502 when it claimed success.
        text = resp.text or f"upstream returned {resp.status_code}"
        status = resp.status_code if resp.status_code >= 400 else 502
        if handle:
            handle.set_error(status, text[:500])
        return call.route.error(text, status)
    usage = usage_of(data)
    c_tokens = usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0
    elapsed = time.monotonic() - t_start
    tps = c_tokens / elapsed if c_tokens and elapsed > 0 else None
    update_instance_stats(inst_id, tokens_per_sec=tps)
    if handle:
        handle.set_response(text=log_text(data), usage=usage, status_code=resp.status_code)
        handle.set_metrics(tokens_per_sec=tps)
    return jsonify(data), resp.status_code


def _openai_forwarder(upstream_path: str, log_text: Callable, usage_of: Callable, *,
                      upstream_mimetype: bool = False, unreachable_status: int | None = None):
    """Step 8 for an OpenAI-shaped route: forward the body to `upstream_path`
    unchanged in shape. `upstream_mimetype`: a stream keeps the upstream's
    content type. `unreachable_status`: answer a dead worker with this status
    instead of the usual 500."""
    def forward(call: _Call, stream: bool):
        t_start = time.monotonic()
        try:
            resp = request_local_worker(
                f"http://{call.host}:{call.port}{upstream_path}",
                json=call.upstream_json, **({"stream": True} if stream else {}))
        except Exception as e:
            # A dead worker: move its queued requests to a peer that can serve them.
            _report_local_worker_unreachable(call.inst_id, e)
            if unreachable_status is None:
                raise
            if call.handle:
                call.handle.set_error(unreachable_status, str(e))
            return call.route.error(str(e), unreachable_status), False
        if stream and call.route.family == "anthropic" and resp.status_code >= 400:
            # Not a 200 stream: the Anthropic SDK reads an error from the
            # status, before any event.
            try:
                return _anthropic_upstream_error(call, resp), False
            finally:
                resp.close()
        if stream:
            mimetype = "text/event-stream"
            if upstream_mimetype:
                mimetype = (resp.headers.get("Content-Type") or mimetype).split(";")[0].strip() or mimetype
            try:
                return _relay_openai_stream(call, resp, mimetype), True
            except Exception:
                resp.close()   # the relay never started, so nothing else will
                raise
        try:
            return _openai_answer(call, resp, t_start, log_text, usage_of), False
        finally:
            resp.close()
    return forward


def _openai_stream(body: dict) -> bool:
    return bool(body.get("stream", False))


def _openai_chat_prepare(body: dict, inst: dict):
    """PDF payloads rewritten (llama-server doesn't take them; a no-op with PDF
    input off), then sampling overrides, thinking and token limits."""
    from api.cluster import effective_inference_config
    from core.pdf_input import PDFError
    try:
        body = _expand_pdf_in_openai_body(body, inst.get("config", {}))
    except (_PDFExpansionError, PDFError) as e:
        raise _BadRequest(str(e))
    inference_config = effective_inference_config(inst)
    body = apply_proxy_sampling_overrides(body, inference_config)
    body = apply_openai_thinking(body, inference_config)
    body = apply_openai_chat_token_limits(body, inference_config)
    return body, upstream_body(body, inst)


def _completion_prepare(write_key: str):
    """Sampling overrides and a token cap (a raw prompt has no chat template).
    llama.cpp's native parser takes n_predict and falls back to max_tokens,
    n_predict winning, so the native endpoint writes n_predict (see
    core/token_limits.py)."""
    def prepare(body: dict, inst: dict):
        from api.cluster import effective_inference_config
        inference_config = effective_inference_config(inst)
        body = apply_proxy_sampling_overrides(body, inference_config)
        body = apply_completions_token_limits(body, inference_config, write_key=write_key)
        return body, upstream_body(body, inst)
    return prepare


def _as_sent(body: dict, inst: dict):
    """Forwarded as sent, with only the engine's model name."""
    return body, upstream_body(body, inst)


def _chat_reply_text(data) -> str:
    choices = data.get("choices") or []
    msg = (choices[0].get("message") if choices else {}) or {}
    return msg.get("content") or ""


def _decision_answers_text(data) -> str:
    if isinstance(data, dict):
        return json.dumps(data.get("answers") or data.get("error") or {}, ensure_ascii=False)
    return _extract_completion_text(data)


def _json_text(data) -> str:
    return json.dumps(data, separators=(",", ":"))


def _json_usage(data):
    # A TEI-style rerank ("texts" in the request) answers with a bare list.
    return data.get("usage") if isinstance(data, dict) else None


def _embedding_check(inst: dict, model_name: str):
    if not inst.get("config", {}).get("embedding_model"):
        return f"model '{model_name}' is not configured as an embedding model"
    return None


_OPENAI_CHAT = _Route(
    endpoint="openai_chat", family="openai", prepare=_openai_chat_prepare, stream=_openai_stream,
    forward=_openai_forwarder("/v1/chat/completions", _chat_reply_text,
                              lambda data: data.get("usage", {})),
    check=_generation_check("handle chat completions"), log_returns=True)

# The raw completion endpoints: the body goes to llama-server unchanged in
# shape (no chat template, no schema translation); it serves them natively.
_OPENAI_COMPLETIONS = _Route(
    endpoint="openai_completions", family="openai", prepare=_completion_prepare("max_tokens"),
    stream=_openai_stream, check=_generation_check("generate completions"),
    forward=_openai_forwarder("/v1/completions", _extract_completion_text, _completion_usage,
                              upstream_mimetype=True))
_LLAMACPP_COMPLETION = _Route(
    endpoint="llamacpp_completion", family="openai", prepare=_completion_prepare("n_predict"),
    stream=_openai_stream, check=_generation_check("generate completions"),
    forward=_openai_forwarder("/completion", _extract_completion_text, _completion_usage,
                              upstream_mimetype=True))

# Decision models: no sampling overrides and no model-kind check (llama-server
# answers 501 for a model that isn't a decision model); the log records the
# answers.
_SYSTEMONE = _Route(
    endpoint="systemone", family="openai", prepare=_as_sent, stream=_openai_stream,
    forward=_openai_forwarder("/v1/systemone", _decision_answers_text, _completion_usage,
                              upstream_mimetype=True))

# Never streamed. A dead worker is a 502 here, as before (#182 kept it).
_EMBEDDINGS = _Route(
    endpoint="openai_embed", family="openai", prepare=_as_sent, check=_embedding_check,
    forward=_openai_forwarder("/v1/embeddings", _json_text, _json_usage, unreachable_status=502))
# No llamaman-side check that the instance is a reranker: llama-server answers
# 501 with its own message when it isn't, and that is passed on.
_RERANK = _Route(
    endpoint="rerank", family="openai", prepare=_as_sent,
    forward=_openai_forwarder("/v1/rerank", _json_text, _json_usage, unreachable_status=502))


# --- Speech to text: /v1/audio/transcriptions, /v1/audio/translations ------
# OpenAI's multipart upload (file, model, language, prompt, response_format,
# temperature) through the same pipeline. The raw body is cached before the
# form is read, so a peer gets the upload byte for byte
# (cluster_library._upload_as_sent). The log records the form and the file's
# name and size, never the audio.

_AUDIO_FORMATS = {"json": "application/json", "verbose_json": "application/json",
                  "text": "text/plain", "srt": "application/x-subrip", "vtt": "text/vtt"}


def _memory_stream(*_args, **_kwargs) -> BytesIO:
    return BytesIO()


class _InMemoryFormDataParser(FormDataParser):
    """Werkzeug's form parser with every file part kept in memory: its own
    writes a file over 500 KB to a temp file on disk, and recordings stay off
    the disk. The whole upload is in memory already, capped by the limit."""

    def __init__(self, **kwargs):
        super().__init__(**{**kwargs, "stream_factory": _memory_stream})


def _audio_body(route: _Route):
    from werkzeug.exceptions import RequestEntityTooLarge
    # Before the form is first read, here or when it is sent on to another
    # node (api/cluster_library._upload_as_sent).
    request.form_data_parser_class = _InMemoryFormDataParser
    limit_mb = rs.audio_upload_max_mb()
    limit = limit_mb * 1024 * 1024
    too_big = route.error(f"the upload is larger than {limit_mb} MB, the audio upload limit", 413)
    if request.content_length is not None and request.content_length > limit:
        return None, too_big
    # An upload sent without a length (chunked) is read up to one byte past
    # the limit: Werkzeug stops there without an error, so a longer read is
    # the sign it was too big.
    request.max_content_length = limit + 1
    try:
        if len(request.get_data(cache=True)) > limit:
            return None, too_big
        form, files = request.form, request.files
    except RequestEntityTooLarge:
        return None, too_big
    upload = files.get("file")
    if upload is None:
        return None, route.error("file is required: the audio, sent as multipart/form-data", 400)
    fmt = (form.get("response_format") or "json").strip()
    if fmt not in _AUDIO_FORMATS:
        return None, route.error(f"response_format must be one of {', '.join(_AUDIO_FORMATS)}", 400)
    audio = upload.read()
    name = upload.filename or "audio"
    body = form.to_dict()
    body["file"] = {"name": name, "size": len(audio), "sha256": hashlib.sha256(audio).hexdigest()}
    body["_audio"] = (name, audio, upload.mimetype or "application/octet-stream")
    return body, None


def _audio_prepare(task: str):
    """The form as the engine's server takes it (core.engines Engine.audio_upstream),
    and the body to log: the same without the audio."""
    def prepare(body: dict, inst: dict):
        from core.engines import get_engine
        fields = {k: v for k, v in body.items() if k not in ("model", "file", "_audio")}
        path, fields = get_engine(inst.get("config"), inst.get("model_path")).audio_upstream(task, fields)
        log_body = {k: v for k, v in body.items() if k != "_audio"}
        return log_body, {"path": path, "fields": fields, "audio": body["_audio"]}
    return prepare


def _audio_forward(call: _Call, stream: bool):
    from urllib3 import encode_multipart_formdata
    up = call.upstream_json
    data, content_type = encode_multipart_formdata([*up["fields"].items(), ("file", up["audio"])])
    try:
        resp = request_local_worker(f"http://{call.host}:{call.port}{up['path']}",
                                    data=data, headers={"Content-Type": content_type})
    except Exception as e:
        _report_local_worker_unreachable(call.inst_id, e)
        if call.handle:
            call.handle.set_error(502, str(e))
        return call.route.error(str(e), 502), False
    try:
        return _audio_answer(call, resp, up["fields"].get("response_format") or "json"), False
    finally:
        resp.close()


def _audio_answer(call: _Call, resp, fmt: str):
    """The engine's answer, as it wrote it, in the format's content type
    (whisper-server labels text as HTML). The log gets the transcript."""
    _touch_instance(call.inst_id)
    update_instance_stats(call.inst_id)
    status = resp.status_code
    if status >= 400:
        try:
            data = resp.json()
        except ValueError:
            data = None
        msg = data.get("error") if isinstance(data, dict) else None
        msg = (msg if isinstance(msg, str) else "") or (resp.text or "").strip() or f"upstream returned {status}"
        # whisper-server answers 500 when ffmpeg can't read the upload: the
        # client's file is the problem, not the server.
        if status == 500 and "ffmpeg" in msg.lower():
            status, msg = 400, f"the file is not audio the model can read ({msg})"
        if call.handle:
            call.handle.set_error(status, msg[:500])
        return call.route.error(msg, status)
    if _AUDIO_FORMATS[fmt] == "application/json":
        try:
            text = (resp.json() or {}).get("text") or ""
        except (ValueError, AttributeError):
            if call.handle:
                call.handle.set_error(502, "the model's answer is not JSON")
            return call.route.error("the model's answer is not JSON", 502)
    else:
        text = resp.text
    if call.handle:
        call.handle.set_response(text=text, usage=None, status_code=status)
    return Response(resp.content, status=status, mimetype=_AUDIO_FORMATS[fmt])


_AUDIO_TRANSCRIPTIONS = _Route(
    endpoint="openai_transcription", family="openai", kind="speech-to-text", parse=_audio_body,
    prepare=_audio_prepare("transcriptions"), forward=_audio_forward)
_AUDIO_TRANSLATIONS = _Route(
    endpoint="openai_translation", family="openai", kind="speech-to-text", parse=_audio_body,
    prepare=_audio_prepare("translations"), forward=_audio_forward)


# --- Anthropic: /v1/messages, /v1/messages/count_tokens ----------------------
# llama-server and Strata serve the Messages API themselves, so the body goes
# as sent, with sampling overrides, Thinking and token limits on Anthropic's
# own fields.

def _anthropic_prepare(body: dict, inst: dict):
    from api.cluster import effective_inference_config
    inference_config = effective_inference_config(inst)
    body = apply_anthropic_sampling_overrides(body, inference_config)
    body = apply_anthropic_thinking(body, inference_config)
    # After thinking, as on the proxy port: token limits read whether the
    # client turned thinking on.
    body = apply_anthropic_token_limits(body, inference_config)
    return body, upstream_body(body, inst)


def _anthropic_reply_text(data) -> str:
    blocks = data.get("content") if isinstance(data, dict) else None
    return "".join(b.get("text") or "" for b in blocks or []
                   if isinstance(b, dict) and b.get("type") == "text")


def _anthropic_usage(data):
    return normalize_usage(data.get("usage")) if isinstance(data, dict) else None


_ANTHROPIC_MESSAGES = _Route(
    endpoint="anthropic_messages", family="anthropic", prepare=_anthropic_prepare,
    stream=_openai_stream, check=_generation_check("handle messages"), log_returns=True,
    forward=_openai_forwarder("/v1/messages", _anthropic_reply_text, _anthropic_usage))
_ANTHROPIC_COUNT_TOKENS = _Route(
    endpoint="anthropic_count_tokens", family="anthropic", prepare=_as_sent,
    forward=_openai_forwarder("/v1/messages/count_tokens", _json_text, _json_usage,
                              unreachable_status=502))


@bp.route("/v1/messages", methods=["POST"])
def llamaman_v1_messages():
    return _serve(_ANTHROPIC_MESSAGES)


@bp.route("/v1/messages/count_tokens", methods=["POST"])
def llamaman_v1_messages_count_tokens():
    return _serve(_ANTHROPIC_COUNT_TOKENS)


@bp.route("/v1/chat/completions", methods=["POST"])
def llamaman_v1_chat():
    return _serve(_OPENAI_CHAT)


@bp.route("/v1/completions", methods=["POST"])
def llamaman_v1_completions():
    """OpenAI legacy text completions."""
    return _serve(_OPENAI_COMPLETIONS)


@bp.route("/v1/systemone", methods=["POST"])
def llamaman_v1_systemone():
    """Decision models (System One API: typed questions answered with
    probabilities)."""
    return _serve(_SYSTEMONE)


@bp.route("/completion", methods=["POST"])
def llamaman_completion():
    """llama.cpp-native completion."""
    return _serve(_LLAMACPP_COMPLETION)


@bp.route("/v1/embeddings", methods=["POST"])
def llamaman_v1_embeddings():
    return _serve(_EMBEDDINGS)


@bp.route("/v1/rerank", methods=["POST"])
@bp.route("/v1/reranking", methods=["POST"])
@bp.route("/rerank", methods=["POST"])
def llamaman_rerank():
    """Rerank (Cohere / Jina style: model, query, documents, top_n), as
    llama-server serves it when started with --reranking. All three paths
    llama-server registers go to its /v1/rerank."""
    return _serve(_RERANK)


@bp.route("/v1/audio/transcriptions", methods=["POST"])
def llamaman_v1_audio_transcriptions():
    return _serve(_AUDIO_TRANSCRIPTIONS)


@bp.route("/v1/audio/translations", methods=["POST"])
def llamaman_v1_audio_translations():
    """Speech in any language as English text."""
    return _serve(_AUDIO_TRANSLATIONS)


def _touch_instance(inst_id: str):
    """Update the last-request timestamp so idle timeout doesn't kill active models."""
    with instances_lock:
        inst = instances.get(inst_id)
        if inst:
            inst["_last_request_at"] = time.time()
