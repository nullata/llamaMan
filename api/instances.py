# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import os
import threading
import time
import uuid

import requests as http_requests
from flask import Blueprint, Response, jsonify, request

from config import (
    INTERNAL_PORT_RANGE_END,
    INTERNAL_PORT_RANGE_START,
    LLAMA_CONTAINER_PREFIX,
    LOGS_DIR,
    PORT_RANGE_END,
    PORT_RANGE_START,
    logger,
)
from core import runtime_settings as rs
from core.gpu import get_vendor
from core.helpers import (
    build_llama_cmd, ensure_docker_network, find_available_port,
    get_docker_client, is_port_available,
    excluded_from_max_models, normalize_flash_attn,
    normalize_kv_unified, normalize_load_mode, normalize_reasoning_format,
    public_dict, read_log_file, resolve_llama_endpoint, stop_container,
    stream_log_file,
)
from core.dry_sampling import DRY_SAMPLER_KEYS, parse_dry_config
from core.engines import (
    DEFAULT_ENGINE, engine_name, get_engine, load_timeout_for, unknown_engine_error, validate_launch,
)
from core.loop_detect import LOOP_DETECT_KEYS, parse_loop_detect_config
from core.thinking import carry_thinking, parse_thinking_config, thinking_override
from core.token_limits import (
    TOKEN_LIMIT_KEYS, parse_token_limits_config, token_limits_active,
)
from core.perf import phase
from core.proxy_sampling import PROXY_SAMPLING_OVERRIDE_KEYS, parse_proxy_sampling_config, sampling_fields
from core.spec_decoding import DEFAULT_SPEC_TYPE, parse_spec_config
from core.loop_count import parse_loop_count
from core.multimodal import parse_mmproj_config
from core.state import (
    instances, instances_lock, save_state,
    _claim_is_live_for, _claim_is_pending, _end_claim, _finalize_claim, _new_claim,
    _stamp_claim,
)
from proxy import (
    create_gate, get_gate, remove_gate, refresh_gate,
    start_idle_proxy, stop_idle_proxy, inflight_count,
)
from storage import get_storage

bp = Blueprint("instances", __name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _browser_host() -> str:
    """The host name the browser used for this request (no port): what it
    will also use for an instance's own web page."""
    h = (request.headers.get("X-Forwarded-Host") or request.host or "").split(",")[0].strip()
    if h.startswith("["):
        return h[1:].split("]", 1)[0]
    return h.split(":", 1)[0] if h.count(":") == 1 else h


def _public_instance(inst: dict) -> dict:
    d = public_dict(inst)
    d["last_request_at"] = inst.get("_last_request_at")
    d["engine"] = engine_name(inst.get("config"), inst.get("model_path"))
    if inst.get("status") == "starting":
        stage = get_engine(inst.get("config"), inst.get("model_path")).load_stage(inst)
        if stage:
            d["load_stage"] = stage
    if inst.get("_internal_port") is not None:
        d["internal_port"] = inst.get("_internal_port")
    web_path = get_engine(inst.get("config"), inst.get("model_path")).web_ui_path(inst.get("config") or {})
    # The engine's own page, straight on the port its container publishes on
    # the host (the internal port behind llamaman's proxy, else the public
    # one) - not through llamaman's proxy.
    server_port = inst.get("_internal_port") if inst.get("_internal_port") is not None else inst.get("port")
    if web_path and server_port is not None:
        d["web_ui"] = {"port": int(server_port), "path": web_path}
    from proxy import inflight_count
    d["in_flight"] = inflight_count(inst["id"])
    gate = get_gate(inst["id"])
    if gate:
        d["queue"] = {
            "active": gate.active,
            "queued": gate.queued,
            "max_concurrent": gate.max_concurrent,
            "max_queue_depth": gate.max_queue_depth,
        }
    # Queue-group ctx summary: when this instance is in a share_queue_group AND
    # some other live member of that group has a smaller ctx, this instance's
    # extra headroom is unused - the group advertises the min so a client sizing
    # to it will fit any dispatch target. Surface that on the instance card so
    # the operator sees which peer is capping the group. Absent when there's no
    # group, no capping (this instance IS the min), or nothing to compare against.
    group = ((inst.get("config") or {}).get("share_queue_group") or "").strip()
    own_ctx_raw = (inst.get("config") or {}).get("ctx_size")
    try:
        own_ctx = int(own_ctx_raw) if own_ctx_raw else 0
    except (TypeError, ValueError):
        own_ctx = 0
    if group and own_ctx > 0:
        try:
            from api.llamaman import _group_effective_ctx
            group_min, capped_by = _group_effective_ctx(group)
        except Exception:
            group_min, capped_by = None, None
        if group_min and group_min < own_ctx and capped_by:
            d["queue_group_summary"] = {
                "group": group,
                "ctx": group_min,
                "capped_by": capped_by,
            }
    return d


def _merge_preset_into_config(model_path: str, config: dict) -> dict:
    """Overlay the latest saved preset onto an instance config."""
    from storage import get_storage

    merged = dict(config)
    from api.presets import resolve_preset_for_node
    from core.cluster import get_node_id
    from core.helpers import preset_path_for
    preset = resolve_preset_for_node(
        get_storage().get_preset(preset_path_for(model_path, config)) or {}, get_node_id())
    if preset:
        for key in (
            "n_gpu_layers",
            "n_cpu_moe_layers",
            "ctx_size",
            "threads",
            "threads_batch",
            "memory_limit",
            "parallel",
            "kv_unified",
            "batch_size",
            "ubatch_size",
            "extra_args",
            "flash_attn",
            "reasoning_format",
            "load_mode",
            "loop_count",
            "cache_type_k",
            "cache_type_v",
            "spec_enabled",
            "spec_type",
            "spec_draft_model",
            "spec_draft_n_max",
            "spec_draft_n_min",
            "spec_draft_p_split",
            "spec_draft_p_min",
            "mmproj_enabled",
            "mmproj_path",
            "mmproj_offload",
            "ple_path",
            "pdf_input_enabled",
            "pdf_extract_text_first",
            "pdf_dpi",
            "pdf_max_pages",
            "gpu_devices",
            "split_mode",
            "tensor_split",
            "idle_timeout_min",
            "max_concurrent",
            "max_queue_depth",
            "share_queue",
            "share_queue_group",
            "share_queue_fallback",
            "embedding_model",
            "exclude_from_max_models",
            "webui_enabled",
            "auto_restart_on_crash",
            # The overrides and the list of fields switched on (#232).
            *PROXY_SAMPLING_OVERRIDE_KEYS,
            # DRY sampler is baked into the container at launch (a sampler
            # flag, not something the proxy can retro-apply), so live-merging
            # it here only affects the NEXT relaunch. But it still has to be
            # in the whitelist so a restart picks up the current preset.
            *DRY_SAMPLER_KEYS,
            # Loop detection lives entirely proxy-side and is re-read from
            # inst["config"] on every request, so merging here IS effectively
            # live for the next request. In-flight streams keep their
            # TurnBuffer's snapshotted thresholds (safe: min_chunk / min_reps
            # captured at attach time).
            *LOOP_DETECT_KEYS,
            # Token limit overrides: proxy-side like the thinking override.
            # parse_token_limits_config always emits all three keys (None =
            # off), so a preset re-save clears a removed override here.
            *TOKEN_LIMIT_KEYS,
        ):
            if key in preset:
                merged[key] = preset[key]
        # Thinking override: proxy-side, read per request like loop detection.
        carry_thinking(merged, preset)
        engine = get_engine(config, model_path)
        for key in engine.option_keys:
            if key in preset:
                merged[key] = preset[key]
    # No-op for llama.cpp; e.g. keeps Strata's gate at 1 whatever the preset says.
    return get_engine(config, model_path).enforce_capabilities(merged, model_path)


def _parse_required_positive_int(body: dict, field_name: str) -> tuple[int | None, str | None]:
    raw = body.get(field_name)
    if raw in (None, ""):
        return None, f"{field_name} is required"
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None, f"{field_name} must be an integer"
    if value <= 0:
        return None, f"{field_name} must be greater than 0"
    return value, None


def _admin_ui_enforces_eviction() -> bool:
    from core.node_settings import effective_from_settings
    settings = get_storage().get_settings()
    return bool(effective_from_settings(settings, "admin_ui_enforce_max_models", False))


def _count_running_chat_instances(exclude_instance_id: str | None = None) -> int:
    # Sleeping instances still count against the cap: they retain the slot
    # claim their launcher made for that model's config. See the docstring on
    # llamaman._count_running_instances for the full rationale.
    with instances_lock:
        return sum(
            1 for inst in instances.values()
            if inst["id"] != exclude_instance_id
            and inst["status"] not in ("stopped",)
            and not excluded_from_max_models(inst.get("config"))
        )


def _would_ui_launch_exceed_limit(
    incoming_excluded: bool = False,
    exclude_instance_id: str | None = None,
) -> bool:
    if rs.max_models() <= 0 or incoming_excluded:
        return False
    return _count_running_chat_instances(exclude_instance_id=exclude_instance_id) >= rs.max_models()


def _get_lru_chat_instances(
    exclude_instance_id: str | None = None,
    ollama_managed_first: bool = False,
) -> list[dict]:
    with instances_lock:
        candidates = [
            inst for inst in instances.values()
            if inst["id"] != exclude_instance_id
            and inst["status"] not in ("stopped",)
            and not excluded_from_max_models(inst.get("config"))
            # A pending start-claim counts toward the limit but is never a
            # victim: evicting it mid-pull races the launcher's cleanup (#179).
            and not _claim_is_pending(inst)
        ]
    if ollama_managed_first:
        candidates.sort(key=lambda inst: (
            not inst.get("_llamaman_managed", False),
            inst.get("_last_request_at", inst.get("started_at", 0)),
        ))
    else:
        candidates.sort(key=lambda inst: inst.get("_last_request_at", inst.get("started_at", 0)))
    return candidates


def _evict_instances_for_ui_launch_if_needed(
    incoming_excluded: bool = False,
    exclude_instance_id: str | None = None,
) -> None:
    if rs.max_models() <= 0 or incoming_excluded:
        return

    total = _count_running_chat_instances(exclude_instance_id=exclude_instance_id)
    if total < rs.max_models():
        return

    to_free = total - rs.max_models() + 1
    freed = 0
    for victim in _get_lru_chat_instances(
        exclude_instance_id=exclude_instance_id,
        ollama_managed_first=True,
    ):
        if freed >= to_free:
            break
        logger.info(
            "ui: evicting %s (port %d) to make room (%d/%d total, max %d)",
            victim["model_name"], victim["port"], total - freed, total, rs.max_models(),
        )
        stop_instance_by_id(victim["id"])
        freed += 1


def wait_for_healthy(server_host: str, port: int, timeout: float = 120) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = http_requests.get(
                f"http://{server_host}:{port}/health",
                timeout=rs.health_check_timeout(),
            )
            if resp.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _start_log_relay(container, log_file: str) -> threading.Thread:
    """Start a daemon thread that streams container logs to a file (Option B)."""
    def _relay():
        try:
            with open(log_file, "a") as fh:
                for chunk in container.logs(stream=True, follow=True):
                    try:
                        fh.write(chunk.decode("utf-8", errors="replace"))
                        fh.flush()
                    except Exception:
                        break
        except Exception:
            pass

    t = threading.Thread(target=_relay, daemon=True)
    t.start()
    return t


def _resolve_gpu_devices(per_instance: str | None) -> str:
    """Resolve effective GPU device string.

    Priority: per-instance > global rs.gpu_devices() > empty (all).
    Returns a comma-separated string of device indices, or "" for all.

    The literal "all" (the UI placeholder text, which a user might type) is
    normalized to "" so it means all GPUs everywhere - both for device
    attachment and the instance card's GPU label.
    """
    effective = (per_instance or rs.gpu_devices() or "").strip()
    if effective.lower() == "all":
        return ""
    return effective


def _make_device_requests(gpu_devices: str | None):
    """Return Docker device_requests for CUDA GPU passthrough."""
    import docker
    effective = _resolve_gpu_devices(gpu_devices)
    if effective:
        device_ids = [d.strip() for d in effective.split(",") if d.strip()]
        return [docker.types.DeviceRequest(device_ids=device_ids, capabilities=[["gpu"]])]
    return [docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]])]


def _make_rocm_devices() -> list[str]:
    return ["/dev/kfd:/dev/kfd", "/dev/dri:/dev/dri"]


def _make_dri_devices(gpu_devices: str | None, vendor: str) -> list[str]:
    """All of /dev/dri, or with GPUs chosen only theirs (#171): Intel (SYCL) and
    Vulkan have no visible-devices variable numbered like llamaMan's GPUs.
    Raises ValueError for a choice that names no GPU on this node."""
    effective = _resolve_gpu_devices(gpu_devices)
    if not effective:
        return ["/dev/dri:/dev/dri"]
    parts = [p.strip() for p in effective.split(",") if p.strip()]
    if not all(p.isdigit() for p in parts):
        raise ValueError(f"GPU Devices must be GPU numbers, e.g. 0 or 0,1 (got '{effective}')")
    from core.gpu import dri_nodes
    nodes = dri_nodes(vendor, [int(p) for p in parts])
    if nodes is None:
        logger.warning("GPU Devices %s not applied: no GPUs listed in /sys/class/drm "
                       "(is it mounted?), so the instance gets all of /dev/dri", effective)
        return ["/dev/dri:/dev/dri"]
    return [f"{n}:{n}" for n in nodes]


def _resolve_group_add() -> list:
    """group_add list for containers that need /dev/dri access.

    Prefer numeric host GIDs (stat'd from the render/card device nodes) over
    the name-based ["video", "render"] default because Docker resolves group
    names against the CONTAINER's /etc/group, and some upstream llama.cpp
    images (notably server-vulkan) don't ship a `render` group entry - the
    launch then fails with `Unable to find group render: no matching entries
    in group file` (issue #85). Numeric GIDs bypass that name lookup and
    match the kernel's device-node permission check directly.

    Falls back to names when /dev/dri isn't visible from where llamaman runs
    (e.g. containerized llamaman without /dev/dri mounted), which preserves
    the historical behaviour for image/host combinations where names work.
    """
    from core.gpu import resolve_render_gids
    gids = resolve_render_gids()
    if gids:
        return [str(gid) for gid in gids]
    return ["video", "render"]


def _apply_gpu_attachment(kwargs: dict, attach: str, gpu_devices: str | None,
                          vendor: str | None) -> None:
    """Add the GPU device kwargs an engine asked for (Engine.gpu_attachment)."""
    if attach == "none":
        return
    if attach == "nvidia":
        kwargs["device_requests"] = _make_device_requests(gpu_devices)
    elif vendor == "rocm":
        kwargs["devices"] = _make_rocm_devices()
        kwargs["group_add"] = _resolve_group_add()
        effective_gpus = _resolve_gpu_devices(gpu_devices)
        if effective_gpus:
            kwargs.setdefault("environment", {})["ROCR_VISIBLE_DEVICES"] = effective_gpus
    elif vendor in ("intel", "vulkan"):
        # Intel Arc (SYCL) and generic Vulkan (typically AMD without ROCm, or
        # Intel via ANV). Only /dev/dri is needed - no /dev/kfd (that's ROCm's
        # compute node) - and the container process needs supplementary group
        # membership at the host render/video GIDs to actually open the render
        # node. With GPUs chosen, only their nodes are passed.
        kwargs["devices"] = _make_dri_devices(gpu_devices, vendor)
        kwargs["group_add"] = _resolve_group_add()
    else:
        # NVIDIA (cuda) or unknown/CPU - use Docker device_requests
        kwargs["device_requests"] = _make_device_requests(gpu_devices)


def _run_container(
    inst_id: str,
    container_name: str,
    model_path: str,
    server_port: int,
    config: dict,
    log_file: str,
) -> tuple:
    """Start an inference server container. Returns (container, error_str).

    The engine (core/engines, picked by config["engine"]) supplies the image,
    command, env, mounts, ports, limits and labels; this function adds the
    GPU devices it asks for and talks to Docker.
    """
    import docker

    engine = get_engine(config, model_path)
    gpu_devices = config.get("gpu_devices") or None

    ensure_docker_network()

    kwargs = engine.container_spec(
        inst_id=inst_id,
        container_name=container_name,
        model_path=model_path,
        server_port=server_port,
        config=config,
    )
    image_name = kwargs["image"]

    vendor = get_vendor()
    try:
        _apply_gpu_attachment(kwargs, engine.gpu_attachment(config, vendor), gpu_devices, vendor)
    except ValueError as e:  # GPU Devices names no GPU on this node
        return None, str(e)

    try:
        client = get_docker_client()
        container = client.containers.run(**kwargs)
        _start_log_relay(container, log_file)
        return container, None
    except docker.errors.ImageNotFound:
        return None, engine.image_missing_message(image_name)
    except docker.errors.APIError as e:
        _remove_unstarted_container(container_name, name_conflict=e.status_code == 409)
        return None, f"Docker API error: {e}"
    except Exception as e:
        _remove_unstarted_container(container_name)
        return None, str(e)


def _remove_container_by_id(container_id: str) -> None:
    """Discard a container we know we created, by its id - never by name: a
    name lookup can find someone else's container after a takeover (#179)."""
    try:
        get_docker_client().containers.get(id=container_id).remove(force=True)
    except Exception as e:
        logger.warning("Could not remove discarded container %s: %s", container_id[:12], e)


def _remove_unstarted_container(container_name: str, name_conflict: bool = False) -> None:
    """containers.run creates the container, then starts it: when the start
    fails (a mount error, a full disk) the created container stays behind,
    holds its image (it can't be deleted) and nothing else removes it.

    On a name conflict the create itself failed, so the container under that
    name isn't one this call made. A running one is left alone: it may be
    serving, or be a sleeping instance's container still inside its stop
    grace. A dead leftover is still removed, or it would hold the name for good."""
    import docker
    try:
        container = get_docker_client().containers.get(container_name)
        if name_conflict and container.status in ("running", "restarting", "paused"):
            logger.warning("Not removing container %s: name conflict with a %s container",
                           container_name, container.status)
            return
        container.remove(force=True)
    except docker.errors.NotFound:
        pass
    except Exception as e:
        logger.warning("Could not remove the unstarted container %s: %s", container_name, e)


# ---------------------------------------------------------------------------
# Ports (#160): one port serves one deployment
# ---------------------------------------------------------------------------
#
# A running, starting or sleeping instance holds its ports. A stopped one gives
# them back to the pool, and takes ports from the pool again when it starts:
# its old ones if still free, otherwise others. Free means free in llamaMan's
# own records, not only to the OS: in Docker mode is_port_available can't see
# another container's published port.

def needs_port_proxy(config: dict) -> bool:
    """Whether an instance runs behind llamaMan's proxy on its public port
    (llama-server then listens on an internal port)."""
    return bool(
        int(config.get("idle_timeout_min", 0) or 0) > 0
        or int(config.get("max_concurrent", 0) or 0) > 0
        or config.get("proxy_sampling_override_enabled")
        or thinking_override(config)
        or token_limits_active(config)
    )


def _reserved_ports(exclude_instance_id: str | None = None) -> set[int]:
    """Ports llamaMan's records hold: every instance that isn't stopped (public
    and internal), and every port listener."""
    used: set[int] = set()
    with instances_lock:
        for inst in instances.values():
            if inst["id"] == exclude_instance_id or inst["status"] == "stopped":
                continue
            used.add(inst["port"])
            if inst.get("_internal_port"):
                used.add(inst["_internal_port"])
    from proxy import idle_proxies, idle_proxies_lock
    with idle_proxies_lock:
        for pid, p in idle_proxies.items():
            if pid != exclude_instance_id:
                used.update((p["proxy_port"], p["internal_port"]))
    return used


def pick_port(preferred: int | None, reserved: set[int],
              range_start: int, range_end: int) -> int | None:
    """`preferred` when nothing holds it, otherwise the first free port in the range."""
    if preferred and preferred not in reserved and is_port_available(preferred):
        return preferred
    return find_available_port(exclude=reserved, range_start=range_start, range_end=range_end)


# Serializes "check the model limit and the free ports, then claim them", so two
# starts can't take the same slot or port.
_port_claim_lock = threading.Lock()

# Why the last wake of an instance failed (no free port, model limit), for the
# caller's error message. Cleared when a wake starts.
_wake_errors: dict[str, str] = {}


def wake_error(inst_id: str) -> str:
    return _wake_errors.get(inst_id, "")


def wake_failed_message(inst_id: str) -> str:
    reason = wake_error(inst_id)
    return f"failed to wake model: {reason}" if reason else "failed to wake model"


# A start (fresh launch or wake) claims its ports, its model-limit slot and a
# full instance record up front, then does the slow container work; the
# markers and the compare-and-set finalize live in core.state (#179).
def _claim_for_restart(inst_id: str, config: dict) -> tuple[str | None, str | None]:
    """A stopped instance is about to start: claim a model-limit slot and its
    ports, and mark it starting so other starts see the claim. Returns
    (reason, None) for why it can't start, or (None, claim_token) - the token
    the caller must hand to _finalize_claim once its container exists. Its port
    listener is started here when it has one."""
    with _port_claim_lock:
        if _claim_is_live_for(inst_id):
            # Our container work (and its name-based cleanup) is keyed by
            # inst_id; a second start of the same id would collide with it (#179).
            return "a previous start of this instance is still finishing", None
        with instances_lock:
            inst = instances.get(inst_id)
            if inst is None or inst["status"] != "stopped":
                return "the instance is no longer stopped", None
            old_port, old_internal = inst["port"], inst.get("_internal_port")
            name = inst.get("model_name") or os.path.basename(inst.get("model_path") or "")
        if (rs.max_models() > 0 and not excluded_from_max_models(config)
                and _count_running_chat_instances(exclude_instance_id=inst_id) >= rs.max_models()):
            return (f"the model limit is reached ({rs.max_models()} at once, "
                    "Settings → Node & limits → Max models loaded at once)", None)
        reserved = _reserved_ports(exclude_instance_id=inst_id)
        port = pick_port(old_port, reserved, PORT_RANGE_START, PORT_RANGE_END)
        if port is None:
            return (f"no free port in the pool ({PORT_RANGE_START}-{PORT_RANGE_END})", None)
        internal = None
        if needs_port_proxy(config):
            internal = pick_port(old_internal, reserved | {port},
                                 INTERNAL_PORT_RANGE_START, INTERNAL_PORT_RANGE_END)
            if internal is None:
                return (f"no free internal port ({INTERNAL_PORT_RANGE_START}-"
                        f"{INTERNAL_PORT_RANGE_END})", None)
        token = _new_claim(inst_id)
        with instances_lock:
            inst = instances.get(inst_id)
            if inst is None or inst["status"] != "stopped":
                _end_claim(inst_id, token)
                return "the instance is no longer stopped", None
            inst["port"] = port
            if internal:
                inst["_internal_port"] = internal
            else:
                inst.pop("_internal_port", None)
            inst["status"] = "starting"
            _stamp_claim(inst, token)
    if port != old_port or (internal and internal != old_internal):
        logger.info("Instance %s (%s) starts on port %d%s (was %d%s): its old port is taken",
                    inst_id[:8], name, port, f" -> {internal}" if internal else "",
                    old_port, f" -> {old_internal}" if old_internal else "")
    if internal:
        try:
            start_idle_proxy(inst_id, port, internal)
        except OSError as e:
            _unclaim_after_failed_start(inst_id, token)
            return f"Port {port} is already in use ({e})", None
    return None, token


def _unclaim_after_failed_start(inst_id: str, token: str | None = None) -> None:
    """A claimed start failed: back to stopped, ports back to the pool."""
    if token:
        _end_claim(inst_id, token)
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is not None and (token is None or inst.get("_claim_token") == token):
            inst["status"] = "stopped"
            inst["container_id"] = None
            inst.pop("_claim_token", None)
            inst.pop("_claim_fresh", None)
    stop_idle_proxy(inst_id)


# ---------------------------------------------------------------------------
# Launch / Stop / Sleep
# ---------------------------------------------------------------------------

class _Wake:
    """One in-flight relaunch; `result` is valid once `done` is set."""

    def __init__(self):
        self.done = threading.Event()
        self.result = False


_wakes_lock = threading.Lock()
_wakes: dict[str, _Wake] = {}


def relaunch_inactive_instance(inst_id: str, on_claimed=None) -> bool:
    """Wake a sleeping/stopped instance, blocking until it is healthy.

    Single-flight per instance: a caller arriving during a wake joins it and
    gets its result rather than starting a second container. Status stays
    "sleeping" until the container is up, so the status check alone can't stop
    concurrent callers (proxy wake-on-request, kb, auto-restart, the model API).
    A joined caller shares a failure too; the next call after it tries afresh.

    `on_claimed`, when given, is called once, as soon as this wake holds its
    claim (port, model-limit slot, record) or has found it won't start. From
    then on no other start can take what this one needs, so a caller that
    serializes starts can let the next one go while this one loads (#182). A
    caller that joins a wake in flight is told at once: that wake was never
    held up by the caller's serialization."""
    notified = False

    def notify():
        nonlocal notified
        if on_claimed is not None and not notified:
            notified = True
            on_claimed()

    try:
        with _wakes_lock:
            wake = _wakes.get(inst_id)
            joined = wake is not None
            if not joined:
                wake = _wakes[inst_id] = _Wake()
        if joined:
            notify()
            wake.done.wait()
            return wake.result
        try:
            wake.result = _relaunch_inactive_instance(inst_id, notify)
            return wake.result
        finally:
            with _wakes_lock:
                del _wakes[inst_id]
            wake.done.set()
    finally:
        notify()


def _relaunch_inactive_instance(inst_id: str, on_claimed=lambda: None) -> bool:
    _wait_for_pending_sleep_stop(inst_id)
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is None or inst["status"] not in ("sleeping", "stopped"):
            return inst is not None and inst["status"] in ("healthy", "starting")

        prior_status = inst["status"]
        config = _merge_preset_into_config(inst["model_path"], inst["config"])
        model_path = inst["model_path"]
        container_name = inst.get("container_name", f"{LLAMA_CONTAINER_PREFIX}{inst_id[:8]}")

    refused = unknown_engine_error(config)
    if refused:
        # Before any claim: there is nothing to undo.
        _wake_errors[inst_id] = refused
        logger.warning("Cannot start instance %s: %s", inst_id, refused)
        return False

    with instances_lock:
        inst = instances.get(inst_id)
        if inst:
            inst["config"] = config

    _wake_errors.pop(inst_id, None)
    claimed = prior_status == "stopped"
    claim_token = None
    if claimed:
        # A stopped instance gave its port and its model-limit slot back (#160).
        reason, claim_token = _claim_for_restart(inst_id, config)
        if reason:
            _wake_errors[inst_id] = reason
            logger.warning("Cannot start stopped instance %s: %s", inst_id, reason)
            return False
    else:
        # A sleeping wake gets the same start-claim (status stays sleeping and
        # its port stays held, but the compare-and-set and the live-claim
        # registry apply): a stop during the pull must win, and a second
        # start of this id must wait for this one's cleanup (#179).
        with instances_lock:
            inst = instances.get(inst_id)
            if inst is None or inst["status"] != "sleeping":
                return inst is not None and inst["status"] in ("healthy", "starting")
            claim_token = _new_claim(inst_id)
            _stamp_claim(inst, claim_token)
    # The claim is held: what follows (the container, the load) can't lose
    # its port or slot to another start.
    on_claimed()
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is None:
            return False
        internal_port = inst.get("_internal_port", inst["port"])

    # Reconcile the gate with the merged config. refresh_gate alone is a no-op
    # when no gate exists (stopped instances drop theirs via remove_gate, and
    # instances originally launched with max_concurrent=0 never had one). Cover
    # all four transitions: create/refresh/remove/none.
    merged_mc = int(config.get("max_concurrent", 0) or 0)
    if merged_mc > 0:
        if get_gate(inst_id) is None:
            create_gate(
                inst_id,
                merged_mc,
                int(config.get("max_queue_depth", 200) or 200),
                model_path=model_path,
                share_queue=bool(config.get("share_queue", False)),
            )
        else:
            refresh_gate(inst_id)
    else:
        remove_gate(inst_id)

    log_file = os.path.join(LOGS_DIR, f"{inst_id}.log")

    if not claimed and not is_port_available(internal_port):
        # A sleeping instance keeps its port, so something outside llamaMan took it.
        logger.warning(
            "Cannot relaunch inactive instance %s: port %d is already occupied",
            inst_id, internal_port,
        )
        _wake_errors[inst_id] = f"port {internal_port} is taken by something outside llamaMan"
        _end_claim(inst_id, claim_token)
        with instances_lock:
            inst = instances.get(inst_id)
            if inst and inst.get("_claim_token") == claim_token:
                inst.pop("_claim_token", None)
                inst["status"] = "stopped"
        release_instance_reservations(inst_id)
        save_state()
        return False

    logger.info(
        "Relaunching %s instance %s on server port %d",
        prior_status, inst_id, internal_port,
    )

    try:
        with open(log_file, "a") as fh:
            fh.write(f"\n--- Relaunched at {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
    except Exception:
        pass

    # Every wake is a claim now: BaseException-safe around the container
    # work, and the live-claim registry is held until our own cleanup is
    # done, so no other start of this id can begin mid-cleanup (#179).
    try:
        try:
            container, err = _run_container(inst_id, container_name, model_path, internal_port, config, log_file)
        except BaseException:
            if claimed:
                _unclaim_after_failed_start(inst_id, claim_token)
            else:
                _end_claim(inst_id, claim_token)
                with instances_lock:
                    inst = instances.get(inst_id)
                    if inst is not None and inst.get("_claim_token") == claim_token:
                        inst.pop("_claim_token", None)
            save_state()
            raise
        if err:
            logger.error("Failed to relaunch %s: %s", inst_id, err)
            if claimed:
                _unclaim_after_failed_start(inst_id, claim_token)
            else:
                # A failed wake of a sleeping instance leaves it sleeping
                # (unchanged behaviour): clear the claim, touch nothing else.
                _end_claim(inst_id, claim_token)
                with instances_lock:
                    inst = instances.get(inst_id)
                    if inst is not None and inst.get("_claim_token") == claim_token:
                        inst.pop("_claim_token", None)
            save_state()
            return False

        server_host, health_port = resolve_llama_endpoint(container_name, internal_port)

        # Compare-and-set: if the record was stopped/removed during the pull,
        # discard our container instead of reviving it (#179).
        if not _finalize_claim(inst_id, claim_token, {
                "status": "starting",
                "container_id": container.id,
                "container_name": container_name,
                "_server_host": server_host,
                "_server_port": health_port,
                "started_at": time.time(),
                "_last_request_at": time.time(),
        }):
            logger.warning("Wake of %s finished but its record was taken over meanwhile - "
                           "discarding the container", inst_id[:8])
            _remove_container_by_id(container.id)
            return False
    finally:
        _end_claim(inst_id, claim_token)

    save_state()

    if not wait_for_healthy(server_host, health_port, timeout=load_timeout_for(config, model_path)):
        logger.warning("Relaunched %s but it did not become healthy", inst_id)
        return False

    with instances_lock:
        inst = instances.get(inst_id)
        if inst:
            inst["status"] = "healthy"
            ready = dict(inst)
    save_state()
    if inst:
        get_engine(config, model_path).on_ready(ready)
    return True


def relaunch_sleeping_instance(inst_id: str) -> bool:
    return relaunch_inactive_instance(inst_id)


def launch_kwargs_from_config(config: dict, model_path: str, default_ctx_size: int = 4096) -> dict:
    """launch_instance() kwargs for a saved instance config or preset.

    The single mapping from stored settings to a launch, shared by the UI
    restart and the API auto-launch so neither can drop a field the other
    carries. The caller supplies model_path, port and engine (plus image /
    web_hosts where they apply)."""
    engine = get_engine(config, model_path)
    return dict(
        n_gpu_layers=config.get("n_gpu_layers", -1),
        n_cpu_moe_layers=int(config.get("n_cpu_moe_layers", 0) or 0),
        ctx_size=config.get("ctx_size") or default_ctx_size,
        threads=config.get("threads"),
        threads_batch=config.get("threads_batch"),
        memory_limit=config.get("memory_limit") or None,
        parallel=config.get("parallel"),
        kv_unified=config.get("kv_unified", "auto"),
        batch_size=config.get("batch_size"),
        ubatch_size=config.get("ubatch_size"),
        extra_args=config.get("extra_args", ""),
        spec_enabled=config.get("spec_enabled", False),
        spec_type=config.get("spec_type") or DEFAULT_SPEC_TYPE,
        spec_draft_model=config.get("spec_draft_model") or "",
        spec_draft_n_max=config.get("spec_draft_n_max"),
        spec_draft_n_min=config.get("spec_draft_n_min"),
        spec_draft_p_split=config.get("spec_draft_p_split"),
        spec_draft_p_min=config.get("spec_draft_p_min"),
        mmproj_enabled=config.get("mmproj_enabled", False),
        mmproj_path=config.get("mmproj_path") or "",
        # None (a config from before the field) = pick the paired table.
        ple_path=config.get("ple_path"),
        # NOTE the True default here, unlike the False-defaulted siblings:
        # llama.cpp offloads the projector unless told otherwise, so a config
        # predating this field must restart with offload still on.
        mmproj_offload=config.get("mmproj_offload", True),
        pdf_input_enabled=config.get("pdf_input_enabled", False),
        pdf_extract_text_first=config.get("pdf_extract_text_first", False),
        pdf_dpi=int(config.get("pdf_dpi") or 200),
        pdf_max_pages=int(config.get("pdf_max_pages") or 20),
        gpu_devices=config.get("gpu_devices") or None,
        split_mode=config.get("split_mode", ""),
        tensor_split=config.get("tensor_split", ""),
        flash_attn=config.get("flash_attn", "auto"),
        reasoning_format=config.get("reasoning_format", "auto"),
        load_mode=config.get("load_mode", "auto"),
        loop_count=config.get("loop_count"),
        cache_type_k=config.get("cache_type_k", ""),
        cache_type_v=config.get("cache_type_v", ""),
        idle_timeout_min=config.get("idle_timeout_min", 0),
        max_concurrent=config.get("max_concurrent", 0),
        max_queue_depth=config.get("max_queue_depth", 200),
        share_queue=config.get("share_queue", False),
        share_queue_group=config.get("share_queue_group", ""),
        share_queue_fallback=config.get("share_queue_fallback", False),
        embedding_model=config.get("embedding_model", False),
        exclude_from_max_models=excluded_from_max_models(config),
        webui_enabled=config.get("webui_enabled", True) is not False,
        auto_restart_on_crash=bool(config.get("auto_restart_on_crash", False)),
        proxy_sampling_override_enabled=bool(config.get("proxy_sampling_override_enabled", False)),
        proxy_sampling_temperature=float(config.get("proxy_sampling_temperature", 0.8)),
        proxy_sampling_top_k=int(config.get("proxy_sampling_top_k", 40)),
        proxy_sampling_top_p=float(config.get("proxy_sampling_top_p", 0.95)),
        proxy_sampling_min_p=float(config.get("proxy_sampling_min_p", 0.05)),
        proxy_sampling_presence_penalty=float(config.get("proxy_sampling_presence_penalty", 0.0)),
        proxy_sampling_frequency_penalty=float(config.get("proxy_sampling_frequency_penalty", 0.0)),
        proxy_sampling_repeat_penalty=float(config.get("proxy_sampling_repeat_penalty", 0.0)),
        # A config from before the list keeps the five fields of before (#232).
        proxy_sampling_fields=sampling_fields(config),
        dry_enabled=bool(config.get("dry_enabled", False)),
        dry_multiplier=float(config.get("dry_multiplier", 0.0)),
        dry_base=float(config.get("dry_base", 1.75)),
        dry_allowed_length=int(config.get("dry_allowed_length", 2)),
        dry_penalty_last_n=config.get("dry_penalty_last_n"),
        loop_detect_enabled=bool(config.get("loop_detect_enabled", False)),
        loop_detect_min_chunk_chars=int(config.get("loop_detect_min_chunk_chars", 200)),
        loop_detect_min_repetitions=int(config.get("loop_detect_min_repetitions", 3)),
        loop_detect_max_buffer_chars=int(config.get("loop_detect_max_buffer_chars", 8192)),
        loop_detect_scan_interval_s=int(config.get("loop_detect_scan_interval_s", 10)),
        loop_detect_scan_every_n_tokens=int(config.get("loop_detect_scan_every_n_tokens", 64)),
        thinking_override=thinking_override(config),
        thinking_budget_tokens_override=config.get("thinking_budget_tokens_override"),
        max_tokens_override=config.get("max_tokens_override"),
        token_limit_mode=config.get("token_limit_mode", "fill"),
        engine_options={k: config[k] for k in engine.option_keys if k in config},
    )


def launch_instance(model_path, port, n_gpu_layers=-1, n_cpu_moe_layers=0,
                    ctx_size=4096,
                    threads=None, threads_batch=None,
                    memory_limit=None, parallel=None, kv_unified="auto", extra_args="",
                    batch_size=None, ubatch_size=None,
                    spec_enabled=False, spec_type=DEFAULT_SPEC_TYPE,
                    spec_draft_model="", spec_draft_n_max=None,
                    spec_draft_n_min=None, spec_draft_p_split=None,
                    spec_draft_p_min=None,
                    mmproj_enabled=False, mmproj_path="",
                    mmproj_offload=True, ple_path=None,
                    pdf_input_enabled=False, pdf_extract_text_first=False,
                    pdf_dpi=200, pdf_max_pages=20,
                    gpu_devices=None, split_mode="", tensor_split="",
                    flash_attn="auto", reasoning_format="auto",
                    load_mode="auto", loop_count=None,
                    cache_type_k="", cache_type_v="",
                    idle_timeout_min=0,
                    max_concurrent=0, max_queue_depth=200,
                    share_queue=False, share_queue_group="",
                    share_queue_fallback=False,
                    embedding_model=False,
                    exclude_from_max_models=None,
                    webui_enabled=True,
                    auto_restart_on_crash=False,
                    image=None,
                    web_hosts=None,
                    proxy_sampling_override_enabled=False,
                    proxy_sampling_temperature=0.8,
                    proxy_sampling_top_k=40,
                    proxy_sampling_top_p=0.95,
                    proxy_sampling_min_p=0.05,
                    proxy_sampling_presence_penalty=0.0,
                    proxy_sampling_frequency_penalty=0.0,
                    proxy_sampling_repeat_penalty=0.0,
                    proxy_sampling_fields=None,
                    dry_enabled=False,
                    dry_multiplier=0.0,
                    dry_base=1.75,
                    dry_allowed_length=2,
                    dry_penalty_last_n=None,
                    loop_detect_enabled=False,
                    loop_detect_min_chunk_chars=200,
                    loop_detect_min_repetitions=3,
                    loop_detect_max_buffer_chars=8192,
                    loop_detect_scan_interval_s=10,
                    loop_detect_scan_every_n_tokens=64,
                    thinking_override="",
                    thinking_budget_tokens_override=None,
                    max_tokens_override=None,
                    token_limit_mode="fill",
                    engine=None, engine_options=None,
                    limit_policy="enforce"):
    # engine=None picks the engine owning model_path's virtual model, else
    # llama.cpp. Capabilities clamp the queue/feature knobs (no-op for
    # llama.cpp): Strata serves one request at a time, so its gate is forced
    # to 1 and queueing happens in llamaman's RequestGate.
    refused = unknown_engine_error(engine)
    if refused:
        return None, refused
    eng = get_engine(engine, model_path)
    # A local file run on another engine (a downloaded Strata shard): the
    # instance is that engine's model, the file is remembered as its source
    # (mounted into the container, matched by the API's model lookup).
    source_path = None
    if eng.capabilities.get("virtual_models") and not eng.owns_model_path(model_path):
        canonical = eng.canonical_model_path(model_path)
        if not canonical:
            return None, f"{eng.label} cannot run '{model_path}'"
        source_path, model_path = model_path, canonical
    clamped = eng.enforce_capabilities({
        "max_concurrent": max_concurrent,
        "embedding_model": embedding_model,
        "spec_enabled": spec_enabled,
        **(engine_options or {}),
    }, model_path)
    max_concurrent = clamped["max_concurrent"]
    embedding_model = clamped["embedding_model"]
    spec_enabled = clamped["spec_enabled"]
    blocker = eng.launch_blocker(source_path or model_path)
    if blocker:
        return None, blocker
    from core.archive import busy_reason as archive_busy_reason
    blocker = archive_busy_reason(model_path)
    if blocker:
        return None, blocker
    needs_proxy = (idle_timeout_min > 0 or max_concurrent > 0 or proxy_sampling_override_enabled
                   or bool(thinking_override)
                   or token_limits_active({"thinking_budget_tokens_override": thinking_budget_tokens_override,
                                           "max_tokens_override": max_tokens_override}))

    # Group/fallback are meaningless without share_queue; force-empty them so a
    # value typed before the toggle was flipped off can't leak into the config
    # and confuse cluster routing. The UI also gates the inputs, so this is
    # defense in depth for API callers that bypass the form.
    if not share_queue:
        share_queue_group = ""
        share_queue_fallback = False

    config = {
        "n_gpu_layers": n_gpu_layers,
        # MoE expert-offload sentinel. 0 = don't emit anything; -1 = --cpu-moe
        # (all experts on CPU); N>0 = --n-cpu-moe N (experts of first N layers
        # on CPU). Inert on dense models. See build_llama_cmd.
        "n_cpu_moe_layers": int(n_cpu_moe_layers or 0),
        "ctx_size": ctx_size,
        "threads": threads,
        # --threads-batch overrides the batch/prefill thread count when set;
        # blank/None means build_llama_cmd omits the flag and llama-server
        # falls back to the --threads value.
        "threads_batch": threads_batch,
        "memory_limit": memory_limit,
        "parallel": parallel,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "extra_args": extra_args,
        "spec_enabled": spec_enabled,
        "spec_type": spec_type,
        "spec_draft_model": spec_draft_model,
        "spec_draft_n_max": spec_draft_n_max,
        # Advanced spec-decoding knobs. None means "leave llama-server's
        # own default in place" - build_llama_cmd skips the flag entirely
        # when the value is None or empty.
        "spec_draft_n_min": spec_draft_n_min,
        "spec_draft_p_split": spec_draft_p_split,
        "spec_draft_p_min": spec_draft_p_min,
        "mmproj_enabled": mmproj_enabled,
        "mmproj_path": mmproj_path,
        # llama.cpp defaults projector offload to enabled; True default so a
        # caller/config without the key keeps upstream behavior (see
        # core/multimodal.parse_mmproj_config).
        "mmproj_offload": mmproj_offload,
        # PLE table for --ple (core/ple_pairing.py): a path, "" for none,
        # None to pair automatically.
        "ple_path": ple_path,
        "pdf_input_enabled": pdf_input_enabled,
        "pdf_extract_text_first": pdf_extract_text_first,
        "pdf_dpi": pdf_dpi,
        "pdf_max_pages": pdf_max_pages,
        "gpu_devices": gpu_devices,
        # Multi-GPU placement (see build_llama_cmd). Empty split_mode means
        # "let llama.cpp default", which today is layer-with-even-split; empty
        # tensor_split means an even split across visible GPUs. Both are the
        # zero-value defaults so upgrading a persisted instance doesn't change
        # behavior.
        "split_mode": (split_mode or "").strip().lower(),
        "tensor_split": (tensor_split or "").strip(),
        # Flash Attention + KV cache quantization (see build_llama_cmd).
        # Normalize at the boundary so downstream reads don't each have to
        # defend against case/whitespace drift from hand-crafted requests.
        # flash_attn is llama.cpp's tri-state ('on'|'off'|'auto'); the helper
        # also folds legacy True/False from pre-tri-state configs into it.
        "flash_attn": normalize_flash_attn(flash_attn),
        # Reasoning format is llama.cpp's --reasoning-format tri-state-plus
        # (none|auto|deepseek|deepseek-legacy, default auto). Normalize at
        # the boundary so downstream reads (build_llama_cmd, cluster snapshot,
        # live preset merge) don't each have to defend against case /
        # whitespace drift from hand-crafted requests. Unknown / missing
        # values fold to 'auto' to match llama.cpp's own default.
        "reasoning_format": normalize_reasoning_format(reasoning_format),
        # Load mode is llama.cpp's --load-mode six-value knob (auto|none|mmap|
        # mlock|mmap+mlock|dio, default auto), successor to the deprecated
        # --mlock/--mmap/--direct-io flags. Same boundary-normalize contract
        # as reasoning_format; unknown / missing fold to 'auto'.
        "load_mode": normalize_load_mode(load_mode),
        # --kv-unified / --no-kv-unified, or neither for auto (see build_llama_cmd).
        "kv_unified": normalize_kv_unified(kv_unified),
        "cache_type_k": (cache_type_k or "").strip().lower(),
        "cache_type_v": (cache_type_v or "").strip().lower(),
        "idle_timeout_min": idle_timeout_min,
        "max_concurrent": max_concurrent,
        "max_queue_depth": max_queue_depth,
        "share_queue": share_queue,
        # Optional alias-based cross-node grouping (cluster) - empty string
        # means "group by filename" (legacy behavior). Normalized at the
        # boundary so the cluster matcher (which lowercases) stays consistent.
        "share_queue_group": (share_queue_group or "").strip().lower(),
        "share_queue_fallback": bool(share_queue_fallback),
        "embedding_model": embedding_model,
        # None (an older caller): follows embedding_model, as before the toggle.
        "exclude_from_max_models": bool(embedding_model if exclude_from_max_models is None
                                        else exclude_from_max_models),
        # llama-server's built-in web UI (off -> --no-webui). Default on, like
        # llama-server; configs saved before this key existed keep it on.
        "webui_enabled": bool(webui_enabled),
        "auto_restart_on_crash": auto_restart_on_crash,
        "image": (image or "").strip() or eng.default_image(),
        "proxy_sampling_override_enabled": proxy_sampling_override_enabled,
        "proxy_sampling_temperature": proxy_sampling_temperature,
        "proxy_sampling_top_k": proxy_sampling_top_k,
        "proxy_sampling_top_p": proxy_sampling_top_p,
        "proxy_sampling_min_p": proxy_sampling_min_p,
        "proxy_sampling_presence_penalty": proxy_sampling_presence_penalty,
        "proxy_sampling_frequency_penalty": proxy_sampling_frequency_penalty,
        "proxy_sampling_repeat_penalty": proxy_sampling_repeat_penalty,
        # The fields the overrides replace (#232); None (an older caller) =
        # the five fields of before.
        "proxy_sampling_fields": sampling_fields({"proxy_sampling_fields": proxy_sampling_fields}),
        # DRY sampler - llama-server's sampling-time anti-repeat. The zero
        # values match llama.cpp's own defaults (multiplier=0 == DRY off), so
        # a config from before this feature produces the identical CLI.
        "dry_enabled": bool(dry_enabled),
        "dry_multiplier": float(dry_multiplier) if dry_multiplier is not None else 0.0,
        "dry_base": float(dry_base) if dry_base is not None else 1.75,
        "dry_allowed_length": int(dry_allowed_length) if dry_allowed_length is not None else 2,
        "dry_penalty_last_n": dry_penalty_last_n,
        # Auto model output loop detection - lives proxy-side (no llama-server
        # flag). The streaming fork in proxy/__init__.py + api/llamaman.py
        # reads these from inst["config"] per request, so a preset edit is
        # effectively live for the next request. Off by default: the
        # detection thresholds have to be tuned per model class to avoid
        # false positives on code / poetry / tables at the sub-minute scale.
        "loop_detect_enabled": bool(loop_detect_enabled),
        "loop_detect_min_chunk_chars": int(loop_detect_min_chunk_chars),
        "loop_detect_min_repetitions": int(loop_detect_min_repetitions),
        "loop_detect_max_buffer_chars": int(loop_detect_max_buffer_chars),
        "loop_detect_scan_interval_s": int(loop_detect_scan_interval_s),
        "loop_detect_scan_every_n_tokens": int(loop_detect_scan_every_n_tokens),
        # Thinking override (#142): proxy-side, re-read from inst["config"] per
        # request. "" passes the client's choice (or the model default) through.
        "thinking_override": thinking_override,
        # Token limit overrides: proxy-side too, None = off. Cap mode
        # may lower a request's own limit; fill mode never does.
        "thinking_budget_tokens_override": thinking_budget_tokens_override,
        "max_tokens_override": max_tokens_override,
        "token_limit_mode": token_limit_mode if token_limit_mode in ("fill", "cap") else "fill",
    }
    # Only non-default engines are recorded: a missing key means llama.cpp
    # (core/engines), and stamping it would change the llama.cpp container's
    # llamaman.config label.
    if eng.name != DEFAULT_ENGINE:
        config["engine"] = eng.name
        if source_path:
            config["engine_source_path"] = source_path
        hosts = [h for h in dict.fromkeys(web_hosts or []) if h]
        if eng.records_web_hosts and hosts:
            config["web_hosts"] = hosts
        for key in eng.option_keys:
            if key in (engine_options or {}):
                config[key] = engine_options[key]
        # The image the engine runs for these options (whisper.cpp's CPU
        # image when CPU only), so the record shows what runs.
        config["image"] = eng.image(config)

    inst_id = str(uuid.uuid4())
    container_name = f"{LLAMA_CONTAINER_PREFIX}{inst_id[:8]}"
    log_file = os.path.join(LOGS_DIR, f"{inst_id}.log")
    model_name = eng.display_name(model_path)

    # Claim ports, the model-limit slot and a full record under the claim lock
    # BEFORE any Docker work (#179). _run_container can pull for minutes; until
    # now the record appeared only after it, so two starts (launch vs launch,
    # launch vs wake) could pick the same port or slot and double-launch the
    # same model. The placeholder is a complete record: a request or the UI
    # reaching it mid-pull reads the same fields as any starting instance.
    with _port_claim_lock:
        if port is None:
            # API auto-launch: pick the port under the claim lock too, so two
            # auto-launches can never pick the same one (#179).
            port = pick_port(None, _reserved_ports(), PORT_RANGE_START, PORT_RANGE_END)
            if port is None:
                return None, f"no free port in the pool ({PORT_RANGE_START}-{PORT_RANGE_END})"
        elif port in _reserved_ports():
            return None, f"Port {port} is already in use"
        elif not is_port_available(port):
            return None, f"Port {port} is already occupied by another process"
        internal_port = None
        server_port = port
        if needs_proxy:
            internal_port = pick_port(
                None, _reserved_ports() | {port},
                INTERNAL_PORT_RANGE_START, INTERNAL_PORT_RANGE_END)
            if internal_port is None:
                return None, "no internal ports available for proxy"
            server_port = internal_port
        if eng.capabilities.get("single_instance_per_model"):
            with instances_lock:
                live = [i for i in instances.values()
                        if i["status"] not in ("stopped",)
                        and i.get("model_path") == model_path]
            if live:
                other = live[0]
                return None, (f"{eng.display_name(model_path)} already has an instance on port {other['port']} "
                              f"({other['status']}); {eng.label} runs one instance per model")
        # The limit is enforced here, at claim time, so two starts can't both
        # take the last slot. Callers that already handled it (the UI's
        # confirm-overcommit dialog, or eviction that ran first) say so:
        # limit_policy="confirmed" skips the check rather than racing it.
        if (limit_policy == "enforce" and rs.max_models() > 0
                and not config["exclude_from_max_models"]
                and _count_running_chat_instances() >= rs.max_models()):
            return None, (f"the model limit is reached ({rs.max_models()} at once, "
                          "Settings → Node & limits → Max models loaded at once)")
        token = _new_claim(inst_id)
        server_host, health_port = resolve_llama_endpoint(container_name, server_port)
        instance = {
            "id": inst_id,
            "model_name": model_name,
            "model_path": model_path,
            "port": port,
            "status": "starting",
            "container_id": None,
            "container_name": container_name,
            "log_file": log_file,
            "config": config,
            "started_at": time.time(),
            "_server_host": server_host,
            "_server_port": health_port,
            "_last_request_at": time.time(),
            "stats": {
                "model_load_time_s": None,
                "last_tokens_per_sec": None,
                "last_ttft_ms": None,
                "total_requests": 0,
                "crash_count": 0,
            },
        }
        if internal_port:
            instance["_internal_port"] = internal_port
        _stamp_claim(instance, token, fresh=True)
        with instances_lock:
            instances[inst_id] = instance

    # Claimed. Everything after this point runs BaseException-safe: a stop,
    # eviction or crash during the pull must leave no container, no record
    # (ours), no gate and no listener behind. _finalize_claim is the
    # compare-and-set that tells us the record was taken over meanwhile.
    container = None
    done = False
    run_returned = False
    try:
        if max_concurrent > 0:
            create_gate(inst_id, max_concurrent, max_queue_depth,
                        model_path=model_path, share_queue=share_queue)
        if needs_proxy and internal_port:
            # Start the listener at claim time: the OS bind then fails in
            # milliseconds instead of after a multi-GB pull, and the port is
            # held for us while the container comes up (a request in that
            # window waits on the starting branch instead of being refused).
            try:
                start_idle_proxy(inst_id, port, internal_port)
            except OSError as e:
                return None, f"Port {port} is already in use ({e})"

        logger.info(
            "Launching: %s model=%s port=%d (CUDA_VISIBLE_DEVICES=%s)",
            container_name, model_name, server_port, gpu_devices or "all",
        )

        container, err = _run_container(inst_id, container_name, model_path, server_port, config, log_file)
        run_returned = True
        if err:
            return None, err

        if not _finalize_claim(inst_id, token, {
                "container_id": container.id,
                "_server_host": server_host,
                "_server_port": health_port,
                "started_at": time.time(),
                "_last_request_at": time.time(),
        }):
            # The record was stopped/removed/claimed by someone else while we
            # pulled. Discard the container we just made - by id, never by
            # name: after a takeover a name lookup can find someone else's
            # container. Do not revive the record (#179).
            _remove_container_by_id(container.id)
            container = None
            return None, (f"instance {inst_id[:8]} was stopped or removed while "
                          "its container was starting")

        if share_queue:
            # Publish this model's sampling/spec as the cluster group default
            # (last writer wins). No-op when clustering is disabled.
            try:
                from api.cluster import record_group_overrides
                record_group_overrides(model_path, config)
            except Exception as e:
                logger.warning("record_group_overrides failed: %s", e)

        save_state()
        done = True
        # Peers otherwise learn about the new "starting" instance on the owning
        # node's next 5s heartbeat tick, which for a UI action feels like the card
        # is missing for several seconds after a successful launch. Piggybacking
        # here cuts that to one round-trip. No-op when clustering is off.
        _publish_cluster_heartbeat_safe()
        return instance, None
    finally:
        # Our start is over either way - deregister first so a later start of
        # any id is never blocked by us, then clean up if we did not finish.
        _end_claim(inst_id, token)
        if not done:
            # Discard the container we made - by id when we have the handle.
            # When _run_container returned an error it already cleaned up
            # (with the deliberate 409/name-conflict guard); removing by name
            # again from here would undo that guard. Name-based removal is
            # only for the case where the call raised before handing us a
            # container object at all.
            if container is not None:
                _remove_container_by_id(container.id)
            elif not run_returned:
                _remove_unstarted_container(container_name)
            _release_fresh_claim(inst_id, token)


def _is_conflict(err: str) -> bool:
    """A launch refused because of the node's current state (a port taken,
    the model limit reached by a concurrent start, one instance per model,
    a start already in flight): 409, not a server error (#179)."""
    return any(s in err for s in ("already in use", "already starting",
                                  "the model limit is reached", "already has an instance"))


def _release_fresh_claim(inst_id: str, token: str) -> None:
    """Undo a fresh-launch claim whose start did not complete: drop the
    placeholder (only if it is still ours) and free the listener and gate."""
    _end_claim(inst_id, token)
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is not None and inst.get("_claim_token") == token:
            del instances[inst_id]
            ours = True
        else:
            # A stop (or another start) owns this id now - its listener and
            # gate belong to it, not to us. Freeing them here would kill the
            # winner's resources while its container is coming up (#179).
            ours = inst is None
    if ours:
        stop_idle_proxy(inst_id)
        remove_gate(inst_id)
        save_state()


def stop_instance_by_id(inst_id: str) -> bool:
    """Synchronously stop an instance: mark stopped, tear down the container,
    release its proxy/gate, persist. Blocks the caller for the docker SIGTERM
    grace (up to ~10s).

    This is the legacy path and it is still what callers that MUST have the
    container gone before continuing (eviction → immediate launch on the same
    GPU) use. User-triggered stops go through stop_instance_async instead so
    the DELETE request doesn't hold a request thread through the grace.

    Phase timings (LLAMAMAN_PERF_LOG=1) run inline in the caller's thread.
    """
    with phase("stop_instance", inst=inst_id[:12]):
        with instances_lock:
            inst = instances.get(inst_id)
            if inst is None:
                return False
            container_id = inst.get("container_id")
            inst["status"] = "stopped"
            inst["container_id"] = None
            # A stop landing on a start-claim (#179) wins: clear the token so
            # the launcher's finalize compare-and-set fails and it discards
            # the container it built instead of reviving this record.
            inst.pop("_claim_token", None)
            inst.pop("_claim_fresh", None)
        if container_id:
            with phase("stop_instance.stop_container", inst=inst_id[:12], cid=container_id[:12]):
                stop_container(container_id)
        with phase("stop_instance.release_reservations", inst=inst_id[:12]):
            release_instance_reservations(inst_id)
        with phase("stop_instance.save_state", inst=inst_id[:12]):
            save_state()
    _publish_cluster_heartbeat_safe()
    return True


def stop_instance_async(inst_id: str) -> bool:
    """Kick off a non-blocking stop and return immediately.

    Marks the instance status="stopping" in memory, persists that transient
    state, publishes a fresh cluster heartbeat so peers see the transition
    without waiting for the next 5s tick, and spawns a daemon thread that runs
    the actual docker stop + resource release + terminal transition to
    "stopped". State machine:

        healthy / starting / sleeping  -->  stopping  -->  stopped

    Returns True if the async stop was scheduled (or the instance was already
    in a terminal-ish state and needs nothing done). Returns False only when
    inst_id is unknown. Idempotent: a second call while status is already
    "stopping" or "stopped" is a no-op that returns True, so a double-click
    on Stop cannot spawn two workers.

    Callers that need the container gone before continuing (eviction followed
    by launch on the same GPU) MUST use stop_instance_by_id instead.
    """
    with phase("stop_instance.schedule_async", inst=inst_id[:12]):
        with instances_lock:
            inst = instances.get(inst_id)
            if inst is None:
                return False
            if inst["status"] in ("stopping", "stopped"):
                return True
            container_id = inst.get("container_id")
            inst["status"] = "stopping"
            inst.pop("_claim_token", None)
            inst.pop("_claim_fresh", None)
        save_state()
    _publish_cluster_heartbeat_safe()

    if container_id is None:
        # Nothing for docker to do; finish the transition inline.
        _finalize_stop(inst_id)
        return True

    threading.Thread(
        target=_finalize_stop_async, args=(inst_id, container_id),
        name=f"stop-{inst_id[:12]}", daemon=True,
    ).start()
    return True


def _finalize_stop_async(inst_id: str, container_id: str) -> None:
    """Background worker for stop_instance_async: runs the docker stop then the
    common finalize step. try/finally ensures we always land in "stopped" even
    if the docker call itself raises (stop_container already swallows Docker
    errors internally, so this is belt-and-braces)."""
    try:
        with phase("stop_instance.async_stop_container",
                   inst=inst_id[:12], cid=container_id[:12]):
            stop_container(container_id)
    finally:
        _finalize_stop(inst_id)


def _finalize_stop(inst_id: str) -> None:
    """Terminal step for both async paths: flip status to stopped, release
    proxy/gate resources, persist, publish a fresh heartbeat so peers observe
    the terminal transition immediately."""
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is not None:
            inst["status"] = "stopped"
            inst["container_id"] = None
    with phase("stop_instance.async_release_reservations", inst=inst_id[:12]):
        release_instance_reservations(inst_id)
    with phase("stop_instance.async_save_state", inst=inst_id[:12]):
        save_state()
    _publish_cluster_heartbeat_safe()


def _publish_cluster_heartbeat_safe() -> None:
    """Fire-and-forget cluster heartbeat piggyback used after a state
    transition (async stop start / finish, launch success). Cheap when
    clustering is off (publish_cluster_heartbeat short-circuits) and best
    effort when the shared DB is degraded (already swallowed internally).
    Wrapped once here so callers don't have to know about the import cycle."""
    try:
        from api.cluster import publish_cluster_heartbeat
        publish_cluster_heartbeat()
    except Exception as e:  # never let observability break the state transition
        logger.warning("piggyback cluster heartbeat failed: %s", e)


# Sleeps whose container is still stopping: inst_id -> Event set once it's gone.
# The status turns "sleeping" before the stop so new requests wake the instance
# rather than reach a dying container; a wake waits on this so it doesn't start
# a second container under the same name (Docker 409) or on a port the old one
# still holds (which would mark the instance stopped).
_pending_sleep_stops_lock = threading.Lock()
_pending_sleep_stops: dict[str, threading.Event] = {}
SLEEP_STOP_WAIT_S = 60


def _wait_for_pending_sleep_stop(inst_id: str) -> None:
    with _pending_sleep_stops_lock:
        stopped = _pending_sleep_stops.get(inst_id)
    if stopped is not None and not stopped.wait(timeout=SLEEP_STOP_WAIT_S):
        logger.warning("Waking %s before its sleeping container finished stopping", inst_id)


def sleep_instance_by_id(inst_id: str, idle_since: float | None = None) -> bool:
    """Put a healthy instance to sleep. With `idle_since` (the last request
    time the idle reaper judged by), it backs out if a request has arrived since
    or one is still running: the check and the status change are under one
    lock, and request paths stamp _last_request_at before reading the status,
    so a request either stops the sleep or sees "sleeping" and wakes it."""
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is None:
            return False
        if idle_since is not None:
            last_req = inst.get("_last_request_at", inst.get("started_at", 0))
            if (inst.get("status") != "healthy" or last_req != idle_since
                    or inflight_count(inst_id) > 0):
                return False
        container_id = inst.get("container_id")
        inst["status"] = "sleeping"
        inst["container_id"] = None
        stopped = threading.Event()
        with _pending_sleep_stops_lock:
            _pending_sleep_stops[inst_id] = stopped
    try:
        if container_id:
            stop_container(container_id)
    finally:
        with _pending_sleep_stops_lock:
            if _pending_sleep_stops.get(inst_id) is stopped:
                del _pending_sleep_stops[inst_id]
        stopped.set()
    refresh_gate(inst_id)
    save_state()
    logger.info("Instance %s put to sleep (idle timeout)", inst_id)
    return True


def _restore_restarted_instance(old: dict) -> None:
    """Restore a removed instance record if restart launch fails.

    A sleeping record only goes back as sleeping if its ports are free again:
    a concurrent start may have claimed them while the restart pulled, and
    two records claiming one port is exactly what #179 is about. Otherwise it
    comes back stopped (its ports given back), listener not started."""
    restore_sleeping = old["status"] == "sleeping"
    with _port_claim_lock:
        if restore_sleeping:
            reserved = _reserved_ports(exclude_instance_id=old["id"])
            internal_port = old.get("_internal_port")
            ports = {old["port"]} | ({internal_port} if internal_port else set())
            if ports & reserved:
                restore_sleeping = False
                # Stopped: the ports are back in the pool (a stopped record
                # reserves nothing); the internal port stays as a preference
                # for the next start, it is not held.
                old = {**old, "status": "stopped", "container_id": None}
        with instances_lock:
            if old["id"] in instances:
                return  # something else (a wake, a relaunch) owns the id now
            instances[old["id"]] = old

    if restore_sleeping:
        internal_port = old.get("_internal_port")
        if internal_port:
            try:
                start_idle_proxy(old["id"], old["port"], internal_port)
            except OSError as e:
                # The port was taken between the check and the bind: the
                # instance comes back stopped, not half-sleeping (#179).
                logger.warning("Could not restore idle proxy for %s: %s - marking stopped",
                               old["id"][:8], e)
                with instances_lock:
                    inst = instances.get(old["id"])
                    if inst is old:
                        inst["status"] = "stopped"
        max_concurrent = old.get("config", {}).get("max_concurrent", 0)
        if max_concurrent > 0:
            create_gate(
                old["id"],
                max_concurrent,
                old.get("config", {}).get("max_queue_depth", 200),
                model_path=old["model_path"],
                share_queue=old.get("config", {}).get("share_queue", False),
            )


def release_instance_reservations(inst_id: str) -> None:
    """Release proxy/gate resources tied to a public instance port."""
    stop_idle_proxy(inst_id)
    remove_gate(inst_id)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@bp.route("/api/instances/container-stats", methods=["GET"])
def api_container_stats():
    """Return CPU% and memory usage for all healthy/starting containers in parallel."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with instances_lock:
        targets = {
            inst_id: inst["container_id"]
            for inst_id, inst in instances.items()
            if inst.get("status") in ("healthy", "starting")
            and inst.get("container_id")
        }

    if not targets:
        return jsonify({})

    # GPU info - query once, map per instance
    from core.gpu import get_vendor, query_gpus
    vendor = get_vendor()
    with phase("container_stats.query_gpus"):
        all_gpus = query_gpus() or []  # [{index, name, ...}]
    gpu_map = {g["index"]: g["name"] for g in all_gpus}

    def _gpu_labels(inst_id: str) -> list[str]:
        with instances_lock:
            inst = instances.get(inst_id)
            if not inst:
                return []
        # An instance given no GPU (llama.cpp's GPU Layers = 0, whisper.cpp's
        # CPU Only) isn't labelled with one: the engine's own rule, as
        # _run_container applies it.
        config = inst.get("config") or {}
        if get_engine(config, inst.get("model_path")).gpu_attachment(config, vendor) == "none":
            return []
        if vendor not in ("cuda", "rocm", "intel", "vulkan") or not gpu_map:
            return []
        effective = _resolve_gpu_devices(inst.get("config", {}).get("gpu_devices"))
        if effective:
            indices = [int(x.strip()) for x in effective.split(",") if x.strip().isdigit()]
        else:
            indices = sorted(gpu_map.keys())
        return [f"{gpu_map[i]} [{i}]" for i in indices if i in gpu_map]

    client = get_docker_client()

    def _fetch(inst_id: str, container_id: str):
        try:
            c = client.containers.get(container_id)
            raw = c.stats(stream=False)

            # CPU %
            cpu = raw.get("cpu_stats", {})
            precpu = raw.get("precpu_stats", {})
            cpu_usage = cpu.get("cpu_usage", {}).get("total_usage", 0)
            precpu_usage = precpu.get("cpu_usage", {}).get("total_usage", 0)
            sys_usage = cpu.get("system_cpu_usage", 0)
            presys_usage = precpu.get("system_cpu_usage", 0)
            num_cpus = cpu.get("online_cpus") or len(cpu.get("cpu_usage", {}).get("percpu_usage") or []) or 1
            cpu_delta = cpu_usage - precpu_usage
            sys_delta = sys_usage - presys_usage
            cpu_pct = round((cpu_delta / sys_delta) * num_cpus * 100, 1) if sys_delta > 0 else 0.0

            # Memory
            mem = raw.get("memory_stats", {})
            mem_used = mem.get("usage", 0)
            cache = mem.get("stats", {}).get("cache", 0)
            mem_used = max(0, mem_used - cache)
            mem_limit = mem.get("limit", 0)

            return inst_id, {
                "cpu_pct": cpu_pct,
                "num_cpus": num_cpus,
                "mem_used_mb": round(mem_used / (1024 * 1024)),
                "mem_limit_mb": round(mem_limit / (1024 * 1024)),
            }
        except Exception:
            return inst_id, None

    results = {}
    with phase("container_stats.docker_stats", n=len(targets)):
        with ThreadPoolExecutor(max_workers=min(len(targets), 8)) as ex:
            futures = {ex.submit(_fetch, iid, cid): iid for iid, cid in targets.items()}
            for f in as_completed(futures):
                inst_id, stat = f.result()
                if stat is not None:
                    results[inst_id] = stat

    # Attach GPU labels and CPU quota (derived from config, no container inspection needed)
    for inst_id in targets:
        labels = _gpu_labels(inst_id)
        with instances_lock:
            inst = instances.get(inst_id)
            threads = inst.get("config", {}).get("threads") if inst else None
        cpu_quota = int(threads) if threads else None
        entry = results.setdefault(inst_id, {})
        entry["gpus"] = labels
        entry["cpu_quota"] = cpu_quota

    return jsonify(results)


@bp.route("/api/next-port")
def api_next_port():
    port = find_available_port()
    if port is None:
        return jsonify({"error": "No ports available", "port": None}), 409
    return jsonify({"port": port})


@bp.route("/api/instances", methods=["GET"])
def api_instances_list():
    with instances_lock:
        safe = [_public_instance(inst) for inst in instances.values()]
    return jsonify(safe)


@bp.route("/api/preview-command", methods=["POST"])
def api_preview_command():
    """Return the shell-escaped llama-server command that a Launch with this
    body would produce - the exact same flag-emission logic as a real launch,
    fed through build_llama_cmd, joined with shlex.

    Serves the "Copy llama.cpp command" button in the launch settings modal.
    We deliberately DO NOT re-implement the flag emission on the client:
    build_llama_cmd is 200+ lines of empty-means-auto / whitelist / tri-state
    rules with explicit comments warning against drift, so the browser calls
    back here for the canonical rendering. That also guarantees the button
    stays honest as those rules evolve - one code path, one source of truth.

    body = the same JSON the /api/instances POST handler accepts (whatever
    readLaunchForm sends). Only model_path is required; every other field
    falls back to build_llama_cmd's own defaults, which mirror llama.cpp's.

    Returns {"command": "llama-server --model ... --port 8000 ..."}.

    Note: the model path is emitted verbatim - it's the CONTAINER-visible
    path llama-server actually reads inside the sibling container, not the
    host path. Users copying this to run llama-server directly on the host
    will need to swap the prefix; the UI hint alongside the button says so.
    """
    import shlex
    body = request.get_json(force=True) or {}
    model_path = (body.get("model_path") or "").strip()
    if not model_path:
        return jsonify({"error": "model_path is required"}), 400
    try:
        port = int(body.get("port", 8000))
    except (TypeError, ValueError):
        port = 8000
    # build_llama_cmd is defensive against un-normalized input (re-lowers
    # cache types, folds legacy flash_attn booleans, whitelist-filters
    # reasoning_format / load_mode), so we can hand it the raw form body
    # instead of routing through launch_instance's kwarg surface. Any
    # invalid combinations that would fail at launch will fail at launch;
    # preview's job is to reflect what llamaMan would emit, not to
    # duplicate the parse_* validators.
    flags = build_llama_cmd(model_path, port, body)
    command = shlex.join(["llama-server", *flags])
    return jsonify({"command": command})


@bp.route("/api/instances", methods=["POST"])
def api_instances_create():
    body = request.get_json(force=True)
    model_path = body.get("model_path", "").strip()
    if not model_path:
        return jsonify({"error": "model_path is required"}), 400

    # A context size only for an engine that has one (not whisper.cpp).
    launch_engine = get_engine(body, model_path)
    if launch_engine.reads_field("ctx_size"):
        ctx_size, ctx_err = _parse_required_positive_int(body, "ctx_size")
        if ctx_err:
            return jsonify({"error": ctx_err}), 400
    else:
        ctx_size = launch_engine.default_ctx_size
    proxy_sampling_config, proxy_sampling_err = parse_proxy_sampling_config(body)
    if proxy_sampling_err:
        return jsonify({"error": proxy_sampling_err}), 400
    spec_config, spec_err = parse_spec_config(body)
    if spec_err:
        return jsonify({"error": spec_err}), 400
    mmproj_config, mmproj_err = parse_mmproj_config(
        body, get_engine(body, model_path).image_input_enabled(body))
    if mmproj_err:
        return jsonify({"error": mmproj_err}), 400
    loop_count_config, loop_count_err = parse_loop_count(body)
    if loop_count_err:
        return jsonify({"error": loop_count_err}), 400
    dry_config, dry_err = parse_dry_config(body)
    if dry_err:
        return jsonify({"error": dry_err}), 400
    loop_detect_config, loop_detect_err = parse_loop_detect_config(body)
    if loop_detect_err:
        return jsonify({"error": loop_detect_err}), 400
    thinking_config, thinking_err = parse_thinking_config(
        body, get_engine(body, model_path).thinking_levels(model_path))
    if thinking_err:
        return jsonify({"error": thinking_err}), 400
    token_limits_config, token_limits_err = parse_token_limits_config(body)
    if token_limits_err:
        return jsonify({"error": token_limits_err}), 400
    engine, engine_options, engine_err = validate_launch(body, model_path, get_vendor())
    if engine_err:
        return jsonify({"error": engine_err}), 400

    incoming_excluded = excluded_from_max_models(body)
    confirm_overcommit = bool(body.get("confirm_overcommit", False))
    if _admin_ui_enforces_eviction():
        _evict_instances_for_ui_launch_if_needed(
            incoming_excluded=incoming_excluded,
        )
    elif _would_ui_launch_exceed_limit(incoming_excluded=incoming_excluded) and not confirm_overcommit:
        return jsonify({
            "error": f"You're about to launch an instance beyond the model limit ({rs.max_models()}). Do you want to proceed?",
            "confirm_required": True,
        }), 409

    inst, err = launch_instance(
        # Only an explicit user confirmation skips the claim-time limit
        # check. The eviction branch passes "enforce": eviction ran first and
        # may have freed nothing (pending claims are never victims), and a
        # concurrent launch could take the slot between eviction and the
        # claim - the claim-time check catches both (#179).
        limit_policy="confirmed" if confirm_overcommit else "enforce",
        model_path=model_path,
        port=int(body.get("port", 8000)),
        n_gpu_layers=int(body.get("n_gpu_layers", -1)),
        n_cpu_moe_layers=int(body.get("n_cpu_moe_layers", 0) or 0),
        ctx_size=ctx_size,
        threads=body.get("threads"),
        threads_batch=body.get("threads_batch"),
        memory_limit=body.get("memory_limit", "").strip() or None,
        parallel=body.get("parallel"),
        kv_unified=body.get("kv_unified", "auto"),
        batch_size=body.get("batch_size"),
        ubatch_size=body.get("ubatch_size"),
        extra_args=body.get("extra_args", "").strip(),
        ple_path=(body["ple_path"] or "").strip() if "ple_path" in body else None,
        gpu_devices=body.get("gpu_devices", "").strip() or None,
        split_mode=body.get("split_mode", "").strip(),
        tensor_split=body.get("tensor_split", "").strip(),
        flash_attn=body.get("flash_attn", "auto"),
        reasoning_format=body.get("reasoning_format", "auto"),
        load_mode=body.get("load_mode", "auto"),
        **loop_count_config,
        cache_type_k=body.get("cache_type_k", "").strip(),
        cache_type_v=body.get("cache_type_v", "").strip(),
        idle_timeout_min=int(body.get("idle_timeout_min", 0)),
        max_concurrent=int(body.get("max_concurrent", 0)),
        max_queue_depth=int(body.get("max_queue_depth", 200)),
        share_queue=bool(body.get("share_queue", False)),
        share_queue_group=body.get("share_queue_group", ""),
        share_queue_fallback=bool(body.get("share_queue_fallback", False)),
        embedding_model=bool(body.get("embedding_model", False)),
        exclude_from_max_models=incoming_excluded,
        webui_enabled=body.get("webui_enabled", True) is not False,
        auto_restart_on_crash=bool(body.get("auto_restart_on_crash", False)),
        image=body.get("image", "").strip() or None,
        web_hosts=[_browser_host()],
        engine=engine,
        engine_options=engine_options,
        **spec_config,
        **mmproj_config,
        **proxy_sampling_config,
        **dry_config,
        **loop_detect_config,
        **thinking_config,
        **token_limits_config,
    )
    if err:
        code = 409 if _is_conflict(err) else 500
        return jsonify({"error": err}), code
    return jsonify(_public_instance(inst)), 201


@bp.route("/api/instances/<inst_id>", methods=["DELETE"])
def api_instances_delete(inst_id):
    """Non-blocking stop: mark stopping, publish heartbeat, run docker stop on
    a background thread. Returns 202 with the transient status so the UI can
    react immediately instead of waiting through the SIGTERM grace. See
    stop_instance_async for the state machine and why user-triggered stops go
    this route while eviction still uses the sync one."""
    if not stop_instance_async(inst_id):
        return jsonify({"error": "Not found"}), 404
    return jsonify({"status": "stopping"}), 202


@bp.route("/api/instances/stop-all", methods=["POST"])
def api_instances_stop_all():
    """Stop every instance on this node that isn't already stopped or
    stopping (the dashboard's per-node stop button; peers reach it through
    the cluster proxy). Same non-blocking stop as DELETE /api/instances/<id>."""
    with instances_lock:
        ids = [i for i, inst in instances.items()
               if inst.get("status") not in ("stopping", "stopped")]
    stopping = [i for i in ids if stop_instance_async(i)]
    return jsonify({"status": "stopping", "stopping": stopping, "count": len(stopping)}), 202


@bp.route("/api/instances/<inst_id>/restart", methods=["POST"])
def api_instances_restart(inst_id):
    body = request.get_json(silent=True) or {}
    with _wakes_lock:
        if inst_id in _wakes:
            # A wake (proxy on-request, monitor auto-restart, kb) already has a
            # container coming up for this id: restarting now would pop the
            # record under it and orphan its container (#179).
            return jsonify({"error": "instance is already starting"}), 409
    with instances_lock:
        old = instances.get(inst_id)
        if old is None:
            return jsonify({"error": "Not found"}), 404
        if old["status"] not in ("stopped", "sleeping"):
            return jsonify({"error": "Instance must be stopped or sleeping before restarting"}), 409
        if _claim_is_pending(old):
            return jsonify({"error": "instance is already starting"}), 409
        old = {
            **old,
            "config": _merge_preset_into_config(old["model_path"], old.get("config", {})),
            "stats": dict(old.get("stats", {})),
        }
        model_path = old["model_path"]
        config = old["config"]
        preferred_port = old["port"]

    refused = unknown_engine_error(config)
    if refused:
        return jsonify({"error": refused}), 409

    # A sleeping instance whose container is still inside its stop grace:
    # wait, so the restart doesn't pick a port the dying container still
    # holds or race its stop transition (#179).
    _wait_for_pending_sleep_stop(inst_id)

    incoming_excluded = excluded_from_max_models(config)
    confirm_overcommit = bool(body.get("confirm_overcommit", False))
    if _admin_ui_enforces_eviction():
        _evict_instances_for_ui_launch_if_needed(
            incoming_excluded=incoming_excluded,
            exclude_instance_id=inst_id,
        )
    elif _would_ui_launch_exceed_limit(
        incoming_excluded=incoming_excluded,
        exclude_instance_id=inst_id,
    ) and not confirm_overcommit:
        return jsonify({
            "error": f"You're about to launch an instance beyond the model limit ({rs.max_models()}). Do you want to proceed?",
            "confirm_required": True,
        }), 409

    # Re-check and pop atomically. Between the checks above and here the route
    # may have evicted instances and waited on stop graces - long enough for a
    # wake to register. Taking _wakes_lock first mirrors the wake's own lock
    # order (wakes -> instances), so a wake either registered before us (we
    # refuse) or registers after our pop (it finds no record and returns
    # False). Nobody takes _wakes_lock while holding instances_lock (#179).
    with _wakes_lock:
        if inst_id in _wakes:
            return jsonify({"error": "instance is already starting"}), 409
        with instances_lock:
            cur = instances.get(inst_id)
            if (cur is None
                    or cur["status"] not in ("stopped", "sleeping")
                    or _claim_is_pending(cur)):
                return jsonify({"error": "instance is already starting"}), 409
            instances.pop(inst_id, None)
        release_instance_reservations(inst_id)   # leaf locks only; our record is gone

    # Its old port if still free, otherwise the next free one (#160).
    port = pick_port(preferred_port, _reserved_ports(), PORT_RANGE_START, PORT_RANGE_END)
    if port is None:
        _restore_restarted_instance(old)
        save_state()
        return jsonify({"error": "No ports available"}), 409

    inst, err = launch_instance(
        # A Strata instance runs under its model id; relaunch it from the file
        # it was started from so that file's folder is mounted again.
        model_path=config.get("engine_source_path") or model_path,
        port=port,
        image=config.get("image"),
        web_hosts=[*(config.get("web_hosts") or []), _browser_host()],
        engine=config.get("engine"),
        # Only an explicit confirm skips the claim-time limit check; the
        # eviction branch or a slot taken by a concurrent start mid-pull is
        # caught by the claim instead (409 below) (#179).
        limit_policy="confirmed" if confirm_overcommit else "enforce",
        **launch_kwargs_from_config(config, model_path),
    )
    if err:
        _restore_restarted_instance(old)
        save_state()
        code = 409 if _is_conflict(err) else 500
        return jsonify({"error": err}), code

    return jsonify(_public_instance(inst)), 201


@bp.route("/api/instances/<inst_id>", methods=["GET"])
def api_instances_get(inst_id):
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is None:
            return jsonify({"error": "Not found"}), 404
        d = _public_instance(inst)
    return jsonify(d)


@bp.route("/api/instances/<inst_id>/remove", methods=["DELETE"])
def api_instances_remove(inst_id):
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is None:
            return jsonify({"error": "Not found"}), 404
        if inst["status"] not in ("stopped",):
            return jsonify({"error": "Instance must be stopped before removing"}), 409
        container_id = inst.get("container_id")
    if container_id:
        stop_container(container_id)
    release_instance_reservations(inst_id)
    with instances_lock:
        instances.pop(inst_id, None)
    save_state()
    return jsonify({"status": "removed"})


@bp.route("/api/instances/<inst_id>/logs")
def api_instance_logs(inst_id):
    with instances_lock:
        inst = instances.get(inst_id)
    if inst is None:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"lines": read_log_file(inst["log_file"])})


@bp.route("/api/instances/<inst_id>/logs/stream")
def api_instance_logs_stream(inst_id):
    with instances_lock:
        inst = instances.get(inst_id)
    if inst is None:
        return jsonify({"error": "Not found"}), 404
    return Response(stream_log_file(inst["log_file"]),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
