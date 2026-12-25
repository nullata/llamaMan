# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import json
import threading
import time
import uuid

import os

from config import LOGS_DIR, logger
from core.helpers import (
    excluded_from_max_models, is_container_running, resolve_llama_endpoint,
    start_container_log_relay, stop_container,
)
from core.thinking import carry_thinking
from core.token_limits import token_limits_active


instances: dict[str, dict] = {}
instances_lock = threading.Lock()

downloads: dict[str, dict] = {}
downloads_lock = threading.Lock()

# Serializes the entire snapshot+write cycle in save_state so a slow
# writer can't overwrite a newer snapshot from another thread.
_save_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Start claims (#179)
#
# A start (fresh launch or wake) reserves its ports, its model-limit slot and
# a full instance record under api.instances._port_claim_lock BEFORE the slow
# container work begins. While the container is missing only because of that
# claim the record carries _claim_token and the id is registered in
# _live_claims; anything that would read "no container" as "dead" must call
# _claim_is_pending first and skip the record while the starting thread is
# still working. Liveness comes from the registry, not a clock: a deadline
# can't tell a hung Docker call from a legitimate 3-hour image pull, and
# reaping the latter starts a second container under the same name. The
# starting thread ends its claim in a finally, so only a hung thread keeps
# one open - and there, marking the record stopped would only collide with
# whatever the hung call eventually produces. _claim_fresh marks a
# placeholder for a brand-new instance: those are not worth persisting (they
# die with the process), unlike a restart claim on an existing record, which
# is kept so a crash mid-restart still leaves the instance. finalize is a
# compare-and-set: if the record was stopped/removed during the pull the
# launcher must discard its container, not revive it.
# ---------------------------------------------------------------------------

_live_claims_lock = threading.Lock()
_live_claims: dict[str, str] = {}   # inst_id -> token of the start in flight


def _claim_is_pending(inst: dict) -> bool:
    """True while `inst` is a start-in-progress whose missing container is
    expected: its token is the live claim for this id. A launcher that has
    exited (success, failure, stop) ends its claim, so a record is only ever
    excused while its starting thread is actually still working."""
    token = inst.get("_claim_token")
    if not token:
        return False
    with _live_claims_lock:
        return _live_claims.get(inst["id"]) == token


def _claim_is_live_for(inst_id: str) -> bool:
    """True while any start of this instance is still in flight. Anyone about
    to start a container for this id must refuse while that holds: the first
    launcher cleans up by container name, and the name is derived from the
    id, so a second start would collide with the first's cleanup (#179)."""
    with _live_claims_lock:
        return inst_id in _live_claims


def _claim_owner(inst_id: str) -> str | None:
    """The token of the start currently in flight for this id, or None."""
    with _live_claims_lock:
        return _live_claims.get(inst_id)


def _new_claim(inst_id: str) -> str:
    token = str(uuid.uuid4())
    with _live_claims_lock:
        _live_claims[inst_id] = token
    return token


def _end_claim(inst_id: str, token: str) -> None:
    """The starting thread is finished (its finally): deregister so the
    record stops being excused and a new start of the id may begin."""
    with _live_claims_lock:
        if _live_claims.get(inst_id) == token:
            del _live_claims[inst_id]


def _stamp_claim(inst: dict, token: str, fresh: bool = False) -> None:
    inst["_claim_token"] = token
    if fresh:
        inst["_claim_fresh"] = True


def _finalize_claim(inst_id: str, token: str, updates: dict) -> bool:
    """Compare-and-set a claim: apply `updates` and clear the claim markers
    only if the record is still the one this start claimed and nobody stopped
    it meanwhile. False means the record was taken over - the caller must
    discard the container it built rather than revive it."""
    with instances_lock:
        inst = instances.get(inst_id)
        if (inst is None or inst.get("_claim_token") != token
                or inst["status"] in ("stopped", "stopping")):
            return False
        inst.pop("_claim_token", None)
        inst.pop("_claim_fresh", None)
        inst.update(updates)
        return True


def update_instance_stats(inst_id: str, tokens_per_sec: float | None = None,
                          ttft_ms: float | None = None):
    with instances_lock:
        inst = instances.get(inst_id)
        if inst is None:
            return
        stats = inst.setdefault("stats", {})
        stats["total_requests"] = stats.get("total_requests", 0) + 1
        if tokens_per_sec is not None:
            stats["last_tokens_per_sec"] = round(tokens_per_sec, 2)
        if ttft_ms is not None:
            stats["last_ttft_ms"] = round(ttft_ms, 1)


def save_state():
    from storage import get_storage
    storage = get_storage()

    # Phase-timed (LLAMAMAN_PERF_LOG=1): "wait" is time blocked behind another
    # in-flight save, "write" is the backend write itself (a full delete+insert
    # of every row on MariaDB). One line for the whole save at the end.
    from core.perf import phase
    with phase("save_state.total"):
      t_wait0 = time.monotonic()
      with _save_lock:
        t_wait = time.monotonic() - t_wait0
        inst_list = []
        with instances_lock:
            for inst in instances.values():
                if inst.get("_claim_fresh"):
                    # A placeholder for a brand-new instance mid-claim: it
                    # dies with the process, persisting it would only resurrect
                    # a phantom (#179).
                    continue
                inst_list.append({
                    "id": inst["id"],
                    "model_name": inst["model_name"],
                    "model_path": inst["model_path"],
                    "port": inst["port"],
                    "container_id": inst.get("container_id", ""),
                    "container_name": inst.get("container_name", ""),
                    "status": inst["status"],
                    "log_file": inst.get("log_file", ""),
                    "config": inst.get("config", {}),
                    "started_at": inst.get("started_at", 0),
                    "llamaman_managed": inst.get("_llamaman_managed", False),
                    "internal_port": inst.get("_internal_port"),
                    "stats": inst.get("stats", {}),
                })

        dl_list = []
        with downloads_lock:
            for dl in downloads.values():
                row = {
                    "id": dl["id"],
                    "repo_id": dl["repo_id"],
                    "filename": dl.get("filename", ""),
                    "dest_path": dl.get("dest_path", ""),
                    "status": dl["status"],
                    "log_file": dl.get("log_file", ""),
                    "started_at": dl.get("started_at", 0),
                    "hf_token_id": dl.get("_hf_token_id", ""),
                    "per_model_speed_limit_mbps": dl.get("per_model_speed_limit_mbps", 0),
                    "retry_attempts": dl.get("retry_attempts", 0),
                    # Set only for model-update re-pulls. Persisted (not
                    # underscore-prefixed) so a restart mid-update still knows
                    # to swap the staged files in when the retry finishes.
                    "update_model_path": dl.get("update_model_path", ""),
                    "update_temp_dir": dl.get("update_temp_dir", ""),
                    "update_sha256": dl.get("update_sha256", ""),
                }
                # Pinned revision / engine model of an engine pre-download
                # (api/engines.py); only written when set, so ordinary
                # download rows are unchanged.
                for key in ("revision", "engine_model", "engine"):
                    if dl.get(key):
                        row[key] = dl[key]
                if dl.get("_only_files"):
                    # The files a whole-repo download's engine picked (#206).
                    row["only_files"] = list(dl["_only_files"])
                dl_list.append(row)

        t_write0 = time.monotonic()
        try:
            from core.cluster import get_node_id
            storage.save_state(inst_list, dl_list, node_id=get_node_id())
        except Exception as e:
            logger.warning("Failed to save state: %s", e)
        finally:
            from config import PERF_LOG
            if PERF_LOG:
                logger.info(
                    "perf save_state.write %.0fms  wait=%.0fms  insts=%d dls=%d",
                    (time.monotonic() - t_write0) * 1000.0, t_wait * 1000.0,
                    len(inst_list), len(dl_list))


def adopt_orphans() -> int:
    """Find running llama-server containers not tracked by the manager and adopt them.

    Scans Docker containers with the llamaman label. Returns the count adopted.
    """
    from core.engines import get_engine
    from core.helpers import list_llama_containers

    containers = list_llama_containers()
    if not containers:
        return 0

    adopted = 0
    from storage import get_storage
    storage = get_storage()

    with instances_lock:
        tracked_ids = {inst.get("container_id") for inst in instances.values() if inst.get("container_id")}
        active_ports = {inst["port"] for inst in instances.values() if inst["status"] not in ("stopped",)}

    for container in containers:
        cid = container.id
        if cid in tracked_ids:
            continue

        labels = container.labels or {}
        inst_id = labels.get("llamaman.instance_id")
        model_path = labels.get("llamaman.model_path")
        port_str = labels.get("llamaman.port")
        config_str = labels.get("llamaman.config", "{}")

        if not inst_id or not model_path or not port_str:
            continue

        try:
            port = int(port_str)
        except ValueError:
            continue

        if port in active_ports:
            # Only a container whose record is fully live conflicts. One whose
            # record is a pending start-claim (#179) IS this container's
            # tracked record - the launch just hasn't written the id back yet.
            with instances_lock:
                tracked = instances.get(inst_id)
            if tracked is not None and _claim_is_pending(tracked):
                continue
            logger.warning(
                "Orphan container %s on port %d conflicts with a tracked instance - stopping",
                cid[:12], port,
            )
            stop_container(cid)
            continue

        try:
            config = json.loads(config_str)
        except Exception:
            config = {}

        from core.helpers import preset_path_for
        preset = storage.get_preset(preset_path_for(model_path, config)) or {}
        orphan_config = {
            **config,
            "embedding_model": preset.get("embedding_model", config.get("embedding_model", False)),
            "exclude_from_max_models": excluded_from_max_models(preset if preset else config),
            "proxy_sampling_override_enabled": preset.get("proxy_sampling_override_enabled", False),
            "proxy_sampling_temperature": preset.get("proxy_sampling_temperature", 0.8),
            "proxy_sampling_top_k": preset.get("proxy_sampling_top_k", 40),
            "proxy_sampling_top_p": preset.get("proxy_sampling_top_p", 0.95),
            "proxy_sampling_presence_penalty": preset.get("proxy_sampling_presence_penalty", 0.0),
            "thinking_override": preset.get("thinking_override", ""),
            "thinking_budget_tokens_override": preset.get("thinking_budget_tokens_override"),
            "max_tokens_override": preset.get("max_tokens_override"),
            "token_limit_mode": preset.get("token_limit_mode", "fill"),
        }
        carry_thinking(orphan_config, preset)    # drops an old Thinking Effort the preset no longer has

        container_name = container.name
        adopt_host, adopt_port = resolve_llama_endpoint(container_name, port)
        # Mint a log path so the /logs endpoints have a file to read; the
        # relay below appends to it. Adopted orphans were launched outside
        # this process (either by a llamaman we no longer are or by a hand
        # `docker run` matching our label), so there is no prior file.
        adopt_log_file = os.path.join(LOGS_DIR, f"{inst_id}.log")
        inst = {
            "id": inst_id,
            "model_name": get_engine(orphan_config, model_path).display_name(model_path),
            "model_path": model_path,
            "port": port,
            "status": "starting",  # poller will verify and flip to healthy
            "container_id": cid,
            "container_name": container_name,
            "log_file": adopt_log_file,
            "config": orphan_config,
            "started_at": time.time(),
            "_server_host": adopt_host,
            "_server_port": adopt_port,
            "_last_request_at": time.time(),
            "stats": {
                "model_load_time_s": None,
                "last_tokens_per_sec": None,
                "last_ttft_ms": None,
                "total_requests": 0,
                "crash_count": 0,
            },
        }
        with instances_lock:
            instances[inst_id] = inst
            tracked_ids.add(cid)
            active_ports.add(port)

        # Log relay: this process never spawned the container's launch-time
        # relay (that only runs inside _run_container), so without this the
        # /logs and /logs/stream endpoints would return nothing for adopted
        # instances. follow_from_now avoids replaying the container's
        # historical output into a fresh file.
        start_container_log_relay(cid, adopt_log_file, follow_from_now=True)

        logger.info(
            "Adopted orphan container %s port %d model %s%s",
            cid[:12], port, inst["model_name"],
            " [embedding]" if orphan_config.get("embedding_model") else "",
        )
        adopted += 1

    if adopted > 0:
        save_state()

    return adopted


def load_state():
    """Restore instance and download history from disk on startup.

    For instances that were running when we last saved:
    - If the container is still running, reattach to it.
    - If the container is gone, mark the instance as stopped (or sleeping if it has a proxy).

    Returns a list of (inst_id, proxy_port, internal_port) tuples for
    instances that need their idle proxies restarted.
    """
    from proxy import create_gate
    from storage import get_storage
    from core.cluster import get_node_id
    storage = get_storage()

    node_id = get_node_id()
    saved_instances = storage.load_instances(node_id)
    saved_downloads = storage.load_downloads(node_id)

    restore_proxies = []

    for entry in saved_instances:
        config = entry.get("config", {})
        idle_timeout = config.get("idle_timeout_min", 0)
        max_concurrent = config.get("max_concurrent", 0)
        internal_port = entry.get("internal_port")
        saved_status = entry.get("status", "stopped")
        saved_container_id = entry.get("container_id", "")
        container_name = entry.get("container_name", "")
        has_proxy = internal_port and (
            idle_timeout > 0
            or max_concurrent > 0
            or config.get("proxy_sampling_override_enabled", False)
            or bool(config.get("thinking_override"))
            or token_limits_active(config)
        )

        if saved_status in ("stopped", "stopping"):
            # User explicitly stopped it (or crashed mid async-stop grace). If a
            # container somehow still exists, kill it - "stopping" persisted
            # means the docker stop never got to complete, so treat exactly like
            # "stopped" on restore and let the orphan reaper mop up whatever the
            # SIGTERM grace didn't reach.
            if saved_container_id and is_container_running(saved_container_id):
                logger.info("Stopping orphaned %s instance container %s",
                            saved_status, saved_container_id[:12])
                stop_container(saved_container_id)
            restored_status = "stopped"
            saved_container_id = ""
        elif saved_status in ("healthy", "starting"):
            if saved_container_id and is_container_running(saved_container_id):
                restored_status = "starting"  # poller will flip to healthy
                logger.info("Reattaching to orphaned instance %s (container %s)",
                            entry.get("model_name", "?"), saved_container_id[:12])
            elif has_proxy:
                restored_status = "sleeping"
                saved_container_id = ""
            else:
                restored_status = "stopped"
                saved_container_id = ""
        elif saved_status == "sleeping":
            if has_proxy:
                restored_status = "sleeping"
            else:
                restored_status = "stopped"
            saved_container_id = ""
        else:
            restored_status = "stopped"
            saved_container_id = ""

        if container_name:
            restore_host, restore_port = resolve_llama_endpoint(
                container_name, internal_port or entry.get("port", 0))
        else:
            restore_host, restore_port = "localhost", None

        inst = {
            "id": entry["id"],
            "model_name": entry["model_name"],
            "model_path": entry["model_path"],
            "port": entry.get("port", 0),
            "status": restored_status,
            "container_id": saved_container_id,
            "container_name": container_name,
            "log_file": entry.get("log_file", ""),
            "config": config,
            "started_at": entry.get("started_at", 0),
            "_server_host": restore_host,
            "_server_port": restore_port,
            "_llamaman_managed": entry.get("llamaman_managed", False),
            "_last_request_at": time.time(),
            "stats": entry.get("stats", {
                "model_load_time_s": None,
                "last_tokens_per_sec": None,
                "last_ttft_ms": None,
                "total_requests": 0,
            }),
        }
        if internal_port:
            inst["_internal_port"] = internal_port
        instances[inst["id"]] = inst

        # Rebuild in-memory-only pieces that die with the previous llamaman
        # process. Both apply to reattached-running ("starting") and restored
        # sleeping instances - previously this block only handled "sleeping",
        # so a healthy instance whose container survived a llamaman restart
        # would come back with its sidecar port unbound (the werkzeug server
        # for the public 8000-8020 lived in the old process and died with it)
        # and without its RequestGate - which meant `_public_instance` dropped
        # the `queue` field, the "Queue N/M active · K queued" indicator
        # disappeared from the UI, and the compat proxy at :42069 stopped
        # enforcing max_concurrent for hits routed to this instance.
        #  - restore_proxies drives app.py's post-boot start_idle_proxy loop,
        #    which rebinds the public port and installs the wake-on-request /
        #    forward-to-internal-port WSGI app. `has_proxy` gates it: only
        #    instances that were launched with a sidecar (idle_timeout,
        #    max_concurrent, or proxy sampling overrides) had one to restore.
        #  - create_gate rebuilds the RequestGate. Gated on max_concurrent > 0
        #    to match the launch path in api/instances.py; create_gate itself
        #    also short-circuits at max_concurrent <= 0 so this is defense in
        #    depth.
        if restored_status in ("starting", "sleeping") and has_proxy:
            restore_proxies.append((inst["id"], inst["port"], internal_port))
        if restored_status in ("starting", "sleeping") and max_concurrent > 0:
            create_gate(inst["id"], max_concurrent,
                        config.get("max_queue_depth", 200),
                        model_path=inst["model_path"],
                        share_queue=config.get("share_queue", False))

        # Log relay: the daemon thread the previous llamaman process spawned
        # died with that process, so /logs would return only stale content
        # (up to the restart) and /logs/stream would hang without new lines
        # while the container is still writing to docker. Rebuild it here
        # for the reattached-running case. follow_from_now prevents replaying
        # historical output that's already in the file. Mint a path if the
        # saved row didn't carry one (older rows, or an adopted-then-saved
        # instance from before the adopt path minted paths).
        if restored_status == "starting" and saved_container_id:
            if not inst["log_file"]:
                inst["log_file"] = os.path.join(LOGS_DIR, f"{inst['id']}.log")
            start_container_log_relay(saved_container_id, inst["log_file"],
                                      follow_from_now=True)

    for entry in saved_downloads:
        status = entry.get("status", "failed")
        if status == "downloading":
            status = "failed"
        dl = {
            "id": entry["id"],
            "repo_id": entry["repo_id"],
            "filename": entry.get("filename", ""),
            "dest_path": entry.get("dest_path", ""),
            "status": status,
            "pid": 0,
            "log_file": entry.get("log_file", ""),
            "started_at": entry.get("started_at", 0),
            "_hf_token_id": entry.get("hf_token_id", ""),
            "per_model_speed_limit_mbps": entry.get("per_model_speed_limit_mbps", 0),
            "retry_attempts": entry.get("retry_attempts", 0),
            "update_model_path": entry.get("update_model_path", ""),
            "update_temp_dir": entry.get("update_temp_dir", ""),
            "update_sha256": entry.get("update_sha256", ""),
            "_process": None,
            "_log_fh": None,
        }
        for key in ("revision", "engine_model", "engine"):
            if entry.get(key):
                dl[key] = entry[key]
        if entry.get("only_files"):
            dl["_only_files"] = list(entry["only_files"])
        downloads[dl["id"]] = dl

    logger.info("Restored state: %d instances, %d downloads",
                len(saved_instances), len(saved_downloads))

    n = adopt_orphans()
    if n:
        logger.info("Startup orphan scan: adopted %d untracked llama-server container(s)", n)

    return restore_proxies
