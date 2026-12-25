# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import os
import threading
import time
from datetime import datetime, timedelta, timezone

import requests

from config import logger
from core import runtime_settings as rs
from core.helpers import is_container_running, kill_instance_process, stop_container
from core.state import (
    instances, instances_lock,
    downloads, downloads_lock,
    save_state, _claim_is_pending,
)
from proxy import idle_proxies, idle_proxies_lock, cleanup_orphan_idle_proxies, drain_gate, inflight_count

_last_cleanup_at: float = 0.0
_CLEANUP_INTERVAL = 3600  # run at most once per hour

_last_orphan_scan_at: float = 0.0
_ORPHAN_SCAN_INTERVAL = 60  # seconds

_last_stale_cleanup_at: float = 0.0
_DEFAULT_FAILED_DOWNLOAD_RETRY_COUNT = 3

_last_image_check_at: float = 0.0
_IMAGE_CHECK_INTERVAL = 3600  # check hourly whether auto-update is due

_last_request_log_prune_at: float = 0.0
_REQUEST_LOG_PRUNE_INTERVAL = 3600  # prune request_log once per hour

# Full pull of the shared tables into the local DB mirror. Write-through keeps
# the mirror seconds-fresh for rows THIS node writes, but it cannot see rows
# written by other cluster nodes - that is the only thing this pass is for, so
# once a day is plenty.
_last_db_mirror_sync_at: float = 0.0
_DB_MIRROR_SYNC_INTERVAL = 86400

# Opt-in model update scan; its interval comes from settings, not a constant.
_last_update_scan_at: float = 0.0

# Loop-detection worker: fixed 5s cadence at the poller level; per-buffer
# scan_interval_s is enforced inside worker_tick. The tick is a cheap no-op
# when the registry is empty (dict-emptiness check), so this costs nothing
# when no instance has loop detection enabled.
_last_loop_detect_tick_at: float = 0.0
_LOOP_DETECT_TICK_INTERVAL = 5

# Strata's model list, read from the installed Strata image when it changes
# (core/engines/strata.refresh_catalogue_from_image). A no-op without
# STRATA_ENABLED; otherwise one image lookup per pass.
_last_strata_catalogue_at: float = 0.0
_STRATA_CATALOGUE_INTERVAL = 60


def _run_cleanup() -> None:
    from storage import get_storage
    from api.instances import release_instance_reservations
    storage = get_storage()
    cleanup = storage.get_settings().get("cleanup", {})
    changed = False
    cleanup_patch = {}
    now = time.time()

    if cleanup.get("downloads_enabled"):
        cleanup_patch["downloads_last_run_at"] = now
        max_age_s = (cleanup.get("downloads_max_age_hours") or 24) * 3600
        cutoff = now - max_age_s
        with downloads_lock:
            to_remove = [
                did for did, dl in downloads.items()
                if dl["status"] in ("completed", "failed", "cancelled")
                and dl.get("started_at", 0) < cutoff
            ]
            for did in to_remove:
                del downloads[did]
                logger.info("Cleanup: removed download %s", did)
        if to_remove:
            changed = True

    if cleanup.get("instances_enabled"):
        cleanup_patch["instances_last_run_at"] = now
        max_age_s = (cleanup.get("instances_max_age_hours") or 24) * 3600
        cutoff = now - max_age_s
        container_ids_to_stop = []
        with instances_lock:
            to_remove = [
                iid for iid, inst in instances.items()
                if inst["status"] == "stopped"
                and inst.get("started_at", 0) < cutoff
            ]
            for iid in to_remove:
                cid = instances[iid].get("container_id")
                if cid:
                    container_ids_to_stop.append(cid)
                release_instance_reservations(iid)
                del instances[iid]
                logger.info("Cleanup: removed instance %s", iid)
        for cid in container_ids_to_stop:
            stop_container(cid)
        if to_remove:
            changed = True

    if cleanup.get("orphan_containers_enabled"):
        cleanup_patch["orphan_containers_last_run_at"] = now
        try:
            from core.helpers import list_llama_containers
            with instances_lock:
                tracked_cids = {
                    inst.get("container_id") for inst in instances.values() if inst.get("container_id")
                }
            for container in list_llama_containers(all=True):
                if container.id in tracked_cids:
                    continue
                if container.status not in ("exited", "dead", "created"):
                    continue  # running/paused ones are left for the orphan-adoption scan
                stop_container(container.id)
                logger.info(
                    "Cleanup: removed orphaned container %s (status=%s)",
                    container.id[:12], container.status,
                )
        except Exception as e:
            logger.warning("Orphan container cleanup error: %s", e)

    if changed:
        save_state()
    # Bookkeeping only. Skipped while the database is offline so an outage
    # doesn't append a worthless journal entry every cleanup pass.
    if cleanup_patch and not storage.is_degraded():
        storage.merge_settings({"cleanup": cleanup_patch})


def _is_container_dead(inst: dict) -> bool:
    """Return True if the instance's backing container is no longer running.

    A start-claim record (#179) has no container by design until its pull
    finishes - that is not a crash, so it reads alive while its starting
    thread is still working (core.state._claim_is_pending).
    """
    if _claim_is_pending(inst):
        return False
    container_id = inst.get("container_id")
    if not container_id:
        return True
    return not is_container_running(container_id)


def _run_stale_record_cleanup() -> None:
    """Remove instance records whose backing container is no longer running."""
    from storage import get_storage
    storage = get_storage()
    cleanup = storage.get_settings().get("cleanup", {})
    if not cleanup.get("stale_records_enabled"):
        return

    changed = False
    now = time.time()

    with idle_proxies_lock:
        live_proxies = set(idle_proxies.keys())

    with instances_lock:
        inst_ids = list(instances.keys())

    for inst_id in inst_ids:
        with instances_lock:
            inst = instances.get(inst_id)
            if inst is None:
                continue
            status = inst["status"]

        if status in ("starting", "healthy"):
            if _is_container_dead(inst):
                container_id = inst.get("container_id")
                crashed = False
                auto_restart = False
                with instances_lock:
                    inst = instances.get(inst_id)
                    # A "stopping" instance is being torn down on purpose - the
                    # container disappearing here is expected, not a crash.
                    if inst and inst["status"] not in ("stopped", "sleeping", "stopping"):
                        if container_id:
                            stop_container(container_id)
                        inst["container_id"] = None
                        inst["status"] = "stopped"
                        stats = inst.setdefault("stats", {})
                        stats["crash_count"] = stats.get("crash_count", 0) + 1
                        logger.info(
                            "Stale record cleanup: marked %s stopped (container dead, crashes: %d)",
                            inst_id, stats["crash_count"],
                        )
                        changed = True
                        crashed = True
                        auto_restart = bool((inst.get("config") or {}).get("auto_restart_on_crash", False))
                # Backstop for the 5s poller: redistribute queued work to peers,
                # and honor opt-in crash recovery (loop-guarded, off-thread).
                if crashed:
                    drain_gate(inst_id)
                    if auto_restart:
                        _maybe_auto_restart(inst_id)

        elif status == "sleeping":
            has_proxy = inst_id in live_proxies
            if not has_proxy:
                with instances_lock:
                    inst = instances.get(inst_id)
                    if inst and inst["status"] == "sleeping":
                        inst["status"] = "stopped"
                        logger.info(
                            "Stale record cleanup: marked sleeping %s stopped (no proxy)",
                            inst_id,
                        )
                        changed = True

    if changed:
        save_state()
    if not storage.is_degraded():
        storage.merge_settings({"cleanup": {"stale_records_last_run_at": now}})


def _get_failed_download_retry_settings() -> tuple[bool, int]:
    from storage import get_storage

    settings = get_storage().get_settings()
    retry_enabled = bool(settings.get("auto_retry_failed_downloads", False))
    try:
        retry_limit = int(settings.get("retry_count_per_failed_download", _DEFAULT_FAILED_DOWNLOAD_RETRY_COUNT))
    except (TypeError, ValueError):
        retry_limit = _DEFAULT_FAILED_DOWNLOAD_RETRY_COUNT
    return retry_enabled, max(1, retry_limit)


def _finish_model_update(dl: dict) -> str | None:
    """Swap a completed update's staged files over the live model.

    No-op for ordinary downloads. Runs only after the downloader exited 0, so
    the replaced bytes are a fully downloaded file, and the staging dir sits on
    the same filesystem so each replace is atomic. Returns an error string to
    mark the download failed, leaving the staged files in place for a retry.
    """
    model_path = dl.get("update_model_path", "")
    temp_dir = dl.get("update_temp_dir", "")
    if not model_path or not temp_dir:
        return None

    from core.model_sources import record_model_sha
    from core.model_updates import swap_in_update

    # swap_in_update lands staged files by basename - safe because this
    # staging dir holds exactly one download's targets (one file or one
    # multipart group). Staging anything else here would collide silently.
    moved, err = swap_in_update(temp_dir, os.path.dirname(model_path))
    if err:
        logger.error("Model update failed for %s: %s", model_path, err)
        return err

    sha = dl.get("update_sha256", "")
    if sha:
        try:
            record_model_sha(model_path, sha)
        except Exception as e:  # a missed stamp only costs us exactness later
            logger.warning("Could not record hash for updated model %s: %s", model_path, e)

    logger.info("Model updated: %s (%d file(s) replaced)", model_path, len(moved))
    return None


def _handle_download_exit(dl_id: str, exit_code: int) -> None:
    retry_enabled, retry_limit = _get_failed_download_retry_settings()
    should_save = False
    landed = False
    clean_up = None

    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None or dl["status"] != "downloading":
            return

        kill_instance_process(dl)
        dl["pid"] = 0

        if exit_code == 0:
            err = _finish_model_update(dl)
            # The download (or update swap) landed files in MODELS_DIR: drop
            # the request path's library cache so the new bytes are visible
            # now, not after the TTL (#181).
            from api.models import invalidate_library_cache
            invalidate_library_cache()
            landed = True
            if err:
                dl["status"] = "failed"
                dl["error"] = err
            else:
                dl["status"] = "completed"
            should_save = True
        else:
            retry_attempts = int(dl.get("retry_attempts", 0) or 0)
            if retry_enabled and retry_attempts < retry_limit:
                from api.downloads import restart_download_in_place

                err = restart_download_in_place(
                    dl,
                    reset_started_at=True,
                    increment_retry_attempts=True,
                )
                if err is None:
                    logger.info(
                        "Download auto-retried: %s (%d/%d)",
                        dl_id,
                        dl["retry_attempts"],
                        retry_limit,
                    )
                    should_save = True
                else:
                    logger.warning("Download auto-retry failed for %s: %s", dl_id, err)
                    dl["status"] = "failed"
                    should_save = True
            else:
                dl["status"] = "failed"
                should_save = True
            if dl["status"] == "failed" and not dl.get("filename"):
                # A whole repo that failed for good gives its disk space back
                # now: it can run to hundreds of GB. Retry starts over (#206).
                clean_up = dl

    if clean_up is not None:
        # After downloads_lock: the cleanup takes it.
        from api.downloads import _cleanup_download
        _cleanup_download(clean_up)
        logger.info("Failed download %s: removed its files from %s", dl_id, clean_up.get("dest_path", ""))
    if should_save:
        save_state()
    if landed:
        # Other nodes read this node's models from its cluster snapshot:
        # republish it now (#195). After downloads_lock - building the
        # snapshot takes it.
        from api.models import models_changed
        models_changed()


def auto_scan_settings():
    from core.model_updates import auto_scan_settings as _s
    return _s()


def _run_update_scan():
    try:
        from core.model_updates import run_auto_update_scan
        run_auto_update_scan()
    except Exception as e:
        logger.warning("Model update scan error: %s", e)


def _run_db_mirror_sync():
    """Refresh the local mirror from the database. No-op unless the storage
    backend is the resilient wrapper with mirroring switched on."""
    from storage import get_storage
    storage = get_storage()
    refresh = getattr(storage, "refresh_mirror", None)
    if refresh is None:
        return
    try:
        refresh()
    except Exception as e:
        logger.warning("db mirror sync error: %s", e)


def _prune_request_log():
    from storage import get_storage
    storage = get_storage()
    days = storage.get_settings().get("recording_retention_days", 30)
    try:
        days = int(days)
    except (TypeError, ValueError):
        days = 30
    if days <= 0:
        return  # 0 = keep forever
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    pruned = storage.prune_request_log(cutoff)
    if pruned:
        logger.info("request_log: pruned %d records older than %d days", pruned, days)


# Auto-restart-on-crash (opt-in per instance via config["auto_restart_on_crash"]).
# Bounded so a model that crashes on every launch (bad GGUF, OOM) can't hot-loop
# Docker forever: at most _AUTO_RESTART_MAX relaunches per instance within a
# rolling _AUTO_RESTART_WINDOW_S window. Old timestamps age out, so an instance
# that runs fine for a while and crashes much later restarts again from scratch.
_auto_restart_lock = threading.Lock()
_auto_restart_log: dict[str, list[float]] = {}
_AUTO_RESTART_MAX = 3
_AUTO_RESTART_WINDOW_S = 600


def _maybe_auto_restart(inst_id: str) -> None:
    """Relaunch a crashed instance that opted into auto-restart, unless it has
    crash-looped recently. The relaunch blocks until the model is healthy, so it
    runs on a daemon thread to keep the poller responsive. Only the crash path
    calls this - user stops and idle-sleep never reach it."""
    now = time.time()
    with _auto_restart_lock:
        recent = [t for t in _auto_restart_log.get(inst_id, ()) if now - t < _AUTO_RESTART_WINDOW_S]
        if len(recent) >= _AUTO_RESTART_MAX:
            _auto_restart_log[inst_id] = recent
            logger.warning(
                "Instance %s auto-restart suppressed: %d crashes within %ds (crash loop)",
                inst_id, len(recent), _AUTO_RESTART_WINDOW_S,
            )
            return
        recent.append(now)
        _auto_restart_log[inst_id] = recent

    def _run():
        from api.instances import relaunch_inactive_instance
        try:
            if relaunch_inactive_instance(inst_id):
                logger.info("Instance %s auto-restarted after crash", inst_id)
            else:
                logger.warning("Instance %s auto-restart failed", inst_id)
        except Exception as e:
            logger.warning("Instance %s auto-restart error: %s", inst_id, e)

    threading.Thread(target=_run, daemon=True, name=f"auto-restart-{inst_id[:8]}").start()


def _background_poller():
    global _last_cleanup_at, _last_orphan_scan_at, _last_stale_cleanup_at, _last_image_check_at
    global _last_request_log_prune_at, _last_update_scan_at, _last_db_mirror_sync_at
    global _last_loop_detect_tick_at, _last_strata_catalogue_at
    while True:
        time.sleep(5)

        now = time.time()

        # --- Loop-detection fallback scan ---
        # Inline scans (in the streaming path) handle 99% of cases; this
        # tick is a fallback for streams that emit tokens too slowly to hit
        # the inline threshold. Cheap no-op when no buffers are registered.
        if now - _last_loop_detect_tick_at >= _LOOP_DETECT_TICK_INTERVAL:
            _last_loop_detect_tick_at = now
            try:
                from core.loop_detect import worker_tick
                worker_tick()
            except Exception as e:
                logger.warning("Loop-detect tick error: %s", e)

        # --- Strata model list from its image ---
        if now - _last_strata_catalogue_at >= _STRATA_CATALOGUE_INTERVAL:
            _last_strata_catalogue_at = now
            try:
                from core.engines.strata import refresh_catalogue_from_image
                refresh_catalogue_from_image()
            except Exception as e:
                logger.warning("strata catalogue refresh error: %s", e)

        # --- Periodic cleanup ---
        if now - _last_cleanup_at >= _CLEANUP_INTERVAL:
            _last_cleanup_at = now
            try:
                _run_cleanup()
            except Exception as e:
                logger.warning("Cleanup error: %s", e)

        # --- Stale record cleanup ---
        try:
            from storage import get_storage
            stale_interval_min = (
                get_storage().get_settings()
                .get("cleanup", {})
                .get("stale_records_interval_min", 5)
            ) or 5
            stale_interval_s = stale_interval_min * 60
        except Exception:
            stale_interval_s = 300
        if now - _last_stale_cleanup_at >= stale_interval_s:
            _last_stale_cleanup_at = now
            try:
                _run_stale_record_cleanup()
            except Exception as e:
                logger.warning("Stale record cleanup error: %s", e)

        # --- Request log retention ---
        if now - _last_request_log_prune_at >= _REQUEST_LOG_PRUNE_INTERVAL:
            _last_request_log_prune_at = now
            try:
                _prune_request_log()
            except Exception as e:
                logger.warning("request_log prune error: %s", e)

        # --- DB mirror full sync ---
        # Own thread for the same reason as the update scan: a full pull walks
        # every preset and key and must not hold up health checks or the idle
        # reaper on this tick.
        if now - _last_db_mirror_sync_at >= _DB_MIRROR_SYNC_INTERVAL:
            _last_db_mirror_sync_at = now
            threading.Thread(target=_run_db_mirror_sync, name="db-mirror-sync",
                             daemon=True).start()

        # --- Model update scan (opt-in) ---
        # Runs on its own thread: a pass HEADs every model with a known repo and
        # may kick off a hash, which must not hold up health checks or the idle
        # reaper on this tick.
        try:
            scan_enabled, scan_interval = auto_scan_settings()
            if scan_enabled and now - _last_update_scan_at >= scan_interval:
                _last_update_scan_at = now
                threading.Thread(target=_run_update_scan, name="update-scan",
                                 daemon=True).start()
        except Exception as e:
            logger.warning("Model update scan scheduling error: %s", e)

        # --- Docker image auto-update ---
        if now - _last_image_check_at >= _IMAGE_CHECK_INTERVAL:
            _last_image_check_at = now
            try:
                from api.images import check_and_pull_all_if_needed
                triggered = check_and_pull_all_if_needed()
                if triggered:
                    logger.info("Image auto-update triggered for %s", ", ".join(triggered))
            except Exception as e:
                logger.warning("Image auto-update check error: %s", e)
            # Strata: fetch the newer commit and rebuild, only when its
            # repository was already downloaded from the UI.
            try:
                from core.strata_build import check_and_update_if_needed
                if check_and_update_if_needed():
                    logger.info("Strata image auto-update started")
            except Exception as e:
                logger.warning("Strata image auto-update check error: %s", e)

        # --- Periodic orphan scan ---
        if now - _last_orphan_scan_at >= _ORPHAN_SCAN_INTERVAL:
            _last_orphan_scan_at = now
            try:
                from core.state import adopt_orphans
                n = adopt_orphans()
                if n:
                    logger.info("Orphan scan: adopted %d untracked llama-server container(s)", n)
            except Exception as e:
                logger.warning("Orphan scan error: %s", e)

        # --- Instance health ---
        with instances_lock:
            inst_ids = list(instances.keys())

        removed_orphans = cleanup_orphan_idle_proxies(set(inst_ids))
        if removed_orphans:
            logger.info("Proxy cleanup: removed %d orphan idle proxy listener(s)", removed_orphans)

        for inst_id in inst_ids:
            with instances_lock:
                inst = instances.get(inst_id)
                # "stopping" is a transient state driven by the async-stop worker
                # (see stop_instance_async in api/instances.py). The container may
                # or may not exist during the SIGTERM grace, and the worker will
                # flip it to "stopped" itself. Skip health-checks and death
                # detection so we don't race the worker or spuriously bump the
                # crash counter.
                if inst is None or inst["status"] in ("stopped", "sleeping", "stopping"):
                    continue
                # A start-claim in progress (#179): its missing container is
                # expected, not a crash. Skip the whole pass (death check and
                # health probe) while its starting thread is still working.
                if _claim_is_pending(inst):
                    continue
                container_id = inst.get("container_id")
                server_host = inst.get("_server_host", "localhost")
                port = inst.get("_server_port") or inst.get("_internal_port") or inst["port"]

            # Detect container death.
            container_dead = not container_id or not is_container_running(container_id)

            if container_dead:
                auto_restart = False
                with instances_lock:
                    inst = instances.get(inst_id)
                    if inst and inst["status"] not in ("stopped", "sleeping", "stopping"):
                        if container_id:
                            stop_container(container_id)
                        inst["container_id"] = None
                        inst["status"] = "stopped"
                        stats = inst.setdefault("stats", {})
                        stats["crash_count"] = stats.get("crash_count", 0) + 1
                        logger.info("Instance %s auto-stopped (container died, crashes: %d)",
                                    inst_id, stats["crash_count"])
                        auto_restart = bool((inst.get("config") or {}).get("auto_restart_on_crash", False))
                # Redistribute the dead worker's QUEUED requests to peers instead
                # of rejecting them (drain, not cancel). Called outside instances_lock
                # because drain_gate takes it internally. Guarded like the
                # download watch below, so nothing in this block can take the
                # poller thread down (save_state already swallows storage
                # errors). The status change is already in memory, so the next
                # tick's health pass repeats this branch if the drain was lost.
                try:
                    drain_gate(inst_id)
                    save_state()
                except Exception as e:
                    logger.warning("Death handling for %s failed, retrying next tick: %s", inst_id, e)
                # Opt-in crash recovery (loop-guarded, off-thread). Only crashes
                # reach here - user stops and idle-sleep set status before this.
                if auto_restart:
                    _maybe_auto_restart(inst_id)
                continue

            try:
                resp = requests.get(
                    f"http://{server_host}:{port}/health",
                    timeout=rs.health_check_timeout(),
                )
                new_status = "healthy" if resp.json().get("status") == "ok" else "starting"
            except Exception:
                new_status = "starting"

            status_changed = False
            became_ready = None
            with instances_lock:
                if inst_id in instances and instances[inst_id]["status"] not in ("stopped", "sleeping"):
                    old_status = instances[inst_id]["status"]
                    if new_status != old_status:
                        instances[inst_id]["status"] = new_status
                        status_changed = True
                    if new_status == "healthy" and old_status == "starting":
                        started = instances[inst_id].get("started_at", 0)
                        if started:
                            stats = instances[inst_id].setdefault("stats", {})
                            stats["model_load_time_s"] = round(time.time() - started, 1)
                        logger.info("Instance %s is now healthy (was %s)", inst_id, old_status)
                        became_ready = dict(instances[inst_id])

            if status_changed:
                save_state()
            if became_ready is not None:
                try:
                    from core.engines import get_engine
                    get_engine(became_ready.get("config"), became_ready.get("model_path")).on_ready(became_ready)
                except Exception as e:
                    logger.warning("engine on_ready hook failed for %s: %s", inst_id, e)

        # --- Idle timeout reaper ---
        _reap_idle_instances(inst_ids, now)

        # --- Download process monitoring ---
        # (own function so the per-exit guard is testable; see _watch_downloads)
        _watch_downloads()


def _reap_idle_instances(inst_ids: list[str], now: float) -> None:
    """Sleep (or stop) instances idle past their timeout. Idle means no request
    started or finished since the timeout and none still running."""
    for inst_id in inst_ids:
        with instances_lock:
            inst = instances.get(inst_id)
            if inst is None or inst["status"] not in ("healthy",):
                continue

            config = inst.get("config", {})
            timeout_min = config.get("idle_timeout_min", 0)
            if inst.get("_llamaman_managed") and rs.idle_timeout_min() > 0:
                timeout_min = timeout_min or rs.idle_timeout_min()

            if timeout_min <= 0:
                continue

            last_req = inst.get("_last_request_at", inst.get("started_at", now))
            idle_secs = now - last_req

            if idle_secs < timeout_min * 60:
                continue
            # A request still generating isn't idle, however long ago it began.
            if inflight_count(inst_id) > 0:
                continue

            with idle_proxies_lock:
                has_proxy = inst_id in idle_proxies
            is_llamaman = inst.get("_llamaman_managed", False)

        from api.instances import stop_instance_async, sleep_instance_by_id

        if has_proxy or is_llamaman:
            if sleep_instance_by_id(inst_id, idle_since=last_req):
                logger.info("Idle reaper: %s slept after %d min idle",
                            inst_id, int(idle_secs / 60))
        else:
            # Async: don't hold the 5s poller tick through docker's SIGTERM
            # grace. The transition to "stopped" will be picked up on a
            # subsequent tick (or via the piggyback heartbeat this triggers).
            stop_instance_async(inst_id)
            logger.info("Idle reaper: %s scheduled stop after %d min idle",
                        inst_id, int(idle_secs / 60))


def _watch_downloads() -> None:
    """Poll every active download's subprocess; handle a finished one.

    A download that has exited is handled in _handle_download_exit, which
    auto-retries it or marks it failed.
    """
    with downloads_lock:
        dl_ids = list(downloads.keys())

    for dl_id in dl_ids:
        with downloads_lock:
            dl = downloads.get(dl_id)
            if dl is None or dl["status"] in ("completed", "failed", "cancelled", "paused"):
                continue
            proc = dl.get("_process")

        if proc is None:
            continue

        exit_code = proc.poll()
        if exit_code is None:
            continue

        # Guarded, and deliberately so (issue #122): _handle_download_exit
        # reads settings from storage before anything else, and the resilient
        # backend lets a connection error propagate below its breaker
        # threshold. The same network blip that killed a Hugging Face
        # download can briefly make the shared DB unreachable exactly as the
        # downloader exits; unguarded, that exception escapes the poller's
        # while-True and the thread dies, leaving downloads stuck
        # "downloading" forever on an otherwise-online node. The download
        # stays "downloading" here, so the next tick re-detects the exited
        # process and retries this handler until storage recovers.
        try:
            _handle_download_exit(dl_id, exit_code)
        except Exception as e:
            logger.warning("Download exit handling failed for %s, retrying next tick: %s",
                           dl_id, e)


# The cluster heartbeat runs on its OWN thread, NOT inside the main poller tick.
# The poller does Docker-heavy work (orphan scans, health checks, container
# stops) that can stretch a tick well past the online window when a peer drives
# Docker on this node from its UI. If the heartbeat shared that tick, this node
# would flap "offline" to its peers mid-interaction, and their dispatchers would
# skip it (breaking cross-node routing and surfacing 500s). A dedicated thread
# keeps the heartbeat on a strict cadence regardless of how busy the poller is.
CLUSTER_HEARTBEAT_INTERVAL_S = 5


def _cluster_heartbeat_loop():
    from api.cluster import publish_cluster_heartbeat
    while True:
        try:
            publish_cluster_heartbeat()
        except Exception as e:
            logger.warning("cluster heartbeat error: %s", e)
        time.sleep(CLUSTER_HEARTBEAT_INTERVAL_S)


# --- Eager wake of sleeping queue group members --------------------------------
# Dispatch ranks sleepers last, and awake gates queue rather than 429, so without
# this a sleeper would only see traffic after a whole queue overflowed. This wakes
# one as soon as a group stays saturated, so the capacity is warm when it's needed.
# On its own thread: it may ask peers (2s timeouts), which doesn't belong in the
# health tick, and the wake itself blocks until healthy so it gets a thread too.
EAGER_WAKE_INTERVAL_S = 5
_EAGER_WAKE_DEFAULT_POLLS = 3

_eager_wake_streaks: dict[str, int] = {}   # group key -> consecutive pressured polls
_eager_wake_refused: set[str] = set()      # groups whose VRAM refusal is already logged
_eager_wakes_in_flight: set[str] = set()
_eager_wake_lock = threading.Lock()


def _eager_wake_sleepers() -> dict[str, list[dict]]:
    """Sleeping members that would add capacity if woken, by group key. A member
    with no gate is unlimited, and its group can never saturate. One sharing a gate
    with an awake sibling adds none: the gate is what's full, not the instance."""
    from api.cluster import effective_group_key
    from proxy import get_gate

    with instances_lock:
        snap = [dict(i) for i in instances.values()]
    with _eager_wake_lock:
        waking = set(_eager_wakes_in_flight)
    awake_gates = {id(get_gate(i["id"])) for i in snap
                   if i.get("status") in ("healthy", "starting") and get_gate(i["id"])}
    out: dict[str, list[dict]] = {}
    for inst in snap:
        cfg = inst.get("config") or {}
        if inst.get("status") != "sleeping" or not cfg.get("share_queue") or inst["id"] in waking:
            continue
        gate = get_gate(inst["id"])
        if gate is None or id(gate) in awake_gates:
            continue
        out.setdefault(effective_group_key(inst.get("model_path", ""), cfg), []).append(inst)
    return out


def _gpus_for_instance(gpus: list[dict] | None, cfg: dict) -> list[dict] | None:
    """The GPUs an instance's container gets: its own GPU Devices, else the
    node's "GPUs instances may use", else all. A GPU it doesn't get has no
    VRAM for it (#196). Choices that aren't GPU numbers leave the list as is."""
    if not gpus:
        return gpus
    from api.instances import _resolve_gpu_devices
    parts = [p.strip() for p in _resolve_gpu_devices(cfg.get("gpu_devices")).split(",") if p.strip()]
    if not parts or not all(p.isdigit() for p in parts):
        return gpus
    chosen = {int(p) for p in parts}
    return [g for g in gpus if g.get("index") in chosen]


def _eager_wake_fits_vram(inst: dict) -> bool:
    """Whether the member's weights fit this host's free VRAM. Waking oversubscribed
    would crash-loop the container. Unknown (no GPU stats, a model its engine can't
    size, such as a virtual model with no file) counts as fitting: refusing would
    leave a saturated group with no way up. The engine says what the model needs
    (#206), so a model folder counts its weights, not its directory entry."""
    from core.engines import get_engine
    from core.gpu import query_gpus

    try:
        cfg = inst.get("config") or {}
        gpus = _gpus_for_instance(query_gpus(), cfg)
        # VRAM we can't read (an Intel card without /dev/dri in this container)
        # is as unknown as no stats. If one card is unreadable, the free VRAM
        # summed over the others would undercount, so that's unknown too.
        if (not gpus or all(g.get("memory_total_mb") == 0 for g in gpus)
                or any(g.get("memory_unknown") for g in gpus)):
            logger.debug("Eager wake: no GPU stats, not checking VRAM for %s", inst["id"])
            return True
        path = inst.get("model_path", "")
        needed = get_engine(cfg, path).model_memory(path, cfg)
        if needed is None:
            logger.debug("Eager wake: no size for %s's model, not checking VRAM", inst["id"])
            return True
        return needed <= sum(g.get("memory_free_mb") or 0 for g in gpus) * 1024 * 1024
    except Exception as e:
        logger.info("Eager wake: could not check VRAM for %s, waking anyway: %s", inst["id"], e)
        return True


def _start_eager_wake(inst_id: str, group_key: str) -> None:
    with _eager_wake_lock:
        _eager_wakes_in_flight.add(inst_id)

    def _run():
        from api.instances import relaunch_inactive_instance
        try:
            if relaunch_inactive_instance(inst_id):
                logger.info("Eager wake: %s is up for saturated group %s", inst_id, group_key)
            else:
                logger.warning("Eager wake: %s failed for group %s", inst_id, group_key)
        except Exception as e:
            logger.warning("Eager wake: %s error: %s", inst_id, e)
        finally:
            with _eager_wake_lock:
                _eager_wakes_in_flight.discard(inst_id)

    threading.Thread(target=_run, daemon=True, name=f"eager-wake-{inst_id[:8]}").start()


def _eager_wake_tick() -> None:
    """One pass: at most one wake per group. A group must stay saturated for
    `eager_wake_polls` polls in a row, so a blip doesn't pay a cold load. Re-reads
    settings each pass. The cheap check runs first: most nodes have no sleepers, and
    those never touch storage or peers."""
    global _eager_wake_streaks
    sleepers = _eager_wake_sleepers()
    if not sleepers:
        _eager_wake_streaks = {}
        return

    from api.cluster import group_wants_wake, local_load_by_model
    from core.node_settings import effective_from_settings
    from storage import get_storage

    settings = get_storage().get_settings()
    if not effective_from_settings(settings, "eager_wake_enabled", True):
        _eager_wake_streaks = {}
        return
    try:
        polls = max(1, int(effective_from_settings(settings, "eager_wake_polls", _EAGER_WAKE_DEFAULT_POLLS)))
    except (TypeError, ValueError):
        polls = _EAGER_WAKE_DEFAULT_POLLS

    load = local_load_by_model()
    streaks: dict[str, int] = {}
    for key, members in sleepers.items():
        if not group_wants_wake(key, load.get(key) or {}):
            _eager_wake_refused.discard(key)
            continue
        streak = _eager_wake_streaks.get(key, 0) + 1
        if streak < polls:
            streaks[key] = streak
            continue
        # A primary before a fallback, as dispatch would rank them once awake.
        member = min(members, key=lambda i: bool((i.get("config") or {}).get("share_queue_fallback")))
        if not _eager_wake_fits_vram(member):
            if key not in _eager_wake_refused:
                _eager_wake_refused.add(key)
                logger.warning("Eager wake: group %s is saturated but %s does not fit free VRAM",
                               key, member["id"])
            streaks[key] = streak
            continue
        _eager_wake_refused.discard(key)
        _start_eager_wake(member["id"], key)
    _eager_wake_streaks = streaks


def _eager_wake_loop():
    while True:
        time.sleep(EAGER_WAKE_INTERVAL_S)
        try:
            _eager_wake_tick()
        except Exception as e:
            # A degraded backend or a peer read failing skips this pass, nothing more.
            logger.warning("eager wake error: %s", e)


def start_background_poller():
    logger.info(
        "Background poller started (cleanup=%ds, orphan-scan=%ds, poll=5s, heartbeat=%ds)",
        _CLEANUP_INTERVAL, _ORPHAN_SCAN_INTERVAL, CLUSTER_HEARTBEAT_INTERVAL_S,
    )
    threading.Thread(target=_cluster_heartbeat_loop, daemon=True).start()
    threading.Thread(target=_eager_wake_loop, daemon=True, name="eager-wake").start()
    thread = threading.Thread(target=_background_poller, daemon=True)
    thread.start()
    return thread
