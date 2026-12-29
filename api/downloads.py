# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import json
import os
import shutil
import sys
import subprocess
import time
import uuid
from pathlib import Path

from flask import Blueprint, Response, jsonify, request

from api.settings import get_hf_token_secret
from config import DATA_DIR, LOGS_DIR, MODELS_DIR, logger
from core.downloader import MULTIPART_RE, list_repo_files, missing_shards, repo_snapshot, resolve_filename
from core.helpers import cleanup_download_files, kill_instance_process, public_dict, read_log_file, stream_log_file
from core.model_sources import record_model_sha, record_model_source
from core.state import downloads, downloads_lock, save_state
from storage import get_storage

bp = Blueprint("downloads", __name__)


def _download_progress_path(dl_id: str) -> str:
    return os.path.join(LOGS_DIR, f"dl-{dl_id}.progress.json")


def _build_download_env(repo_id: str, dest_path: str, filename: str, token: str,
                        per_model_mbps: float, progress_file: str = "",
                        revision: str = "", extra_files=(), joins=None, only_files=(),
                        extra_sources=(), filename_path: str = "") -> dict:
    from core.node_settings import effective_from_settings
    global_mbps = float(effective_from_settings(
        get_storage().get_settings(), "global_speed_limit_mbps", 0) or 0)
    effective_mbps = global_mbps if global_mbps > 0 else per_model_mbps
    return {
        # Empty = main (core.downloader's default).
        "HF_REVISION": revision,
        **os.environ,
        "HF_REPO_ID": repo_id,
        "HF_LOCAL_DIR": dest_path,
        "HF_FILENAME": filename,
        # The model file's path in the repo when the repo holds it under
        # another name (#229: NemoChonk's CHiPS packs); empty = HF_FILENAME.
        "HF_FILENAME_PATH": filename_path or "",
        "HF_EXTRA_FILES": "\n".join(extra_files or ()),
        "HF_JOINS": json.dumps(joins or {}),
        # Files from other repos: [{name, repo, revision, path}] (#229).
        "HF_EXTRA_SOURCES": json.dumps(list(extra_sources or ())),
        # The repo files a whole-repo download fetches, when its engine picks
        # them (#206); empty fetches every file.
        "HF_ONLY_FILES": "\n".join(only_files or ()),
        "HF_TOKEN": token,
        "HF_PROGRESS_FILE": progress_file,
        "HF_SPEED_LIMIT": str(int(effective_mbps * 1_000_000 / 8)) if effective_mbps else "0",
        "HF_PER_MODEL_SPEED_LIMIT": str(int(per_model_mbps * 1_000_000 / 8)) if per_model_mbps else "0",
        "DATA_DIR": DATA_DIR,
        "PYTHONUNBUFFERED": "1",
    }


def default_dest_path(repo_id: str, filename: str) -> str:
    """Where a download lands under MODELS_DIR. The folder name carries the
    source repository, so same-named files from different repos never share a
    path (the downloader resumes whatever file it finds there). It stays one
    top-level folder per model, which is what archive moves as a unit."""
    parts = repo_id.split("/")
    if not filename:
        return os.path.join(MODELS_DIR, "--".join(parts))
    return os.path.join(MODELS_DIR, "--".join([Path(filename).stem, *parts]))


def _download_target_files(dl: dict) -> set[str]:
    """Paths, relative to dest_path, of the files this download writes: what
    the downloader listed in its progress file, plus the requested file (and
    its shards) for a download that never got that far."""
    names: set[str] = set()
    try:
        with open(_download_progress_path(dl["id"])) as f:
            names.update(p["name"] for p in json.load(f).get("parts", []))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    filename = dl.get("filename", "")
    if filename:
        m = MULTIPART_RE.match(filename)
        if m:
            names.update(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf"
                         for i in range(1, int(m.group(3)) + 1))
        else:
            names.add(filename)
    names.update(dl.get("extra_files") or ())
    names.update(s["name"] for s in dl.get("extra_sources") or ())
    for target, parts in (dl.get("joins") or {}).items():
        names.update((target, target + ".joining", *parts))
    return names


def _cleanup_download(dl: dict) -> None:
    """Delete a cancelled or failed download's files, keeping any that another
    download owns. Call without downloads_lock held."""
    dest_path = dl.get("dest_path", "")
    if not dest_path:
        return
    with downloads_lock:
        others = [dict(o) for o in downloads.values()
                  if o["id"] != dl["id"] and o.get("dest_path") == dest_path
                  and o.get("status") in ("downloading", "paused", "completed")]
    keep: set[str] = set()
    for other in others:
        keep |= _download_target_files(other)
    # Files that were whole before this download started (another build's
    # shared companion) are never this download's to delete.
    keep |= set(dl.get("kept_files") or ())
    cleanup_download_files(dest_path, _download_target_files(dl) - keep)


def _spawn_download_process(dl_id: str, repo_id: str, dest_path: str, filename: str,
                            token: str, per_model_mbps: float, log_mode: str = "w",
                            revision: str = "", extra_files=(), joins=None, only_files=(),
                            extra_sources=(), filename_path: str = ""):
    log_file = os.path.join(LOGS_DIR, f"dl-{dl_id}.log")
    progress_file = _download_progress_path(dl_id)
    log_fh = open(log_file, log_mode, buffering=1)
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "core.downloader"],
        env=_build_download_env(repo_id, dest_path, filename, token, per_model_mbps,
                                progress_file, revision, extra_files, joins, only_files,
                                extra_sources, filename_path),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )
    return proc, log_fh, log_file


def _resolve_download_token(dl: dict) -> tuple[str | None, str | None]:
    token = dl.get("_hf_token", "")
    token_id = dl.get("_hf_token_id", "")
    if not token and token_id:
        token = get_hf_token_secret(token_id)
        if not token:
            return None, "Saved Hugging Face token is no longer available"
    return token, None


def _restart_existing_download(dl: dict):
    token, err = _resolve_download_token(dl)
    if err:
        return None, None, None, err
    try:
        return (*_spawn_download_process(
            dl["id"],
            dl["repo_id"],
            dl["dest_path"],
            dl.get("filename", ""),
            token or "",
            float(dl.get("per_model_speed_limit_mbps", 0) or 0),
            log_mode="a",
            revision=dl.get("revision", ""),
            extra_files=dl.get("extra_files") or (),
            joins=dl.get("joins") or None,
            only_files=dl.get("_only_files") or (),
            extra_sources=dl.get("extra_sources") or (),
            filename_path=dl.get("filename_path") or "",
        ), None)
    except Exception as e:
        return None, None, None, str(e)


def _activate_download_process(dl: dict, proc, log_fh, log_file: str, *, reset_started_at: bool) -> None:
    dl["status"] = "downloading"
    dl["pid"] = proc.pid
    dl["log_file"] = log_file
    dl["_process"] = proc
    dl["_log_fh"] = log_fh
    if reset_started_at:
        dl["started_at"] = time.time()


def restart_download_in_place(
    dl: dict,
    *,
    reset_started_at: bool,
    reset_retry_attempts: bool = False,
    increment_retry_attempts: bool = False,
) -> str | None:
    proc, log_fh, log_file, err = _restart_existing_download(dl)
    if err:
        return err

    _activate_download_process(dl, proc, log_fh, log_file, reset_started_at=reset_started_at)

    if reset_retry_attempts:
        dl["retry_attempts"] = 0
    elif increment_retry_attempts:
        dl["retry_attempts"] = int(dl.get("retry_attempts", 0) or 0) + 1

    return None


def start_update_download(repo_id: str, filename: str, temp_dir: str, model_path: str,
                          expected_sha: str, token: str, token_id: str,
                          per_model_mbps: float) -> tuple[dict | None, str | None]:
    """Start a re-pull of `model_path` into `temp_dir` as a normal download.

    Deliberately produces an ordinary download record, so every existing policy
    applies unchanged: global/per-model speed limits, saved HF tokens, the
    progress feed, pause/resume/cancel, and failed-download auto-retry. The only
    difference is the destination (a staging dir) and the `update_*` fields the
    poller reads to swap the result into place on success.
    """
    os.makedirs(temp_dir, exist_ok=True)
    dl_id = str(uuid.uuid4())

    try:
        proc, log_fh, log_file = _spawn_download_process(
            dl_id, repo_id, temp_dir, filename, token, per_model_mbps, log_mode="w",
        )
    except Exception as e:
        return None, str(e)

    dl = {
        "id": dl_id,
        "repo_id": repo_id,
        "filename": filename,
        "dest_path": temp_dir,
        "status": "downloading",
        "pid": proc.pid,
        "log_file": log_file,
        "started_at": time.time(),
        "_hf_token": token,
        "_hf_token_id": token_id,
        "per_model_speed_limit_mbps": per_model_mbps,
        "retry_attempts": 0,
        "update_model_path": model_path,
        "update_temp_dir": temp_dir,
        "update_sha256": expected_sha,
        "_process": proc,
        "_log_fh": log_fh,
    }

    with downloads_lock:
        downloads[dl_id] = dl

    logger.info("Model update started: %s -> %s (pid %d)", repo_id, model_path, proc.pid)
    save_state()
    return dl, None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def progress_summary(dl: dict) -> dict | None:
    """Totals from an active download's progress file, for list views that
    draw a progress bar without polling each download: bytes done and total,
    current speed, and file counts - plus [done, size] per file for a
    multipart download, which the row draws as segments of its bar. None
    when there is nothing to report."""
    if dl.get("status") not in ("downloading", "paused"):
        return None
    try:
        with open(_download_progress_path(dl["id"])) as f:
            parts = json.load(f).get("parts") or []
    except (FileNotFoundError, ValueError, OSError, KeyError):
        return None
    if not parts:
        return None
    done = total = speed = files_done = 0
    per_part = []
    for p in parts:
        size = p.get("size") or 0
        finished = p.get("status") == "done"
        part_done = (size or p.get("downloaded") or 0) if finished else (p.get("downloaded") or 0)
        per_part.append([part_done, size])
        done += part_done
        total += size
        if finished:
            files_done += 1
        else:
            speed += p.get("speed") or 0
    summary = {"bytes_done": done, "bytes_total": total,
               "speed": speed if dl.get("status") == "downloading" else 0,
               "files": len(parts), "files_done": files_done}
    if len(parts) > 1:
        summary["parts"] = per_part
    return summary


def public_download(dl: dict) -> dict:
    """A download record as the API and the cluster snapshot publish it."""
    d = public_dict(dl)
    summary = progress_summary(dl)
    if summary:
        d["progress"] = summary
    return d


@bp.route("/api/downloads", methods=["GET"])
def api_downloads_list():
    with downloads_lock:
        safe = [public_download(dl) for dl in downloads.values()]
    return jsonify(safe)


# A download in one of these still owns its destination files.
ACTIVE_DOWNLOAD_STATUSES = ("pending", "downloading", "paused")


def _space_error(repo_id: str, dest_path: str, repo_files: list[dict]) -> str | None:
    """Why a whole-repo download into dest_path won't fit, or None. Counts
    what's still to fetch: a file already whole on disk counts as done, a
    part-fetched one (the downloader resumes it) for what's left, and a file
    of unknown size as nothing. Free space that can't be read doesn't block."""
    need = 0
    for f in repo_files:
        try:
            have = os.path.getsize(os.path.join(dest_path, f["name"]))
        except OSError:
            have = 0
        need += max(0, (f.get("size") or 0) - have)
    where = dest_path
    while not os.path.isdir(where) and os.path.dirname(where) != where:
        where = os.path.dirname(where)
    try:
        free = shutil.disk_usage(where).free
    except OSError:
        return None
    if need <= free:
        return None
    return (f"not enough free space for {repo_id} in {where}: "
            f"need {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free")


def start_download(repo_id: str, filename: str, token: str, token_id: str,
                   per_model_mbps: float, *, dest_path: str | None = None,
                   revision: str = "", record_source: bool = True,
                   extra: dict | None = None,
                   extra_files=(), joins=None, engine: str = "",
                   extra_sources=(), filename_path: str = "") -> tuple[dict | None, str | None, int]:
    """Start a download as an ordinary download record (speed limits, saved
    tokens, progress feed, pause/resume/cancel, auto-retry all apply).
    Returns (download, error, http_status).

    dest_path defaults to default_dest_path(). revision pins a
    commit (persisted, so resume/retry fetch the same bytes). record_source=
    False skips the provenance used by update checks - right for files an
    engine pins, which must not be "updated" to a newer upstream revision.
    `extra` adds persisted fields to the record (e.g. the engine model id).
    `extra_files` are more paths in the same repo fetched by the same download
    (files an engine reads beside the model: Qwen4-35B-A3B's PLE table).
    `joins` names files the repo holds split byte-wise: {file: [its parts]},
    the parts being among the requested files; the downloader joins them.
    `engine` picks the files a whole-repo download fetches (#206).
    `extra_sources` are files from other repos, each {name: its path in
    dest_path, repo, revision, path: its path in that repo} (#229).
    `filename_path` is the model file's path in the repo when the repo holds
    it under another name: it is saved as `filename` (#229)."""
    filename_path = str(filename_path or "").strip().lstrip("/")
    extra_files = [str(f).strip().lstrip("/") for f in (extra_files or ()) if str(f).strip()]
    extra_sources = [{k: str(s[k]) for k in ("name", "repo", "revision", "path")} for s in extra_sources or ()]
    source_sizes: dict[str, int | None] = {}
    absent_shards: list[str] = []
    only_files: list[str] = []
    if filename:
        try:
            if revision:
                repo_files = list_repo_files(repo_id, token or None, revision)
            else:
                repo_files = list_repo_files(repo_id, token or None)
        except Exception as e:
            return None, f"Could not list files in {repo_id}: {e}", 502
        listed = {f["name"]: f.get("size") for f in repo_files}
        if filename_path:
            # Held under another name (NemoChonk's CHiPS packs): fetched from
            # there and saved as `filename`, never under the repo's name.
            if filename_path not in listed:
                return None, f"{repo_id} has no {filename_path}", 400
            targets = [{"name": filename, "sha256": ""}]
        elif filename in (joins or {}):
            # The model is held in parts the downloader joins into `filename`.
            targets = [{"name": filename, "sha256": ""}]
            absent = [p for p in joins[filename] if p not in listed]
            if absent:
                return None, f"{repo_id} has no {', '.join(absent)}", 400
        else:
            try:
                targets = resolve_filename(filename, repo_files, rid=repo_id)
            except RuntimeError as e:
                return None, str(e), 400
            absent_shards = missing_shards(targets, repo_files)
            # Canonical name: shard 1 for multipart, full repo path for nested basenames.
            filename = targets[0]["name"]
        absent = [f for f in extra_files if f not in listed]
        if absent:
            return None, f"{repo_id} has no {', '.join(absent)}", 400
        for rid, rev in dict.fromkeys((s["repo"], s["revision"]) for s in extra_sources):
            try:
                theirs = {f["name"]: f.get("size") for f in list_repo_files(rid, token or None, rev)}
            except Exception as e:
                return None, f"Could not list files in {rid}: {e}", 502
            mine = [s for s in extra_sources if (s["repo"], s["revision"]) == (rid, rev)]
            absent = [s["path"] for s in mine if s["path"] not in theirs]
            if absent:
                return None, f"{rid} has no {', '.join(absent)}", 400
            source_sizes.update((s["name"], theirs[s["path"]]) for s in mine)
    else:
        # A whole repo is fetched from one commit: the one its revision is at
        # now. Resume and retry fetch that commit too, so a repo that changes
        # mid-download can't leave a folder mixing two commits (#206).
        try:
            commit, repo_files = repo_snapshot(repo_id, token or None, revision or None)
        except Exception as e:
            return None, f"Could not list files in {repo_id}: {e}", 502
        revision = commit or revision
        if engine:
            from core.engines import ENGINES
            eng = ENGINES.get(engine)
            if eng is None:
                return None, f"unknown engine '{engine}'", 400
            picked = eng.repo_download_files([f["name"] for f in repo_files])
            if picked is not None:
                keep = set(picked)
                repo_files = [f for f in repo_files if f["name"] in keep]
                if not repo_files:
                    return None, f"{repo_id} has no files {eng.label} runs", 400
                only_files = [f["name"] for f in repo_files]

    if dest_path is None:
        dest_path = default_dest_path(repo_id, filename)

    # The same file into the same folder is already on its way: a second
    # process would write over the first's partial files.
    with downloads_lock:
        running = next((d for d in downloads.values()
                        if d.get("status") in ACTIVE_DOWNLOAD_STATUSES
                        and d.get("dest_path") == dest_path
                        and (d.get("filename") or "") == (filename or "")), None)
    if running:
        what = f"{repo_id}/{filename}" if filename else repo_id
        hint = " - resume it instead" if running.get("status") == "paused" else ""
        return None, f"{what} is already {running['status']} on this node{hint}", 409
    # Builds of one family share a folder and companion files (Hy4-Flash's
    # Engram): two downloads must not write the same file at once.
    mine = _download_target_files({"id": "", "filename": filename, "extra_files": extra_files,
                                   "joins": joins or {}, "extra_sources": extra_sources})
    with downloads_lock:
        busy = next((d for d in downloads.values()
                     if d.get("status") in ACTIVE_DOWNLOAD_STATUSES and d.get("dest_path") == dest_path
                     and mine & _download_target_files(d)), None)
    if busy:
        shared = sorted(mine & _download_target_files(busy))[0]
        return None, (f"{shared} is part of another download that is {busy['status']} "
                      f"({busy.get('filename') or busy.get('repo_id')}); start this one when it finishes"), 409
    kept = []
    if filename and (extra_files or joins or extra_sources):
        sizes = {**{f["name"]: f.get("size") for f in repo_files}, **source_sizes}
        for name in [*extra_files, *(n for n in (joins or {}) if n != filename), *source_sizes]:
            want = sizes.get(name) or sum(sizes.get(p) or 0 for p in (joins or {}).get(name, ()))
            try:
                if want and os.path.getsize(os.path.join(dest_path, name)) == want:
                    kept.append(name)
            except OSError:
                pass

    if not filename:
        # A whole repo can run to hundreds of GB: refuse up front rather
        # than fill the disk partway through (#206).
        err = _space_error(repo_id, dest_path, repo_files)
        if err:
            return None, err, 507

    os.makedirs(dest_path, exist_ok=True)
    model_path = os.path.join(dest_path, filename) if filename else dest_path

    dl_id = str(uuid.uuid4())

    try:
        if revision or extra_files or joins or only_files or extra_sources or filename_path:
            proc, log_fh, log_file = _spawn_download_process(
                dl_id, repo_id, dest_path, filename, token, per_model_mbps, log_mode="w",
                revision=revision, **({"extra_files": extra_files} if extra_files else {}),
                **({"joins": joins} if joins else {}),
                **({"only_files": only_files} if only_files else {}),
                **({"extra_sources": extra_sources} if extra_sources else {}),
                **({"filename_path": filename_path} if filename_path else {}),
            )
        else:
            proc, log_fh, log_file = _spawn_download_process(
                dl_id, repo_id, dest_path, filename, token, per_model_mbps, log_mode="w",
            )
    except Exception as e:
        return None, str(e), 500

    dl = {
        "id": dl_id,
        "repo_id": repo_id,
        "filename": filename,
        "dest_path": dest_path,
        "status": "downloading",
        "pid": proc.pid,
        "log_file": log_file,
        "started_at": time.time(),
        "_hf_token": token,
        "_hf_token_id": token_id,
        "per_model_speed_limit_mbps": per_model_mbps,
        "retry_attempts": 0,
        "_process": proc,
        "_log_fh": log_fh,
    }
    if revision:
        dl["revision"] = revision
    if extra_files:
        dl["extra_files"] = extra_files
    if joins:
        dl["joins"] = joins
    if extra_sources:
        dl["extra_sources"] = extra_sources
    if filename_path:
        dl["filename_path"] = filename_path
    if absent_shards:
        # Shards the repo keeps elsewhere (a PLE table): the UI warns.
        dl["missing_shards"] = absent_shards
    if kept:
        dl["kept_files"] = kept
    if engine and not filename:
        dl["engine"] = engine
    if only_files:
        # Underscored: the page doesn't need the list. Saved as only_files.
        dl["_only_files"] = only_files
    if extra:
        dl.update(extra)

    with downloads_lock:
        downloads[dl_id] = dl

    if record_source:
        record_model_source(dest_path, repo_id, model_path=model_path)
        if filename and targets:
            # Stamp the published hash now, so a later update check is an exact
            # comparison instead of falling back to matching file sizes.
            record_model_sha(model_path, targets[0].get("sha256", ""))

    logger.info("Download started: %s -> %s (pid %d)", repo_id, dest_path, proc.pid)
    save_state()
    return dl, None, 201


def resolve_request_token(body: dict) -> tuple[str, str, str | None]:
    """(token, token_id, error) from a body's hf_token / hf_token_id."""
    token = (body.get("hf_token") or "").strip()
    token_id = (body.get("hf_token_id") or "").strip()
    if token_id:
        token = get_hf_token_secret(token_id)
        if not token:
            return "", token_id, "Saved Hugging Face token not found"
    return token, token_id, None


@bp.route("/api/downloads", methods=["POST"])
def api_downloads_create():
    body = request.get_json(force=True)
    repo_id = body.get("repo_id", "").strip()
    if not repo_id:
        return jsonify({"error": "repo_id is required"}), 400

    filename = body.get("filename", "").strip()
    token, token_id, err = resolve_request_token(body)
    if err:
        return jsonify({"error": err}), 400
    per_model_mbps = float(body.get("speed_limit_mbps", 0) or 0)
    engine = (body.get("engine") or "").strip()

    dl, err, code = start_download(repo_id, filename, token, token_id, per_model_mbps, engine=engine)
    if err:
        return jsonify({"error": err}), code
    return jsonify(public_dict(dl)), 201


@bp.route("/api/downloads/<dl_id>", methods=["GET"])
def api_downloads_get(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None:
            return jsonify({"error": "Not found"}), 404
        return jsonify(public_dict(dl))


@bp.route("/api/downloads/<dl_id>/pause", methods=["POST"])
def api_downloads_pause(dl_id):
    exited_status = ""
    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None:
            return jsonify({"error": "Not found"}), 404
        if dl["status"] != "downloading":
            return jsonify({"error": "Only active downloads can be paused"}), 409
        proc = dl.get("_process")
        if proc is not None:
            exit_code = proc.poll()
            if exit_code is not None:
                kill_instance_process(dl)
                dl["status"] = "completed" if exit_code == 0 else "failed"
                dl["pid"] = 0
                exited_status = dl["status"]
            else:
                kill_instance_process(dl)
                dl["status"] = "paused"
                dl["pid"] = 0
        else:
            dl["status"] = "paused"
            dl["pid"] = 0

    save_state()
    if exited_status:
        return jsonify({"error": f"Download already {exited_status}"}), 409
    logger.info("Download paused: %s", dl_id)
    return jsonify({"status": "paused"})


@bp.route("/api/downloads/<dl_id>/resume", methods=["POST"])
def api_downloads_resume(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None:
            return jsonify({"error": "Not found"}), 404
        if dl["status"] != "paused":
            return jsonify({"error": "Only paused downloads can be resumed"}), 409

        proc, log_fh, log_file, err = _restart_existing_download(dl)
        if err:
            code = 409 if "token" in err.lower() else 500
            return jsonify({"error": err}), code

        _activate_download_process(dl, proc, log_fh, log_file, reset_started_at=False)

    save_state()
    logger.info("Download resumed: %s (pid %d)", dl_id, proc.pid)
    return jsonify(public_dict(dl))


@bp.route("/api/downloads/<dl_id>/retry", methods=["POST"])
def api_downloads_retry(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None:
            return jsonify({"error": "Not found"}), 404
        if dl["status"] != "failed":
            return jsonify({"error": "Only failed downloads can be retried"}), 409

        err = restart_download_in_place(
            dl,
            reset_started_at=True,
            reset_retry_attempts=True,
        )
        if err:
            code = 409 if "token" in err.lower() else 500
            return jsonify({"error": err}), code

    save_state()
    logger.info("Download retried: %s (pid %d)", dl_id, dl["pid"])
    return jsonify(public_dict(dl))


@bp.route("/api/downloads/<dl_id>", methods=["DELETE"])
def api_downloads_cancel(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None:
            return jsonify({"error": "Not found"}), 404
        kill_instance_process(dl)
        dl["status"] = "cancelled"
        dl["pid"] = 0

    _cleanup_download(dl)
    save_state()
    return jsonify({"status": "cancelled"})


@bp.route("/api/downloads/<dl_id>/remove", methods=["DELETE"])
def api_downloads_remove(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None:
            return jsonify({"error": "Not found"}), 404
        if dl["status"] in ("downloading", "paused"):
            return jsonify({"error": "Cannot remove active or paused download, cancel it first"}), 409
        del downloads[dl_id]
    if dl["status"] in ("failed", "cancelled"):
        _cleanup_download(dl)
    save_state()
    return jsonify({"status": "removed"})


@bp.route("/api/downloads/<dl_id>/logs")
def api_download_logs(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
    if dl is None:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"lines": read_log_file(dl["log_file"], tail=200)})


@bp.route("/api/downloads/<dl_id>/progress")
def api_download_progress(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
        if dl is None:
            return jsonify({"error": "Not found"}), 404
        download_status = dl["status"]
    data = {}
    try:
        with open(_download_progress_path(dl_id)) as f:
            data = json.load(f)
    except (FileNotFoundError, ValueError, OSError):
        data = {}
    data["download_status"] = download_status
    return jsonify(data)


@bp.route("/api/downloads/<dl_id>/logs/stream")
def api_download_logs_stream(dl_id):
    with downloads_lock:
        dl = downloads.get(dl_id)
    if dl is None:
        return jsonify({"error": "Not found"}), 404
    return Response(stream_log_file(dl["log_file"]),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
