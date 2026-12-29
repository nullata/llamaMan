# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import threading
import time

from flask import Blueprint, jsonify, request

from config import logger
from core.engines import DEFAULT_ENGINE, ENGINES, get_engine
from core.node_settings import get_effective_setting, merge_node_settings
from core import runtime_settings as rs

bp = Blueprint("images", __name__)


def _read_docker_images() -> dict:
    """This node's docker_images settings (node-scoped, legacy-fallback)."""
    return dict(get_effective_setting("docker_images", {}) or {})


def _write_docker_images(docker_images: dict) -> None:
    merge_node_settings({"docker_images": docker_images})

# ---------------------------------------------------------------------------
# In-memory pull operation state
# ---------------------------------------------------------------------------

_pull_lock = threading.Lock()
_pull_state: dict = {
    "image": None,
    "status": "idle",   # idle | pulling | done | error
    "message": "",
    "started_at": None,
    "finished_at": None,
}


def _record_engine(record: dict) -> str:
    """Which engine a tracked image is for (records from before other
    engines' images could be pulled are the default engine's)."""
    return record.get("engine") or DEFAULT_ENGINE


def tracked_images(engine: str) -> list[str]:
    """Names of the images pulled for `engine` on this node."""
    return [r["name"] for r in _read_docker_images().get("images", [])
            if r.get("name") and _record_engine(r) == engine]


def _do_pull(image_name: str, engine: str = DEFAULT_ENGINE) -> None:
    """Background thread: pull image via Docker SDK and update stored metadata."""
    from core.helpers import get_docker_client

    logger.info("Image pull started: %s", image_name)
    try:
        client = get_docker_client()
        last_status = "Pulling..."

        for line in client.api.pull(image_name, stream=True, decode=True):
            status = line.get("status", "")
            if not status:
                continue

            error = line.get("error")
            if error:
                raise RuntimeError(error)

            # Build a human-readable progress string
            detail = line.get("progressDetail") or {}
            current = detail.get("current")
            total = detail.get("total")
            if current and total and total > 0:
                pct = round(current / total * 100)
                layer_id = line.get("id", "")
                last_status = f"{status} {layer_id} {pct}%"
            else:
                last_status = status

            with _pull_lock:
                _pull_state["message"] = last_status

        # Pull succeeded - refresh local image metadata
        now = time.time()
        digest = None
        size_bytes = None
        try:
            image = client.images.get(image_name)
            digests = image.attrs.get("RepoDigests", [])
            if digests:
                digest = digests[0].split("@")[-1]
            size_bytes = image.attrs.get("Size")
        except Exception:
            pass

        _update_image_record(image_name, pulled_at=now, checked_at=now,
                              digest=digest, size_bytes=size_bytes, engine=engine)
        # The engine may now have an image to launch (or a newer one).
        get_engine(engine).on_image_changed()

        with _pull_lock:
            _pull_state["status"] = "done"
            _pull_state["message"] = last_status
            _pull_state["finished_at"] = now
        logger.info("Image pull complete: %s (digest=%s)", image_name, digest)

    except Exception as e:
        with _pull_lock:
            _pull_state["status"] = "error"
            _pull_state["message"] = str(e)
            _pull_state["finished_at"] = time.time()
        logger.warning("Image pull failed: %s: %s", image_name, e)


def _update_image_record(image_name: str, pulled_at: float | None = None,
                          checked_at: float | None = None,
                          digest: str | None = None,
                          size_bytes: int | None = None,
                          engine: str | None = None) -> None:
    docker_images = _read_docker_images()
    images_list = docker_images.setdefault("images", [])

    record = next((r for r in images_list if r.get("name") == image_name), None)
    if record is None:
        record = {"name": image_name}
        images_list.append(record)

    if pulled_at is not None:
        record["last_pulled_at"] = pulled_at
    if checked_at is not None:
        record["last_checked_at"] = checked_at
    if digest is not None:
        record["digest"] = digest
    if size_bytes is not None:
        record["size_mb"] = round(size_bytes / (1024 * 1024))
    if engine and engine != DEFAULT_ENGINE:
        record["engine"] = engine
    elif engine:
        record.pop("engine", None)

    _write_docker_images(docker_images)


def _get_image_local_info(image_name: str) -> dict:
    """Return local Docker image metadata. Returns {present: False} on miss."""
    from core.helpers import get_docker_client
    try:
        client = get_docker_client()
        image = client.images.get(image_name)
        digests = image.attrs.get("RepoDigests", [])
        digest = digests[0].split("@")[-1] if digests else None
        size_bytes = image.attrs.get("Size")
        created = image.attrs.get("Created", "")
        return {
            "present": True,
            "digest": digest,
            "size_mb": round(size_bytes / (1024 * 1024)) if size_bytes else None,
            "created": created,
        }
    except Exception:
        return {"present": False}


def _trigger_pull(image_name: str, engine: str = DEFAULT_ENGINE) -> bool:
    """Start an image pull in a background thread. Returns False if already pulling."""
    return _trigger_pulls([image_name], engine)


def _trigger_pulls(image_names: list[str], engine: str = DEFAULT_ENGINE) -> bool:
    """Pull several images one after another in a background thread."""
    with _pull_lock:
        if _pull_state["status"] == "pulling":
            return False
        _mark_pulling(image_names[0])

    def run():
        for i, name in enumerate(image_names):
            if i:
                with _pull_lock:
                    _mark_pulling(name)
            _do_pull(name, engine)

    threading.Thread(target=run, daemon=True).start()
    return True


def _mark_pulling(image_name: str) -> None:
    _pull_state["image"] = image_name
    _pull_state["status"] = "pulling"
    _pull_state["message"] = "Starting..."
    _pull_state["started_at"] = time.time()
    _pull_state["finished_at"] = None


def check_and_pull_all_if_needed() -> list[str]:
    """Auto-update: pull LLAMA_IMAGE and every llama.cpp image tracked on
    this node whose last pull is older than the interval (Strata's are
    core/strata_build.check_and_update_if_needed's). Called by the background
    monitoring poller. Returns the images whose pull was started."""
    with _pull_lock:
        if _pull_state["status"] == "pulling":
            return []

    docker_images = _read_docker_images()
    if not docker_images.get("auto_update_enabled"):
        return []

    interval_hours = docker_images.get("auto_update_interval_hours", 24)
    records = {r.get("name"): r for r in docker_images.get("images", [])
               if r.get("name") and _record_engine(r) == DEFAULT_ENGINE}
    names = list(dict.fromkeys([n for n in (ENGINES[DEFAULT_ENGINE].default_image(), *records) if n]))
    now = time.time()
    due = [n for n in names
           if now - (records.get(n) or {}).get("last_pulled_at", 0) >= interval_hours * 3600]
    if not due or not _trigger_pulls(due):
        return []
    return due


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@bp.route("/api/images", methods=["GET"])
def list_images():
    docker_images = _read_docker_images()
    images_list = [r for r in docker_images.get("images", []) if _record_engine(r) == DEFAULT_ENGINE]

    # Always show the default engine's configured image first
    current = ENGINES[DEFAULT_ENGINE].default_image()
    known_names = {r["name"] for r in images_list}
    if current and current not in known_names:
        images_list.insert(0, {"name": current})

    result = [_image_row(record) for record in images_list]

    return jsonify({
        "images": result,
        "auto_update_enabled": docker_images.get("auto_update_enabled", False),
        "auto_update_interval_hours": docker_images.get("auto_update_interval_hours", 24),
        "current_image": current,
        "engine_images": _engine_images(docker_images),
    })


def _image_row(record: dict) -> dict:
    name = record.get("name", "")
    local = _get_image_local_info(name)
    return {
        "name": name,
        "present": local.get("present", False),
        "digest": record.get("digest") or local.get("digest"),
        "size_mb": record.get("size_mb") or local.get("size_mb"),
        "created": local.get("created"),
        "last_pulled_at": record.get("last_pulled_at"),
    }


def _engine_images(di: dict) -> list[dict]:
    """The images of every engine besides the default one that offers them on
    this node (Engine.image_support): the ones pulled for it (`pulled`, never
    touched by the default engine's auto-update), the one its launches use by
    default, the ones this node can use (`images`), and whatever the engine
    adds of its own (_ENGINE_IMAGE_EXTRAS)."""
    out = []
    for name, eng in ENGINES.items():
        if name == DEFAULT_ENGINE or not eng.image_support()[0]:
            continue
        records = {r.get("name"): r for r in di.get("images", []) if _record_engine(r) == name}
        entry = {
            "engine": name,
            "label": eng.label,
            "default_image": eng.default_image(),
            # Listed whether or not they were pulled through llamaMan.
            "images": [_image_row(records.get(n) or {"name": n}) for n in eng.node_images()],
            "pulled": [_image_row(r) for r in records.values()],
        }
        extra = _ENGINE_IMAGE_EXTRAS.get(name)
        if extra:
            entry.update(extra(di))
        out.append(entry)
    return out


def _strata_image_extras(di: dict) -> dict:
    """Strata's own: the image built from its repository (`name`, with the
    source download and the build state); its pulled images are auto-updated
    by core/strata_build.check_and_update_if_needed."""
    from core import strata_build
    local = _get_image_local_info(rs.strata_build_image())
    rec = di.get("strata") or {}
    return {
        "name": rs.strata_build_image(),
        "present": local.get("present", False),
        "size_mb": local.get("size_mb"),
        "created": local.get("created"),
        "source": f"https://github.com/{strata_build.source_info()['repo']}",
        "build_command": f"docker build -t {rs.strata_build_image()} .",
        "repo": strata_build.source_info(),
        "build": strata_build.get_state(),
        "build_supported": strata_build.build_supported(),
        "built_sha": rec.get("built_sha"),
        "built_at": rec.get("built_at"),
        "built_archs": rec.get("built_archs"),
        "auto_update_enabled": bool(rec.get("auto_update_enabled")),
        "auto_update_interval_hours": rec.get("auto_update_interval_hours", 24),
    }


# Fields an engine adds to its Docker Images entry, drawn by its own card.
_ENGINE_IMAGE_EXTRAS = {"strata": _strata_image_extras}


@bp.route("/api/images/strata/build", methods=["POST"])
def strata_build_start():
    """Download the Strata repository (or its newer commit) and build the image."""
    if not rs.strata_enabled():
        return jsonify({"error": "Strata is not enabled on this node (Settings -> Node & limits)"}), 400
    from core import strata_build
    if not strata_build.build_supported():
        return jsonify({"error": "the Strata repository builds a CUDA image only: "
                                 "pull a Strata image for this node's GPU instead"}), 400
    if not strata_build.start("manual"):
        return jsonify({"error": "a Strata update is already running"}), 409
    return jsonify({"ok": True})


@bp.route("/api/images/strata/build", methods=["DELETE"])
def strata_build_delete():
    """Delete the image built from the repository, the downloaded repository
    and the build record (for a node that runs a pulled Strata image)."""
    from core import strata_build
    if strata_build.get_state()["status"] in ("fetching", "building"):
        return jsonify({"error": "a Strata update is running"}), 409
    if rs.strata_build_image() in tracked_images("strata"):
        return jsonify({"error": f"{rs.strata_build_image()} is also a pulled image: delete it from the list"}), 409
    in_use = _image_in_use(rs.strata_build_image())
    if in_use:
        return jsonify({"error": in_use}), 409
    removed, err = _remove_docker_image(rs.strata_build_image())
    if err:
        return jsonify({"error": err}), 409
    strata_build.remove_source()
    di = _read_docker_images()
    rec = dict(di.get("strata") or {})
    for k in ("built_sha", "built_at", "built_archs", "image_id"):
        rec.pop(k, None)
    di["strata"] = rec
    _write_docker_images(di)
    try:
        from core.engines.strata import refresh_catalogue_from_image
        refresh_catalogue_from_image()
    except Exception:
        pass
    logger.info("Strata: removed the built image %s (docker=%s) and its repository", rs.strata_build_image(), removed)
    return jsonify({"ok": True, "removed_from_docker": removed})


@bp.route("/api/images/strata/status", methods=["GET"])
def strata_build_status():
    from core import strata_build
    return jsonify(strata_build.get_state())


@bp.route("/api/images/pull-status", methods=["GET"])
def get_pull_status():
    with _pull_lock:
        state = dict(_pull_state)
    return jsonify(state)


@bp.route("/api/images/pull", methods=["POST"])
def pull_image():
    data = request.get_json(silent=True) or {}
    engine = str(data.get("engine") or DEFAULT_ENGINE).strip().lower()
    eng = ENGINES.get(engine)
    if eng is None:
        return jsonify({"error": f"unknown engine {engine!r}"}), 400
    ok, reason = eng.image_support()
    if not ok:
        return jsonify({"error": reason}), 400
    image_name = (data.get("image") or "").strip()
    # Only the default engine has a configured image to fall back on; the
    # others' images come from wherever they are published.
    if not image_name and engine == DEFAULT_ENGINE:
        image_name = eng.default_image()
    if not image_name:
        return jsonify({"error": "no image specified"}), 400

    if not _trigger_pull(image_name, engine):
        return jsonify({"error": "a pull is already in progress"}), 409

    return jsonify({"ok": True, "image": image_name})


def _engine_default_image(engine: str | None) -> str:
    return get_engine(engine).default_image()


def _image_in_use(image_name: str) -> str | None:
    """Why `image_name` can't be deleted: a running instance on this node uses it."""
    from core.state import instances, instances_lock
    with instances_lock:
        for inst in instances.values():
            if inst.get("status") in ("stopped",):
                continue
            cfg = inst.get("config", {}) or {}
            inst_image = cfg.get("image") or _engine_default_image(cfg.get("engine"))
            if inst_image == image_name:
                return f"image is in use by an instance on port {inst['port']}  stop it first"
    return None


def _remove_docker_image(image_name: str) -> tuple[bool, str | None]:
    """(removed from Docker, error). A missing image is not an error."""
    from core.helpers import get_docker_client
    import docker
    try:
        get_docker_client().images.remove(image_name, force=False)
        return True, None
    except docker.errors.ImageNotFound:
        return False, None
    except docker.errors.APIError as e:
        return False, str(e)


@bp.route("/api/images", methods=["DELETE"])
def delete_image():
    data = request.get_json(silent=True) or {}
    image_name = (data.get("image") or "").strip()
    if not image_name:
        return jsonify({"error": "no image specified"}), 400

    in_use = _image_in_use(image_name)
    if in_use:
        return jsonify({"error": in_use}), 409
    removed_from_docker, err = _remove_docker_image(image_name)
    if err:
        return jsonify({"error": err}), 409

    # Remove from tracked list (node-scoped)
    docker_images = _read_docker_images()
    images_list = docker_images.get("images", [])
    docker_images["images"] = [r for r in images_list if r.get("name") != image_name]
    _write_docker_images(docker_images)
    for eng in ENGINES.values():           # an engine's default image may have changed
        try:
            eng.on_image_changed()
        except Exception:
            pass

    logger.info("Image removed: %s (docker=%s)", image_name, removed_from_docker)
    return jsonify({"ok": True, "removed_from_docker": removed_from_docker})


@bp.route("/api/images/settings", methods=["POST"])
def save_image_settings():
    """Auto-update settings. Only the keys sent change: llama.cpp images
    (auto_update_*) and Strata (strata_auto_update_*) are saved separately."""
    data = request.get_json(silent=True) or {}

    def hours(key):
        try:
            return max(1, int(data.get(key, 24)))
        except (TypeError, ValueError):
            return 24

    docker_images = _read_docker_images()
    if "auto_update_enabled" in data:
        docker_images["auto_update_enabled"] = bool(data["auto_update_enabled"])
    if "auto_update_interval_hours" in data:
        docker_images["auto_update_interval_hours"] = hours("auto_update_interval_hours")
    if "strata_auto_update_enabled" in data or "strata_auto_update_interval_hours" in data:
        strata = dict(docker_images.get("strata") or {})
        if "strata_auto_update_enabled" in data:
            strata["auto_update_enabled"] = bool(data["strata_auto_update_enabled"])
        if "strata_auto_update_interval_hours" in data:
            strata["auto_update_interval_hours"] = hours("strata_auto_update_interval_hours")
        docker_images["strata"] = strata
    _write_docker_images(docker_images)

    return jsonify({"ok": True})
