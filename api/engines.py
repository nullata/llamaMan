# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import os

from flask import Blueprint, jsonify, request

from core.engines import ENGINES, describe_engines
from core.gpu import get_vendor

bp = Blueprint("engines", __name__)


def engines_snapshot() -> dict:
    """This node's inference engines: availability (with the reason when an
    engine can't run here), capabilities, the launch fields each reads, and
    each virtual-model engine's catalogue. Served at /api/engines and
    published in the cluster heartbeat so a peer's UI only offers an engine
    on nodes that can launch it."""
    vendor = get_vendor()
    engines = describe_engines(vendor)
    for d in engines:
        eng = ENGINES[d["name"]]
        if eng.capabilities.get("virtual_models"):
            d["models"] = eng.virtual_models()
    return {"vendor": vendor, "engines": engines}


@bp.route("/api/engines", methods=["GET"])
def api_engines():
    return jsonify(engines_snapshot())


@bp.route("/api/engines/strata/cleanup", methods=["POST"])
def api_strata_cleanup():
    """Strata data on this node whose model is gone (core/strata_cleanup.py):
    the packs and run configs of setups whose model files are no longer in
    the library, and the shared files only they used.

    body: {"apply": false} lists it (with sizes); {"apply": true} removes it.
    """
    from core import strata_cleanup
    body = request.get_json(silent=True) or {}
    try:
        result = strata_cleanup.run(orphans=True, apply=bool(body.get("apply")))
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(result)


@bp.route("/api/engines/<engine>/download", methods=["POST"])
def api_engine_model_download(engine):
    """Pre-download a virtual model's files with llamaman's downloader; for an
    engine without virtual models, one of its recommended model files
    (_download_recommended: whisper.cpp's, body {"model": "ggml-base.bin"}).

    For Strata: the GGUF shards, from the Hugging Face revision Strata pins,
    into MODELS_DIR/strata/<tag>/ - from where they are bind-mounted into the
    container so its setup skips its own download. It is an ordinary download
    (Downloads tab: progress, pause/resume, retry, HF tokens, speed limits)
    that skips update-check provenance: a pinned file must not be "updated".

    body: {"model": "strata/qwen-IQ2_XS", "hf_token_id"?, "hf_token"?,
           "speed_limit_mbps"?, "engram"? (a model's Engram format, #229)}
    """
    from api.downloads import resolve_request_token, start_download
    from core.helpers import public_dict

    eng = ENGINES.get((engine or "").strip().lower())
    if eng is None:
        return jsonify({"error": f"unknown engine '{engine}'"}), 404
    body = request.get_json(force=True) or {}
    if not eng.capabilities.get("virtual_models"):
        return _download_recommended(eng, body)
    model_path = eng.canonical_model_path(str(body.get("model") or ""))
    # A choice the download offers (DeepSeek-V4.1-Flash's Engram format, #229).
    engram = str(body.get("engram") or "").strip().lower()
    if engram and model_path:
        formats = getattr(eng, "engram_formats", lambda _p: [])(model_path)
        if engram not in formats:
            if not formats:
                return jsonify({"error": f"'{body.get('model')}' has no Engram format to pick"}), 400
            return jsonify({"error": f"engram must be one of {', '.join(formats)}"}), 400
    plan = (eng.download_plan(model_path, engram=engram) if engram else eng.download_plan(model_path)) \
        if model_path else None
    if plan is None:
        return jsonify({"error": f"'{body.get('model')}' is not a downloadable {eng.label} model"}), 400
    ok, reason = eng.availability(get_vendor())
    if not ok:
        return jsonify({"error": reason}), 400

    existing = next((m for m in eng.virtual_models() if m["path"] == model_path), {})
    if existing.get("local_shards"):
        return jsonify({"error": f"{plan['model_id']} is already downloaded"}), 409
    current = existing.get("download") or {}
    if current.get("status") in ("downloading", "paused", "failed"):
        return jsonify({
            "error": f"{plan['model_id']} already has a {current['status']} download; "
                     "resume, retry or cancel it in the Downloads tab",
            "download_id": current["id"],
        }), 409

    token, token_id, err = resolve_request_token(body)
    if err:
        return jsonify({"error": err}), 400
    dl, err, code = start_download(
        plan["repo_id"], plan["filename"], token, token_id,
        float(body.get("speed_limit_mbps", 0) or 0),
        dest_path=plan["dest_path"], revision=plan["revision"],
        record_source=False, extra={"engine_model": plan["model_id"]},
        extra_files=plan.get("extra_files") or (), joins=plan.get("joins") or None,
        extra_sources=plan.get("extra_sources") or (),
        filename_path=plan.get("filename_path") or "",
    )
    if err:
        return jsonify({"error": err}), code
    return jsonify(public_dict(dl)), 201


def _download_recommended(eng, body: dict):
    """One of an engine's recommended model files (whisper.cpp's), as an
    ordinary download into the folder a download of that file always uses,
    so the same file fetched from the Downloads tab is the same model."""
    from api.downloads import (ACTIVE_DOWNLOAD_STATUSES, default_dest_path,
                               resolve_request_token, start_download)
    from core.helpers import public_dict
    from core.state import downloads, downloads_lock

    name = str(body.get("model") or "").strip()
    rec = next((m for m in eng.recommended_models() if m["id"] == name), None)
    if rec is None:
        return jsonify({"error": f"'{name}' is not a recommended {eng.label} model"}), 400
    ok, reason = eng.availability(get_vendor())
    if not ok:
        return jsonify({"error": reason}), 400

    dest = default_dest_path(rec["repo_id"], rec["filename"])
    # The downloader writes to the file's own name, so a file left by a
    # download that failed or is paused is not a finished model.
    with downloads_lock:
        unfinished = next((d for d in downloads.values()
                           if d.get("dest_path") == dest and d.get("filename") == rec["filename"]
                           and d.get("status") in (*ACTIVE_DOWNLOAD_STATUSES, "failed")), None)
    if unfinished:
        return jsonify({
            "error": f"{rec['id']} already has a {unfinished['status']} download; "
                     "resume, retry or cancel it in the Downloads tab",
            "download_id": unfinished.get("id"),
        }), 409
    if os.path.exists(os.path.join(dest, rec["filename"])):
        return jsonify({"error": f"{rec['id']} is already downloaded"}), 409

    token, token_id, err = resolve_request_token(body)
    if err:
        return jsonify({"error": err}), 400
    dl, err, code = start_download(
        rec["repo_id"], rec["filename"], token, token_id,
        float(body.get("speed_limit_mbps", 0) or 0),
        extra={"engine_model": rec["id"]},
    )
    if err:
        return jsonify({"error": err}), code
    return jsonify(public_dict(dl)), 201
