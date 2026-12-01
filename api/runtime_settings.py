# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Runtime settings API (issue #124): the values that used to be environment
variables, each with where its current value comes from. Node-scoped values
belong to the node serving the request; the UI reaches a peer's through the
cluster proxy."""

import os

from flask import Blueprint, jsonify, request

from core import runtime_settings as rs

bp = Blueprint("runtime_settings", __name__)


def _payload():
    try:
        from core.gpu import detected_vendor
        detected = detected_vendor()
    except Exception:
        detected = None
    return {
        "settings": rs.describe(),
        "backend": "mariadb" if os.environ.get("DATABASE_URL", "").strip() else "json",
        "gpu_detected": detected,
    }


@bp.route("/api/runtime-settings", methods=["GET"])
def api_runtime_settings():
    return jsonify(_payload())


@bp.route("/api/runtime-settings", methods=["PATCH"])
def api_runtime_settings_save():
    """Body: {key: value, ...}. Saving moves a value off the environment."""
    body = request.get_json(force=True, silent=True) or {}
    try:
        rs.save(body)
    except rs.SettingError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(_payload())
