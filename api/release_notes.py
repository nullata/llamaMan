# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Release notes modal: the notes, and which version each user has seen.

"Seen" is a {username: version} settings key, so it persists in both storage
backends and is shared by cluster nodes.
"""

from flask import Blueprint, jsonify, session

from config import VERSION
from core.release_notes import notes_html
from storage import get_storage

SEEN_KEY = "last_seen_release_notes"

bp = Blueprint("release_notes", __name__)


@bp.route("/api/release-notes", methods=["GET"])
def api_release_notes():
    body = notes_html(VERSION)
    user = session.get("user")
    unseen = False
    if user and body:
        seen = get_storage().get_settings().get(SEEN_KEY) or {}
        unseen = seen.get(user) != VERSION
    return jsonify({"version": VERSION, "html": body, "unseen": unseen})


@bp.route("/api/release-notes/seen", methods=["POST"])
def api_release_notes_seen():
    user = session.get("user")
    if not user:
        return jsonify({"error": "Not signed in"}), 401
    # A merge, so other users' entries and other settings are untouched.
    get_storage().merge_settings({SEEN_KEY: {user: VERSION}})
    return jsonify({"status": "saved"})
