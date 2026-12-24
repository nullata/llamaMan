# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Release notes modal: the notes, and which version each user has seen.

"Seen" is a {username: version} settings key, so it persists in both storage
backends and is shared by cluster nodes.
"""

from flask import Blueprint, jsonify, request, session

from config import VERSION
from core.release_notes import neighbours, notes_html, read_text, chains
from storage import get_storage

SEEN_KEY = "last_seen_release_notes"

bp = Blueprint("release_notes", __name__)


@bp.route("/api/release-notes", methods=["GET"])
def api_release_notes():
    """The running version's notes, or with ?for=<version> the notes of that
    release chain for prev/next browsing. Browsing never reports unseen and
    never touches the seen key."""
    notes = read_text()
    version = VERSION
    requested = request.args.get("for")
    if requested:
        group = next((g for g in chains(notes) if requested in g), None)
        if group is None:
            return jsonify({"error": "No such release"}), 404
        version = group[0]
    older, newer = neighbours(version, notes)
    body = notes_html(version)
    user = session.get("user")
    unseen = False
    if user and body and not requested:
        seen = get_storage().get_settings().get(SEEN_KEY) or {}
        unseen = seen.get(user) != VERSION
    return jsonify({"version": version, "html": body, "unseen": unseen,
                    "prev": older, "next": newer})


@bp.route("/api/release-notes/seen", methods=["POST"])
def api_release_notes_seen():
    user = session.get("user")
    if not user:
        return jsonify({"error": "Not signed in"}), 401
    # A merge, so other users' entries and other settings are untouched.
    get_storage().merge_settings({SEEN_KEY: {user: VERSION}})
    return jsonify({"status": "saved"})
