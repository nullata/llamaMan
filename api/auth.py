# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

from flask import Blueprint, g, jsonify, make_response, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from config import logger
from core.api_key_usage import record_use
from storage import get_storage

bp = Blueprint("auth", __name__)

# Cached after first user is created so we don't hit disk on every request
_has_users: bool | None = None


def _check_has_users() -> bool:
    global _has_users
    if _has_users is True:
        return True
    result = get_storage().user_count() > 0
    if result:
        _has_users = True
    return result


def verify_bearer_token(auth_header: str, strict: bool = False) -> str | None:
    """Validate a bearer token from an Authorization header.

    Returns None on success, or an error string if auth fails.

    strict=True:  require a valid token, period (used when require_auth is on).
    strict=False: allow the request if no API keys exist yet (management endpoints).
    """
    storage = get_storage()

    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        # Bearer is for clients only - an API key. The cluster secret is NOT a
        # client credential; peers authenticate via the X-Cluster-Secret header
        # (see is_cluster_peer_request / before_request).
        key_id = storage.get_api_key_id(token)
        if key_id:
            record_use(storage, key_id)     # the key's Last used (#211)
            return None
        return "Invalid API key"

    if strict:
        return "API key required"

    # Non-strict: allow if no keys have been created yet
    if bool(storage.get_api_keys()):
        return "API key required"
    return None


def verify_client_token(headers) -> str | None:
    """Validate a client's API key on the model API or a proxy port, where
    require_auth is on. OpenAI and Ollama clients send `Authorization: Bearer`;
    the Anthropic SDK sends `x-api-key`. Bearer is read first when both come.

    Returns None on success, or an error string."""
    auth_header = headers.get("Authorization", "")
    if not auth_header.startswith("Bearer ") and headers.get("x-api-key"):
        auth_header = "Bearer " + headers.get("x-api-key")
    return verify_bearer_token(auth_header, strict=True)


def auth_error_payload(path: str, error: str, anthropic_version: str = "") -> dict:
    """A 401 body: Anthropic's shape on /v1/messages, or anywhere the client
    sends `anthropic-version` (the Anthropic SDK always does, on /v1/models
    too); the plain one elsewhere."""
    from core.api_errors import error_payload, family_for_path
    if anthropic_version or family_for_path(path) == "anthropic":
        return error_payload("anthropic", error, 401)
    return {"error": error}


def is_require_auth_enabled() -> bool:
    """Check if the require_auth setting is on (default: True)."""
    return get_storage().get_settings().get("require_auth", True) is not False


def is_cluster_peer_request() -> bool:
    """True if the request carries a valid cluster secret in X-Cluster-Secret -
    i.e. it's a trusted node-to-node call, not a client request."""
    from core.cluster import CLUSTER_SECRET_HEADER, verify_cluster_secret
    return verify_cluster_secret(request.headers.get(CLUSTER_SECRET_HEADER, ""))


def init_auth(app):
    """Register a before_request hook that enforces login on all routes.

    Auth is completely disabled until the first user account is created
    via /setup. Until then the app works exactly like it did before auth
    was added - no redirects, no 401s, nothing blocked.
    """

    @app.before_request
    def require_login():
        # Phase-timed (LLAMAMAN_PERF_LOG=1): runs on EVERY request and can do
        # one or two shared-DB round-trips (get_settings / verify_api_key).
        import time as _t
        _t0 = _t.monotonic()
        try:
            return _require_login_inner()
        finally:
            from config import PERF_LOG
            if PERF_LOG:
                ms = (_t.monotonic() - _t0) * 1000.0
                # Only log notable ones: this fires on every request incl. static.
                if ms >= 25:
                    logger.info("perf auth.before_request %.0fms  ep=%s",
                                ms, request.endpoint)

    def _require_login_inner():
        # Always allow auth pages, health check, and static assets
        if request.endpoint in ("auth.login", "auth.setup", "health", "static", None):
            return

        # Trusted node-to-node call (valid X-Cluster-Secret) - allow on any
        # endpoint. This is the ONLY thing the cluster secret authorizes; it is
        # never a client bearer.
        if is_cluster_peer_request():
            return

        # Llamaman blueprint: when require_auth is on, demand a valid token
        bp_name = request.blueprints[0] if request.blueprints else None
        if bp_name == "llamaman":
            if not is_require_auth_enabled():
                return
            error = verify_client_token(request.headers)
            if error:
                payload = auth_error_payload(request.path, error,
                                             request.headers.get("anthropic-version", ""))
                return jsonify(payload), 401
            return

        # MCP endpoint (kb-mcp blueprint): see docs/kb-mcp-plan.md §6.2/§7.
        if bp_name == "kb-mcp":
            # When the MCP server is off, ALLOW through: the blueprint handler
            # 404s uniformly. Demanding a bearer here while off would return
            # 401 in per_key mode vs 404 in global mode — a route-existence
            # oracle that contradicts the feature contract (§2: 404 for every
            # request when disabled).
            settings = get_storage().get_settings()
            if not settings.get("kb_mcp_enabled", False):
                return
            # CORS preflight never carries Authorization; the after_request on
            # the blueprint answers it, and the real request re-authenticates.
            if request.method == "OPTIONS":
                return
            # per_key: every tool is scoped to the caller's own topics (plus
            # the shared pool), so a key is required even when Require
            # Authentication is off — without one there is nobody to scope
            # to. The key's id goes on g for the handler.
            # NOTE (intentional, do not "fix"): a cluster peer with a valid
            # X-Cluster-Secret already returned above. It carries no key, so
            # in per_key mode the handler refuses it rather than showing it
            # everything.
            if settings.get("kb_mcp_access", "global") == "per_key":
                header = request.headers.get("Authorization", "")
                key_id = None
                if header.startswith("Bearer "):
                    storage = get_storage()
                    key_id = storage.get_api_key_id(header[7:])
                    record_use(storage, key_id)
                if not key_id:
                    return jsonify({"error": "Invalid API key"
                                    if header.startswith("Bearer ")
                                    else "API key required"}), 401
                g.kb_key_id = key_id
                return
            # global: one shared KB. Follows Require Authentication like the
            # rest of the app — off means open, on means any valid key.
            if not is_require_auth_enabled():
                return
            error = verify_bearer_token(
                request.headers.get("Authorization", ""), strict=True)
            if error:
                return jsonify({"error": error}), 401
            return

        # Check session (works for both UI pages and API calls from dashboard)
        if session.get("user"):
            return

        # API endpoints: check bearer token
        if request.path.startswith("/api/") or request.path.startswith("/v1/"):
            strict = is_require_auth_enabled()
            error = verify_bearer_token(
                request.headers.get("Authorization", ""), strict=strict)
            if error:
                return jsonify({"error": error}), 401
            return

        # Browser pages: redirect to setup or login
        if not _check_has_users():
            return redirect(url_for("auth.setup"))
        return redirect(url_for("auth.login"))


@bp.route("/login", methods=["GET", "POST"])
def login():
    storage = get_storage()

    if storage.user_count() == 0:
        return redirect(url_for("auth.setup"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = storage.get_user(username)
        if user and check_password_hash(user["password_hash"], password):
            session["user"] = username
            return redirect(url_for("index"))
        error = "Invalid username or password"

    resp = make_response(render_template("login.html", error=error, setup=False))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@bp.route("/setup", methods=["GET", "POST"])
def setup():
    storage = get_storage()

    if storage.user_count() > 0:
        return redirect(url_for("auth.login"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not username:
            error = "Username is required"
        elif len(password) < 4:
            error = "Password must be at least 4 characters"
        elif password != confirm:
            error = "Passwords do not match"
        else:
            global _has_users
            storage.save_user(username, generate_password_hash(password))
            _has_users = True
            session["user"] = username
            return redirect(url_for("index"))

    resp = make_response(render_template("login.html", error=error, setup=True))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@bp.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("auth.login"))
