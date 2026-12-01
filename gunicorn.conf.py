# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

# Gunicorn configuration for llamaMan
#
# Usage:
#   gunicorn app:app
#
# Or with explicit config:
#   gunicorn -c gunicorn.conf.py app:app

import os

# Bind to both the management/cluster port (5000) and the client-facing
# inference port (42069, OpenWebUI's OLLAMA_BASE_URL). One Flask app, one
# worker pool, both ports - replaces the old werkzeug make_server-in-a-thread
# setup that ran two different WSGI runtimes side by side. Override either
# with GUNICORN_BIND (comma-separated) or LLAMAMAN_PROXY_PORT.
_default_inference_port = os.environ.get("LLAMAMAN_PROXY_PORT", "42069")
_default_bind = f"0.0.0.0:5000,0.0.0.0:{_default_inference_port}"
bind = [b.strip() for b in os.environ.get("GUNICORN_BIND", _default_bind).split(",") if b.strip()]

# IMPORTANT: Must use exactly 1 worker. The app uses in-memory state
# (instances, downloads, locks) that cannot be shared across processes.
# Use threads for concurrency instead.
workers = 1
# In a cluster, each cross-node forwarded inference request holds a thread for
# the ENTIRE generation (it lands on this UI/API port via the peer's advertise
# URL), and it competes with dashboard polls, reachability probes, and the
# cross-node management proxy. 8 starved easily and made nodes flap offline, so
# this is sized generously - threads are cheap here (the work is I/O-bound,
# mostly waiting on llama-server).
threads = 32

# Worker class - gthread supports threading within a single worker
worker_class = "gthread"

# Timeout - model launches can take a while
timeout = int(os.environ.get("GUNICORN_TIMEOUT", 300))

# Graceful shutdown timeout
graceful_timeout = 30

# Logging
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("GUNICORN_LOG_LEVEL", "info")

# IMPORTANT: preload_app MUST be False.  With preload_app=True the module-level
# code (load_state, background poller, proxy thread) runs in the *master*
# process.  The single worker is a fork with its own copy of memory, so it
# never sees status updates from the poller, instances launched by the proxy,
# or any state changes.  Worker crashes also reset state to the master's
# original snapshot instead of reading from disk.
preload_app = False


def when_ready(server):
    """Startup banner: printed once by the master when it's ready to accept
    connections (preload_app is off, so nothing else runs here). Read from
    the environment only - the app itself isn't loaded in the master."""
    import sys
    from pathlib import Path
    from urllib.parse import urlparse

    here = Path(__file__).parent
    try:
        art = (here / "banner.txt").read_text().rstrip()
    except OSError:
        art = "llamaMan"
    try:
        version = (here / "VERSION").read_text().strip()
    except OSError:
        version = "?"

    db_url = os.environ.get("DATABASE_URL", "").strip()
    if db_url:
        u = urlparse(db_url)  # never print the credentials
        storage = f"MariaDB ({u.hostname or '?'}{f':{u.port}' if u.port else ''}{u.path or ''})"
    else:
        storage = f"JSON files ({os.environ.get('DATA_DIR', '/data')})"
    cluster_on = os.environ.get("CLUSTER_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")
    cluster = (f"on, advertising {os.environ.get('CLUSTER_ADVERTISE_URL', '(no CLUSTER_ADVERTISE_URL)')}"
               if cluster_on else "off")
    ports = ", ".join(b.rsplit(":", 1)[-1] for b in bind)

    info = [
        f"version   v{version}",
        f"node      {os.environ.get('LLAMAMAN_NODE_NAME', '').strip() or '(not set)'}",
        f"storage   {storage}",
        f"cluster   {cluster}",
        (f"ports     dashboard {bind[0].rsplit(':', 1)[-1]}, inference API {_default_inference_port}"
         if "GUNICORN_BIND" not in os.environ else f"listening {ports}"),
    ]
    sys.stderr.write("\n" + art + "\n\n" + "\n".join("  " + line for line in info) + "\n\n")
    sys.stderr.flush()
