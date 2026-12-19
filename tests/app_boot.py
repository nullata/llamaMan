# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Import app.py for tests without running its boot side effects (#186).

`import app` is not a safe test action: app.py at import time runs
load_state() against the shared test storage (adopting instances, reading
the Docker daemon), start_background_poller() (poller + eager-wake daemon
threads that never stop), and re-binds idle proxies for any sleeping
instance in state.json - real werkzeug servers in proxy.idle_proxies that
no test ever clears. The first of those to happen in a full-suite run was
test_cluster's __import__("app"), which bound a live proxy on port 8001
and made test_launch_claim_race's port assertions flaky.

import_app() imports the app module with those effects suppressed and
returns it. Boot order inside app.py is what dictates the patch targets:
its `from proxy import start_idle_proxy` and `from core.monitoring import
start_background_poller` run during its own import, so patching those
names on their source modules before importing takes.
"""

import sys
from unittest.mock import patch


def import_app():
    """The app module, imported once, without threads, adoption or proxy
    binds. Idempotent: later calls just return the already-imported module
    (boot already happened under the first call's suppressions)."""
    if "app" in sys.modules:
        return sys.modules["app"]
    with patch("core.state.load_state", return_value=[]), \
         patch("core.monitoring.start_background_poller"), \
         patch("proxy.start_idle_proxy"):
        import app as app_module
    return app_module
