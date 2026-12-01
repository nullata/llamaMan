# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Runtime settings that used to be environment variables (issue #124).

Each setting has an environment variable it was configured by. Until it is
saved in the UI, its value comes from that variable (or the default); once
saved, the stored value wins and the variable is ignored. The environment
route is deprecated: the UI shows which settings still come from it.

Scope: "cluster" settings are one value for every node (settings["runtime"]);
"node" settings are per node (settings["node_runtime"][<node_id>]), because
they describe a machine - its model capacity, GPUs, images. Both live in the
shared settings blob, written with merge_settings so nodes never overwrite
each other.

Reads are cached for a few seconds: some of these are read on every request.
"""

import os
import threading
import time
from dataclasses import dataclass

from config import logger

_CACHE_TTL_S = 5.0


@dataclass(frozen=True)
class Spec:
    key: str
    env: str
    kind: str            # int | bool | str
    default: object
    scope: str           # node | cluster
    label: str
    minimum: int | None = None


SPECS: tuple[Spec, ...] = (
    # Default 1: what the Docker image always set (its ENV), so installs that
    # never configured it keep one model at a time.
    Spec("max_models", "LLAMAMAN_MAX_MODELS", "int", 1, "node",
         "Max models loaded at once (0 = unlimited)", minimum=0),
    Spec("idle_timeout_min", "LLAMAMAN_IDLE_TIMEOUT", "int", 0, "cluster",
         "Idle timeout for API-loaded models, minutes (0 = off)", minimum=0),
    Spec("health_check_timeout_s", "HEALTH_CHECK_TIMEOUT", "int", 3, "cluster",
         "Health check timeout, seconds", minimum=1),
    Spec("model_load_timeout_s", "MODEL_LOAD_TIMEOUT", "int", 300, "cluster",
         "Model load timeout, seconds", minimum=1),
    Spec("request_timeout_s", "REQUEST_TIMEOUT", "int", 300, "cluster",
         "Request timeout, seconds", minimum=1),
    Spec("strata_load_timeout_s", "STRATA_LOAD_TIMEOUT", "int", 3600, "cluster",
         "Strata load timeout, seconds", minimum=1),
    Spec("pdf_max_concurrent", "LLAMAMAN_PDF_MAX_CONCURRENT", "int", 4, "cluster",
         "PDF pages rasterized at once", minimum=1),
    Spec("cluster_online_window_s", "CLUSTER_NODE_ONLINE_WINDOW_S", "int", 45, "cluster",
         "Seconds without a heartbeat before a node counts as offline", minimum=5),
)
BY_KEY = {s.key: s for s in SPECS}

_cache: dict = {"at": 0.0, "settings": None}
_cache_lock = threading.Lock()


class SettingError(ValueError):
    """An invalid value for a runtime setting."""


def _node_id() -> str:
    from core.cluster import get_node_id
    return get_node_id()


def _settings() -> dict:
    now = time.monotonic()
    with _cache_lock:
        if _cache["settings"] is not None and now - _cache["at"] < _CACHE_TTL_S:
            return _cache["settings"]
    try:
        from storage import get_storage
        s = get_storage().get_settings() or {}
    except Exception as e:  # storage down: fall back to env/defaults
        logger.debug("runtime settings: storage unavailable (%s)", e)
        s = {}
    with _cache_lock:
        _cache["settings"] = s
        _cache["at"] = now
    return s


def invalidate() -> None:
    with _cache_lock:
        _cache["settings"] = None


def _parse(spec: Spec, raw):
    """Coerce a value from env (string) or JSON to the spec's type."""
    if spec.kind == "int":
        try:
            v = int(str(raw).strip())
        except (TypeError, ValueError):
            raise SettingError(f"{spec.label}: must be a whole number")
        if spec.minimum is not None and v < spec.minimum:
            raise SettingError(f"{spec.label}: must be at least {spec.minimum}")
        return v
    if spec.kind == "bool":
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    return str(raw).strip()


def _stored(spec: Spec, settings: dict):
    if spec.scope == "node":
        node = (settings.get("node_runtime") or {}).get(_node_id()) or {}
        return node.get(spec.key)
    return (settings.get("runtime") or {}).get(spec.key)


def _env_value(spec: Spec):
    raw = os.environ.get(spec.env)
    if raw is None or raw.strip() == "":
        return None
    try:
        return _parse(spec, raw)
    except SettingError:
        logger.warning("Ignoring invalid %s=%r; using the default", spec.env, raw)
        return None


def resolve(key: str) -> tuple[object, str]:
    """(value, source) with source "stored", "env" or "default"."""
    spec = BY_KEY[key]
    stored = _stored(spec, _settings())
    if stored is not None:
        try:
            return _parse(spec, stored), "stored"
        except SettingError:
            logger.warning("Stored %s is invalid (%r); ignoring it", key, stored)
    env = _env_value(spec)
    if env is not None:
        return env, "env"
    return spec.default, "default"


def get(key: str):
    return resolve(key)[0]


def describe() -> list[dict]:
    """Every setting with its effective value and where it comes from."""
    out = []
    for spec in SPECS:
        value, source = resolve(spec.key)
        out.append({
            "key": spec.key,
            "label": spec.label,
            "value": value,
            "source": source,
            "scope": spec.scope,
            "env": spec.env,
            "env_set": _env_value(spec) is not None,
            "default": spec.default,
            "kind": spec.kind,
            "minimum": spec.minimum,
        })
    return out


def save(values: dict) -> list[dict]:
    """Validate and store values ({key: value}). Raises SettingError (nothing
    is saved) on an unknown key or a bad value."""
    cluster, node = {}, {}
    for key, raw in (values or {}).items():
        spec = BY_KEY.get(key)
        if spec is None:
            raise SettingError(f"unknown setting: {key}")
        (node if spec.scope == "node" else cluster)[key] = _parse(spec, raw)
    patch = {}
    if cluster:
        patch["runtime"] = cluster
    if node:
        patch["node_runtime"] = {_node_id(): node}
    if patch:
        from storage import get_storage
        get_storage().merge_settings(patch)
        invalidate()
        for key in values:
            spec = BY_KEY[key]
            if _env_value(spec) is not None:
                logger.info("%s is now stored in settings; the %s environment variable is ignored",
                            key, spec.env)
    return describe()


def env_sourced() -> list[str]:
    """Settings still coming from an environment variable (for a startup note)."""
    return [s.env for s in SPECS if resolve(s.key)[1] == "env"]


# ---- accessors (call sites use these, so tests can patch one name) ----
def max_models() -> int:
    return get("max_models")


def idle_timeout_min() -> int:
    return get("idle_timeout_min")


def health_check_timeout() -> int:
    return get("health_check_timeout_s")


def model_load_timeout() -> int:
    return get("model_load_timeout_s")


def request_timeout() -> int:
    return get("request_timeout_s")


def strata_load_timeout() -> int:
    return get("strata_load_timeout_s")


def pdf_max_concurrent() -> int:
    return get("pdf_max_concurrent")


def cluster_online_window() -> int:
    return get("cluster_online_window_s")
