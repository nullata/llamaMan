# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Runtime settings that used to be environment variables (issue #124).

Each setting has an environment variable it was configured by. Until it is
saved in the UI, its value comes from that variable (or the default); once
saved, the stored value wins and the variable is ignored. The environment
route is deprecated: the UI shows which settings still come from it.

Scope: "cluster" settings are one value for every node (settings["runtime"]);
"node" settings are per node, in the existing per-node namespace
(settings["nodes"][<node_id>], core/node_settings.py), because they describe
a machine - its model capacity, GPUs, images. Writes go through
merge_settings, so nodes never overwrite each other.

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
    # None: Settings only (added after environment configuration was
    # deprecated, so there is no variable to read).
    env: str | None
    kind: str            # int | bool | str | choice | list
    default: object
    scope: str           # node | cluster
    label: str
    minimum: int | None = None
    # Where the env/default value comes from when nothing is stored: the name
    # of a config attribute (read at call time, so tests patching config keep
    # working), or None to parse the environment variable here.
    fallback: str | None = None
    choices: tuple = ()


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
    Spec("audio_upload_max_mb", None, "int", 25, "cluster",
         "Largest audio upload", minimum=1),
    Spec("cluster_online_window_s", "CLUSTER_NODE_ONLINE_WINDOW_S", "int", 45, "cluster",
         "Seconds without a heartbeat before a node counts as offline", minimum=5),
    # ---- hardware (per node) ----
    Spec("gpu_type", "GPU_TYPE", "choice", "", "node", "GPU type",
         choices=("", "cuda", "rocm", "intel", "vulkan")),
    Spec("gpu_devices", "LLAMA_GPU_DEVICES", "str", "", "node", "GPUs instances may use",
         fallback="LLAMA_GPU_DEVICES"),
    # ---- images and Strata ----
    Spec("llama_image", "LLAMA_IMAGE", "str", "", "node", "Default llama.cpp image",
         fallback="@llama_image"),
    Spec("strata_enabled", "STRATA_ENABLED", "bool", False, "node", "Strata engine",
         fallback="STRATA_ENABLED"),
    Spec("strata_image", "STRATA_IMAGE", "str", "strata:latest", "node", "Default Strata image",
         fallback="STRATA_IMAGE"),
    Spec("strata_build_image", "STRATA_BUILD_IMAGE", "str", "strata:latest", "node",
         "Name of the image built from the repository", fallback="STRATA_BUILD_IMAGE"),
    Spec("strata_repo", "STRATA_REPO", "str", "Niko1221/Strata", "cluster",
         "Strata repository (GitHub owner/name)", fallback="STRATA_REPO"),
    Spec("strata_repo_ref", "STRATA_REPO_REF", "str", "main", "cluster",
         "Strata repository branch, tag or commit", fallback="STRATA_REPO_REF"),
    Spec("strata_web_hosts", "STRATA_WEB_HOSTS", "list", [], "cluster",
         "Extra host names for Strata's web app", fallback="STRATA_WEB_HOSTS"),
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
    if spec.kind == "list":
        items = raw if isinstance(raw, (list, tuple)) else str(raw or "").split(",")
        return [str(i).strip() for i in items if str(i).strip()]
    v = str(raw if raw is not None else "").strip()
    if spec.kind == "choice":
        v = v.lower()
        if v not in spec.choices:
            raise SettingError(f"{spec.label}: must be one of {', '.join(c or 'auto' for c in spec.choices)}")
    if spec.key == "gpu_devices" and v and not all(p.strip().isdigit() for p in v.split(",")):
        raise SettingError(f"{spec.label}: GPU numbers separated by commas, e.g. 0,1")
    if spec.key in ("llama_image", "strata_image", "strata_build_image", "strata_repo",
                    "strata_repo_ref") and spec.key != "llama_image" and not v:
        raise SettingError(f"{spec.label}: can't be empty")
    return v


def _stored(spec: Spec, settings: dict):
    if spec.scope == "node":
        node = (settings.get("nodes") or {}).get(_node_id()) or {}
        return node.get(spec.key)
    return (settings.get("runtime") or {}).get(spec.key)


def _env_raw(spec: Spec) -> str:
    return os.environ.get(spec.env, "") if spec.env else ""


def _env_value(spec: Spec):
    raw = _env_raw(spec)
    if raw.strip() == "":
        return None
    try:
        return _parse(spec, raw)
    except SettingError:
        logger.warning("Ignoring invalid %s=%r; using the default", spec.env, raw)
        return None


def _fallback_value(spec: Spec):
    """The env-or-default value for a spec with a config fallback."""
    import config
    if spec.fallback == "@llama_image":
        # Env LLAMA_IMAGE, else the image for this node's GPU type.
        return config.LLAMA_IMAGE if os.environ.get("LLAMA_IMAGE", "").strip() else _vendor_image()
    return getattr(config, spec.fallback)


def _vendor_image() -> str:
    import config
    from core.gpu import get_vendor
    return config._VENDOR_IMAGE_DEFAULTS.get(get_vendor() or "", "ghcr.io/ggml-org/llama.cpp:server")


def resolve(key: str) -> tuple[object, str]:
    """(value, source) with source "stored", "env" or "default"."""
    spec = BY_KEY[key]
    stored = _stored(spec, _settings())
    if stored is not None:
        try:
            value = _parse(spec, stored)
            # An empty stored image means "pick by GPU type".
            if spec.key == "llama_image" and not value:
                return _vendor_image(), "stored"
            return value, "stored"
        except SettingError:
            logger.warning("Stored %s is invalid (%r); ignoring it", key, stored)
    source = "env" if _env_raw(spec).strip() else "default"
    if spec.fallback:
        return _fallback_value(spec), source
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
            "env_set": bool(_env_raw(spec).strip()),
            "default": spec.default,
            "kind": spec.kind,
            "minimum": spec.minimum,
            "choices": list(spec.choices),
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
        patch["nodes"] = {_node_id(): node}
    if patch:
        from storage import get_storage
        get_storage().merge_settings(patch)
        invalidate()
        for key in values:
            spec = BY_KEY[key]
            if _env_raw(spec).strip():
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


def audio_upload_max_mb() -> int:
    return get("audio_upload_max_mb")


def cluster_online_window() -> int:
    return get("cluster_online_window_s")


def gpu_type_override() -> str:
    """The GPU type set in Settings or GPU_TYPE ("" = auto-detect)."""
    return get("gpu_type")


def gpu_devices() -> str:
    return get("gpu_devices")


def llama_image() -> str:
    return get("llama_image")


def strata_enabled() -> bool:
    return bool(get("strata_enabled"))


def strata_image() -> str:
    return get("strata_image")


def strata_build_image() -> str:
    return get("strata_build_image")


def strata_repo() -> str:
    return get("strata_repo")


def strata_repo_ref() -> str:
    return get("strata_repo_ref")


def strata_web_hosts() -> list:
    return get("strata_web_hosts")
