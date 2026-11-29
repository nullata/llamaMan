# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Loop count for looped models (Dory, Nanbeige, Inkling-2 looped, ...).

llama.cpp has no flag for it: the count is GGUF metadata, changed with
--override-kv. The key is read from the model file, so callers only supply a
number. Unset leaves the model's own value.
"""

# Checked in this order; <arch> is general.architecture.
_KEY_SUFFIXES = ("loop.count", "num_loops")


def loop_info(metadata) -> dict:
    """{"loop_key", "loop_count"} for a looped model's metadata, else {}."""
    if not isinstance(metadata, dict):
        return {}
    arch = metadata.get("general.architecture") or ""
    for suffix in _KEY_SUFFIXES:
        key = f"{arch}.{suffix}"
        value = metadata.get(key)
        if arch and isinstance(value, int) and not isinstance(value, bool):
            return {"loop_key": key, "loop_count": value}
    return {}


def parse_loop_count(body: dict) -> tuple[dict, str | None]:
    """Validate a launch/preset payload's loop_count (blank = model default)."""
    raw = body.get("loop_count")
    if raw is None or str(raw).strip() == "":
        return {"loop_count": None}, None
    try:
        count = int(str(raw).strip())
    except ValueError:
        return {}, "loop_count must be a whole number"
    if count < 1:
        return {}, "loop_count must be at least 1"
    return {"loop_count": count}, None


def loop_count_flags(model_path: str, config: dict) -> list[str]:
    """The --override-kv for config["loop_count"]; [] when unset, when the model
    isn't looped, or when Extra Args already overrides the same key."""
    parsed, err = parse_loop_count(config)
    if err or parsed["loop_count"] is None or not model_path.lower().endswith(".gguf"):
        return []
    from api.models import get_cached_gguf_metadata
    key = loop_info(get_cached_gguf_metadata(model_path)).get("loop_key")
    if not key or f"{key}=" in str(config.get("extra_args") or ""):
        return []
    return ["--override-kv", f"{key}=int:{parsed['loop_count']}"]
