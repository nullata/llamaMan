# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

DEFAULT_PROXY_SAMPLING_TEMPERATURE = 0.8
MAX_PROXY_SAMPLING_TEMPERATURE = 2.0
DEFAULT_PROXY_SAMPLING_TOP_K = 40
DEFAULT_PROXY_SAMPLING_TOP_P = 0.95
DEFAULT_PROXY_SAMPLING_MIN_P = 0.05
DEFAULT_PROXY_SAMPLING_PRESENCE_PENALTY = 0.0
MIN_PROXY_SAMPLING_PRESENCE_PENALTY = -2.0
MAX_PROXY_SAMPLING_PRESENCE_PENALTY = 2.0
DEFAULT_PROXY_SAMPLING_FREQUENCY_PENALTY = 0.0
MIN_PROXY_SAMPLING_FREQUENCY_PENALTY = -2.0
MAX_PROXY_SAMPLING_FREQUENCY_PENALTY = 2.0
DEFAULT_PROXY_SAMPLING_REPEAT_PENALTY = 0.0
MIN_PROXY_SAMPLING_REPEAT_PENALTY = 0.0
MAX_PROXY_SAMPLING_REPEAT_PENALTY = 2.0

# The fields the overrides can set, each sent under its own name, in the
# order the launch form lists them. proxy_sampling_fields names the ones
# switched on (#232).
SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "min_p",
                   "presence_penalty", "frequency_penalty", "repeat_penalty")
# Switched on in a config or preset saved before the list: the five fields
# the overrides always forced then.
FIELDS_BEFORE_THE_LIST = ("temperature", "top_k", "top_p", "presence_penalty", "repeat_penalty")
# The Messages API takes only temperature, top_p and top_k (#201).
ANTHROPIC_FIELDS = ("temperature", "top_k", "top_p")

_DEFAULTS = {
    "temperature": DEFAULT_PROXY_SAMPLING_TEMPERATURE,
    "top_k": DEFAULT_PROXY_SAMPLING_TOP_K,
    "top_p": DEFAULT_PROXY_SAMPLING_TOP_P,
    "min_p": DEFAULT_PROXY_SAMPLING_MIN_P,
    "presence_penalty": DEFAULT_PROXY_SAMPLING_PRESENCE_PENALTY,
    "frequency_penalty": DEFAULT_PROXY_SAMPLING_FREQUENCY_PENALTY,
    "repeat_penalty": DEFAULT_PROXY_SAMPLING_REPEAT_PENALTY,
}

PROXY_SAMPLING_OVERRIDE_KEYS = (
    "proxy_sampling_override_enabled",
    "proxy_sampling_temperature",
    "proxy_sampling_top_k",
    "proxy_sampling_top_p",
    "proxy_sampling_min_p",
    "proxy_sampling_presence_penalty",
    "proxy_sampling_frequency_penalty",
    "proxy_sampling_repeat_penalty",
    "proxy_sampling_fields",
)

PROXY_SAMPLING_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/completion",
    "/chat/completions",
})

ANTHROPIC_SAMPLING_PATHS = frozenset({"/v1/messages"})


def sampling_fields(config: dict | None) -> list[str]:
    """The fields switched on, in SAMPLING_FIELDS order. A config without the
    list (saved before it) has the five fields of before."""
    fields = (config or {}).get("proxy_sampling_fields")
    if fields is None:
        return list(FIELDS_BEFORE_THE_LIST)
    return [f for f in SAMPLING_FIELDS if f in fields]


def proxy_sampling_from(source: dict | None) -> dict:
    """Every override key from a preset or config, with the defaults for the
    ones it lacks, and the list of the fields switched on."""
    source = source or {}
    out = {"proxy_sampling_override_enabled": bool(source.get("proxy_sampling_override_enabled", False))}
    for field in SAMPLING_FIELDS:
        out[f"proxy_sampling_{field}"] = source.get(f"proxy_sampling_{field}", _DEFAULTS[field])
    out["proxy_sampling_fields"] = sampling_fields(source)
    return out


def _parse_fields(value) -> tuple[list[str] | None, str | None]:
    if value is None:
        return list(FIELDS_BEFORE_THE_LIST), None
    if not isinstance(value, list) or not all(isinstance(f, str) for f in value):
        return None, "proxy_sampling_fields must be a list of field names"
    for f in value:
        if f not in SAMPLING_FIELDS:
            return None, (f"proxy_sampling_fields has an unknown field {f!r} "
                          f"(known: {', '.join(SAMPLING_FIELDS)})")
    return [f for f in SAMPLING_FIELDS if f in value], None


def _parse_number(body: dict, field: str, low: float, high: float) -> tuple[float | None, str | None]:
    key = f"proxy_sampling_{field}"
    try:
        value = float(body.get(key, _DEFAULTS[field]))
    except (TypeError, ValueError):
        return None, f"{key} must be a number"
    if value < low or value > high:
        return None, f"{key} must be >= {low:g} and <= {high:g}"
    return value, None


def parse_proxy_sampling_config(body: dict) -> tuple[dict, str | None]:
    enabled = bool(body.get("proxy_sampling_override_enabled", False))

    try:
        temperature = float(body.get("proxy_sampling_temperature", DEFAULT_PROXY_SAMPLING_TEMPERATURE))
    except (TypeError, ValueError):
        return {}, "proxy_sampling_temperature must be a number"
    if temperature < 0 or temperature > MAX_PROXY_SAMPLING_TEMPERATURE:
        return {}, f"proxy_sampling_temperature must be >= 0 and <= {MAX_PROXY_SAMPLING_TEMPERATURE:g}"

    try:
        top_k = int(body.get("proxy_sampling_top_k", DEFAULT_PROXY_SAMPLING_TOP_K))
    except (TypeError, ValueError):
        return {}, "proxy_sampling_top_k must be an integer"
    if top_k < 0:
        return {}, "proxy_sampling_top_k must be >= 0"

    try:
        top_p = float(body.get("proxy_sampling_top_p", DEFAULT_PROXY_SAMPLING_TOP_P))
    except (TypeError, ValueError):
        return {}, "proxy_sampling_top_p must be a number"
    if top_p <= 0 or top_p > 1:
        return {}, "proxy_sampling_top_p must be > 0 and <= 1"

    min_p, err = _parse_number(body, "min_p", 0.0, 1.0)
    if err:
        return {}, err
    presence_penalty, err = _parse_number(
        body, "presence_penalty", MIN_PROXY_SAMPLING_PRESENCE_PENALTY, MAX_PROXY_SAMPLING_PRESENCE_PENALTY)
    if err:
        return {}, err
    frequency_penalty, err = _parse_number(
        body, "frequency_penalty", MIN_PROXY_SAMPLING_FREQUENCY_PENALTY, MAX_PROXY_SAMPLING_FREQUENCY_PENALTY)
    if err:
        return {}, err
    repeat_penalty, err = _parse_number(
        body, "repeat_penalty", MIN_PROXY_SAMPLING_REPEAT_PENALTY, MAX_PROXY_SAMPLING_REPEAT_PENALTY)
    if err:
        return {}, err
    fields, err = _parse_fields(body.get("proxy_sampling_fields"))
    if err:
        return {}, err

    return {
        "proxy_sampling_override_enabled": enabled,
        "proxy_sampling_temperature": temperature,
        "proxy_sampling_top_k": top_k,
        "proxy_sampling_top_p": top_p,
        "proxy_sampling_min_p": min_p,
        "proxy_sampling_presence_penalty": presence_penalty,
        "proxy_sampling_frequency_penalty": frequency_penalty,
        "proxy_sampling_repeat_penalty": repeat_penalty,
        "proxy_sampling_fields": fields,
    }, None


def proxy_sampling_overrides_enabled(config: dict | None) -> bool:
    return bool((config or {}).get("proxy_sampling_override_enabled", False))


def _value(config: dict, field: str):
    cast = int if field == "top_k" else float
    return cast(config.get(f"proxy_sampling_{field}", _DEFAULTS[field]))


def _apply(body: dict, config: dict, fields) -> dict:
    updated = dict(body)
    for field in fields:
        value = _value(config, field)
        if field == "repeat_penalty" and value <= 0:
            continue   # 0 = not sent: the client's own (or the server's) stays
        updated[field] = value
    return updated


def apply_anthropic_sampling_overrides(body: dict, config: dict | None) -> dict:
    """The overrides on a Messages API body: the fields switched on among the
    three that API has."""
    if not proxy_sampling_overrides_enabled(config):
        return body
    return _apply(body, config, [f for f in sampling_fields(config) if f in ANTHROPIC_FIELDS])


def apply_proxy_sampling_overrides(body: dict, config: dict | None) -> dict:
    """The fields switched on replace the client's; the rest pass through."""
    if not proxy_sampling_overrides_enabled(config):
        return body
    return _apply(body, config, sampling_fields(config))
