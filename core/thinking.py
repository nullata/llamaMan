# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Thinking override (#142): a per-instance thinking level for requests that
don't choose one themselves.

Unlike the proxy sampling override, this never replaces the client's own
choice: a request that turns thinking on or off, or names an effort, is left
alone. It only fills the gap for clients that can't send the field.

Request shapes, per API:
- OpenAI chat: `reasoning_effort` (Strata; gpt-oss style templates read it
  from `chat_template_kwargs` on llama.cpp), and
  `chat_template_kwargs.enable_thinking` (Qwen3 style templates, Strata).
- Anthropic messages (Strata only): `thinking: {type: disabled}` and
  `output_config.effort`.
- OpenAI responses (Strata only): `reasoning.effort`.
- Ollama: the request's own `think` (false, true or a level), translated to
  the OpenAI fields before the override looks at them.
"""

THINKING_OVERRIDE_KEY = "thinking_override"
THINKING_LEVELS = ("low", "medium", "high")
# Every level some model has: one with its own (Engine.thinking_levels) may
# take xhigh, or no medium.
KNOWN_LEVELS = (*THINKING_LEVELS, "xhigh")
THINKING_VALUES = ("", "off", *KNOWN_LEVELS)   # "" = pass through
# Qwen4-35B-A3B's Thinking Effort, until #176 a Strata setup choice of its
# own. Presets and instances saved with one keep their level through
# thinking_override(); saving a preset again writes it as the override.
LEGACY_EFFORT_KEY = "strata_effort"

# Chat routes only: a raw-prompt completion has no chat template to read them.
THINKING_OPENAI_PATHS = frozenset({"/v1/chat/completions", "/chat/completions"})
THINKING_ANTHROPIC_PATHS = frozenset({"/v1/messages"})
THINKING_RESPONSES_PATHS = frozenset({"/v1/responses"})
THINKING_PATHS = THINKING_OPENAI_PATHS | THINKING_ANTHROPIC_PATHS | THINKING_RESPONSES_PATHS

_OPENAI_CTK_CHOICES = ("enable_thinking", "reasoning_effort", "thinking")
_OPENAI_BUDGET_KEYS = ("reasoning_budget_tokens", "thinking_budget_tokens")


def parse_thinking_config(body: dict, levels: tuple | None = None) -> tuple[dict, str | None]:
    """`levels`: the model's own levels (Engine.thinking_levels), None for the
    usual three. Only a model with its own had a Thinking Effort to carry over."""
    key = THINKING_OVERRIDE_KEY
    if levels and not body.get(key) and body.get(LEGACY_EFFORT_KEY):
        key = LEGACY_EFFORT_KEY
    value = body.get(key, "")
    value = (value or "").strip().lower() if isinstance(value, str) else value
    if value == "medium" and levels and "medium" not in levels:
        value = "high"                      # what Strata runs it as
    allowed = ("off", *(levels or THINKING_LEVELS))
    if value not in ("", *allowed):
        return {}, f"{key} must be one of: {', '.join(allowed)} (or empty to pass through)"
    return {THINKING_OVERRIDE_KEY: value}, None


def thinking_override(config: dict | None) -> str:
    config = config or {}
    value = config.get(THINKING_OVERRIDE_KEY) or config.get(LEGACY_EFFORT_KEY) or ""
    return value if value in THINKING_VALUES else ""


def carry_thinking(config: dict, preset: dict) -> None:
    """Put a preset's thinking level into an instance config, in place. Both
    keys go together, so a level the preset no longer has can't come back
    from the config's old Thinking Effort."""
    keys = (THINKING_OVERRIDE_KEY, LEGACY_EFFORT_KEY)
    if not any(k in preset for k in keys):
        return
    for k in keys:
        if k in preset:
            config[k] = preset[k]
        else:
            config.pop(k, None)


def _ctk(body: dict) -> dict:
    ctk = body.get("chat_template_kwargs")
    return ctk if isinstance(ctk, dict) else {}


def _openai_chose(body: dict) -> bool:
    if body.get("reasoning_effort") not in (None, "") or body.get("reasoning"):
        return True
    if any(body.get(k) is not None for k in _OPENAI_BUDGET_KEYS):
        return True
    return any(k in _ctk(body) for k in _OPENAI_CTK_CHOICES)


def _anthropic_chose(body: dict) -> bool:
    if body.get("thinking"):
        return True
    output_config = body.get("output_config")
    return isinstance(output_config, dict) and "effort" in output_config


def apply_openai_thinking(body: dict, config: dict | None) -> dict:
    level = thinking_override(config)
    if not level or _openai_chose(body):
        return body
    updated = dict(body)
    ctk = dict(_ctk(body))
    if level == "off":
        updated["reasoning_effort"] = "none"
        ctk["enable_thinking"] = False
    else:
        updated["reasoning_effort"] = level
        ctk["reasoning_effort"] = level
    updated["chat_template_kwargs"] = ctk
    return updated


def apply_anthropic_thinking(body: dict, config: dict | None) -> dict:
    level = thinking_override(config)
    if not level or _anthropic_chose(body):
        return body
    updated = dict(body)
    if level == "off":
        updated["thinking"] = {"type": "disabled"}
    else:
        output_config = body.get("output_config")
        updated["output_config"] = {**(output_config if isinstance(output_config, dict) else {}),
                                    "effort": level}
    return updated


def apply_responses_thinking(body: dict, config: dict | None) -> dict:
    level = thinking_override(config)
    reasoning = body.get("reasoning")
    if not level or (reasoning is not None and not isinstance(reasoning, dict)) \
            or (reasoning or {}).get("effort") is not None:
        return body
    return {**body, "reasoning": {**(reasoning or {}), "effort": "none" if level == "off" else level}}


def apply_thinking_for_path(body: dict, path: str, config: dict | None) -> dict:
    """The override for a request to `path` on an instance's own port."""
    if path in THINKING_OPENAI_PATHS:
        return apply_openai_thinking(body, config)
    if path in THINKING_ANTHROPIC_PATHS:
        return apply_anthropic_thinking(body, config)
    if path in THINKING_RESPONSES_PATHS and (config or {}).get("engine") == "strata":
        return apply_responses_thinking(body, config)
    return body


def ollama_think_to_openai(ollama_body: dict, openai_body: dict) -> dict:
    """Carry an Ollama request's own `think` over to the translated OpenAI
    body, so the backend honours it and the override treats it as the
    client's choice. `think: true` keeps the model's default level."""
    if "think" not in ollama_body:
        return openai_body
    think = ollama_body.get("think")
    updated = dict(openai_body)
    ctk = dict(_ctk(openai_body))
    if think is False:
        updated["reasoning_effort"] = "none"
        ctk["enable_thinking"] = False
    elif isinstance(think, str) and think.lower() in THINKING_LEVELS:
        updated["reasoning_effort"] = think.lower()
        ctk["reasoning_effort"] = think.lower()
    elif think:
        ctk["enable_thinking"] = True
    else:
        return openai_body
    updated["chat_template_kwargs"] = ctk
    return updated
