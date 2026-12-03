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
- Ollama: the request's own `think` (false, true or a level), translated to
  the OpenAI fields before the override looks at them.
"""

THINKING_OVERRIDE_KEY = "thinking_override"
THINKING_KEYS = (THINKING_OVERRIDE_KEY,)
THINKING_LEVELS = ("low", "medium", "high")
THINKING_VALUES = ("", "off", *THINKING_LEVELS)   # "" = pass through

# Chat routes only: a raw-prompt completion has no chat template to read them.
THINKING_OPENAI_PATHS = frozenset({"/v1/chat/completions", "/chat/completions"})
THINKING_ANTHROPIC_PATHS = frozenset({"/v1/messages"})
THINKING_PATHS = THINKING_OPENAI_PATHS | THINKING_ANTHROPIC_PATHS

_OPENAI_CTK_CHOICES = ("enable_thinking", "reasoning_effort", "thinking")
_OPENAI_BUDGET_KEYS = ("reasoning_budget_tokens", "thinking_budget_tokens")


def parse_thinking_config(body: dict) -> tuple[dict, str | None]:
    value = body.get(THINKING_OVERRIDE_KEY, "")
    value = (value or "").strip().lower() if isinstance(value, str) else value
    if value not in THINKING_VALUES:
        return {}, f"{THINKING_OVERRIDE_KEY} must be one of: off, low, medium, high (or empty to pass through)"
    return {THINKING_OVERRIDE_KEY: value}, None


def thinking_override(config: dict | None) -> str:
    value = (config or {}).get(THINKING_OVERRIDE_KEY) or ""
    return value if value in THINKING_VALUES else ""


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


def apply_thinking_for_path(body: dict, path: str, config: dict | None) -> dict:
    """The override for a request to `path` on an instance's own port."""
    if path in THINKING_OPENAI_PATHS:
        return apply_openai_thinking(body, config)
    if path in THINKING_ANTHROPIC_PATHS:
        return apply_anthropic_thinking(body, config)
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
