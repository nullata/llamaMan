# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Token limit overrides: an optional thinking-budget and response cap for
requests that don't set their own.

Same fill-only contract as the thinking override (#142): a request that names
its own limit keeps it. "Cap" mode is the one exception - an operator ceiling
that can LOWER a request's own limit, never raise it (raising is never wanted:
clients size their context around their own value, and callers rely on caps).

Both values are blank/None by default = inactive = the request passes through
untouched. A set override puts the instance port behind the proxy, like the
sampling and thinking overrides.

Request shapes, per API (verified against llama.cpp master, tools/server):
- OpenAI chat (/v1/chat/completions): response cap writes `max_tokens`;
  the thinking budget writes `reasoning_budget_tokens`. llama.cpp reads
  `reasoning_budget_tokens` and `thinking_budget_tokens` from the body (-1
  falls back to the server's --reasoning-budget), and honours them per
  request from build b9982 (2026-07) - older builds ignore them silently.
  Reasoning tokens count toward max_tokens, so a budget at or above the cap
  would leave an empty answer: the budget is clamped below it.
- Raw completions (/v1/completions, /completion): cap only. llama.cpp's
  native parser takes `n_predict` and falls back to `max_tokens`, and
  `n_predict` wins when both are present - so a present key is clamped in
  place, and when nothing was sent exactly one key is written: `n_predict`
  on the native /completion, `max_tokens` on the OpenAI one. No budget: a
  raw prompt has no chat template to think with.
- Anthropic messages (/v1/messages): `max_tokens` is required, so fill mode
  is a no-op for a compliant client (cap mode clamps it). The budget goes in
  `thinking.budget_tokens` and only when the client already turned thinking
  on - creating the block would turn thinking on by itself. llama.cpp's
  Messages shim defaults that budget to 10000 when thinking is enabled.
- OpenAI Responses (/v1/responses): cap only, on `max_output_tokens`.
- Ollama /api/chat and /api/generate: no mapping needed. api.llamaman's
  _translate_to_openai already turns options.num_predict into max_tokens, so
  the OpenAI chat apply below covers them (and a num_predict of -1/-2, which
  llama.cpp/Ollama mean by "unlimited", counts as the client's own choice in
  fill mode and is replaced by the ceiling in cap mode).

Ordering matters: apply these AFTER core.thinking. Detection of "the client
chose" reads the body the thinking pass left behind, which is safe only
because core/thinking.py never writes a budget or max-tokens key. If that
ever changes, this module must detect the choice from a pre-thinking copy.
"""

TOKEN_LIMIT_KEYS = (
    "thinking_budget_tokens_override",
    "max_tokens_override",
    "token_limit_mode",
)

TOKEN_LIMIT_MODES = ("fill", "cap")   # fill: never touch the request's own value
MIN_TOKEN_LIMIT = 1
MAX_TOKEN_LIMIT = 1_048_576

# llama.cpp's Anthropic shim defaults thinking.budget_tokens to 10000 and
# max_tokens to 4096 when the request omits them (server-chat.cpp). A budget
# at or above the effective max means all thinking and an empty answer, so
# whenever we hold a lever on the request we state the budget ourselves under
# that ceiling. (Anthropic's own API asks for >= 1024, but llama.cpp's shim
# does not enforce it; staying under max is the failure that matters here.)
_ANTHROPIC_SHIM_DEFAULT_BUDGET = 10000
_ANTHROPIC_SHIM_DEFAULT_MAX = 4096

_TOKEN_LIMITS_CHAT_PATHS = frozenset({"/v1/chat/completions", "/chat/completions"})
_TOKEN_LIMITS_COMPLETIONS_PATHS = frozenset({"/v1/completions"})
_TOKEN_LIMITS_NATIVE_PATHS = frozenset({"/completion"})
_TOKEN_LIMITS_ANTHROPIC_PATHS = frozenset({"/v1/messages"})
_TOKEN_LIMITS_RESPONSES_PATHS = frozenset({"/v1/responses"})
TOKEN_LIMITS_PATHS = (
    _TOKEN_LIMITS_CHAT_PATHS
    | _TOKEN_LIMITS_COMPLETIONS_PATHS
    | _TOKEN_LIMITS_NATIVE_PATHS
    | _TOKEN_LIMITS_ANTHROPIC_PATHS
    | _TOKEN_LIMITS_RESPONSES_PATHS
)

# Every body key that can carry a response cap on an OpenAI-shaped request.
# llama.cpp answers to n_predict and max_tokens on both completions routes
# (n_predict wins); max_completion_tokens is what newer OpenAI clients send,
# and llama.cpp builds differ on reading it - a present value counts as the
# client's choice either way, so we clamp it in place rather than add a key
# the client didn't ask for.
_MAX_KEYS = ("max_tokens", "max_completion_tokens", "n_predict")
_RESPONSES_MAX_KEYS = ("max_output_tokens",)
_BUDGET_KEYS = ("reasoning_budget_tokens", "thinking_budget_tokens")


def parse_token_limits_config(body: dict) -> tuple[dict, str | None]:
    """Parse the three keys. Always returns all three, so a preset re-apply
    can clear an override (the live merge only copies keys that are present).
    """
    budget, err = _parse_limit(body, "thinking_budget_tokens_override")
    if err:
        return {}, err
    cap, err = _parse_limit(body, "max_tokens_override")
    if err:
        return {}, err
    mode = body.get("token_limit_mode", "fill")
    mode = mode.strip().lower() if isinstance(mode, str) else mode
    if mode in (None, ""):
        mode = "fill"
    if mode not in TOKEN_LIMIT_MODES:
        return {}, "token_limit_mode must be one of: fill, cap"
    return {
        "thinking_budget_tokens_override": budget,
        "max_tokens_override": cap,
        "token_limit_mode": mode,
    }, None


def _parse_limit(body: dict, field: str) -> tuple[int | None, str | None]:
    raw = body.get(field)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, None
    if isinstance(raw, bool):
        return None, f"{field} must be a whole number of tokens"
    if isinstance(raw, str):
        try:
            raw = float(raw.strip())
        except ValueError:
            return None, f"{field} must be a whole number of tokens"
    if isinstance(raw, float):
        if not raw.is_integer():
            return None, f"{field} must be a whole number of tokens"
        raw = int(raw)
    if not isinstance(raw, int):
        return None, f"{field} must be a whole number of tokens"
    if raw == 0:
        return None, (f"{field} must be >= {MIN_TOKEN_LIMIT} - to disable thinking "
                      f"use Thinking = off, and to send no cap leave it blank")
    if raw < MIN_TOKEN_LIMIT or raw > MAX_TOKEN_LIMIT:
        return None, (f"{field} must be between {MIN_TOKEN_LIMIT} and "
                      f"{MAX_TOKEN_LIMIT:,} (negative and zero mean 'unlimited' to "
                      f"llama.cpp, so they are not accepted here)")
    return raw, None


def token_limit_mode(config: dict | None) -> str:
    mode = (config or {}).get("token_limit_mode")
    return mode if mode in TOKEN_LIMIT_MODES else "fill"


def token_limits(config: dict | None) -> tuple[int | None, int | None, str]:
    """(thinking budget, response cap, mode) - None means that limit is off."""
    cfg = config or {}
    budget = cfg.get("thinking_budget_tokens_override")
    cap = cfg.get("max_tokens_override")
    budget = budget if isinstance(budget, int) and budget >= MIN_TOKEN_LIMIT else None
    cap = cap if isinstance(cap, int) and cap >= MIN_TOKEN_LIMIT else None
    return budget, cap, token_limit_mode(cfg)


def token_limits_active(config: dict | None) -> bool:
    """Whether either limit is set - a set limit needs the instance port
    behind the proxy, exactly like the thinking/sampling overrides."""
    budget, cap, _ = token_limits(config)
    return budget is not None or cap is not None


def apply_token_limits_for_path(body: dict, path: str, config: dict | None) -> dict:
    """The overrides for a request to `path` on an instance's own port."""
    if path in _TOKEN_LIMITS_CHAT_PATHS:
        return apply_openai_chat_token_limits(body, config)
    if path in _TOKEN_LIMITS_RESPONSES_PATHS:
        return apply_responses_token_limits(body, config)
    if path in _TOKEN_LIMITS_ANTHROPIC_PATHS:
        return apply_anthropic_token_limits(body, config)
    if path in _TOKEN_LIMITS_COMPLETIONS_PATHS:
        return apply_completions_token_limits(body, config, write_key="max_tokens")
    if path in _TOKEN_LIMITS_NATIVE_PATHS:
        return apply_completions_token_limits(body, config, write_key="n_predict")
    return body


def apply_openai_chat_token_limits(body: dict, config: dict | None) -> dict:
    """Both cap and budget, on an OpenAI-shaped chat request body. Used by the
    proxy and by the Ollama + OpenAI model APIs after their translation."""
    budget, cap, mode = token_limits(config)
    if budget is None and cap is None:
        return body
    updated = dict(body)
    max_touched = _set_max(updated, cap, mode, _MAX_KEYS, "max_tokens")
    if _chat_thinking_off(updated):
        return _same(body, updated)
    if budget is not None or max_touched:
        # Even with no budget override, a cap that lowered max_tokens has to
        # keep a budget the CLIENT sent valid under the new ceiling.
        _set_budget(updated, budget, mode, _MAX_KEYS, max_touched)
    return _same(body, updated)


def apply_completions_token_limits(body: dict, config: dict | None,
                                   write_key: str = "max_tokens") -> dict:
    """Cap only: a raw prompt has no chat template, so there is no thinking to
    budget. `write_key` is n_predict on llama.cpp's native /completion and
    max_tokens on the OpenAI-shaped /v1/completions."""
    _, cap, mode = token_limits(config)
    if cap is None:
        return body
    updated = dict(body)
    _set_max(updated, cap, mode, _MAX_KEYS, write_key)
    return _same(body, updated)


def apply_responses_token_limits(body: dict, config: dict | None) -> dict:
    """Cap only, on the OpenAI Responses shape (max_output_tokens)."""
    _, cap, mode = token_limits(config)
    if cap is None:
        return body
    updated = dict(body)
    _set_max(updated, cap, mode, _RESPONSES_MAX_KEYS, "max_output_tokens")
    return _same(body, updated)


def apply_anthropic_token_limits(body: dict, config: dict | None) -> dict:
    """Cap on max_tokens (required by the API, so fill mode is a no-op for a
    well-formed client) plus the thinking budget in thinking.budget_tokens."""
    budget, cap, mode = token_limits(config)
    if budget is None and cap is None:
        return body
    updated = dict(body)
    max_touched = _set_max(updated, cap, mode, _MAX_KEYS, "max_tokens")
    if budget is None and not max_touched:
        return _same(body, updated)

    thinking = updated.get("thinking")
    # Only a client that already turned thinking on gets a budget: creating the
    # block ourselves would switch thinking on. Any other type (disabled,
    # adaptive, ...) is left as the client asked.
    if not isinstance(thinking, dict) or str(thinking.get("type", "")).lower() != "enabled":
        return _same(body, updated)

    limit = _effective_max(updated, _MAX_KEYS)
    if "budget_tokens" in thinking:
        existing = thinking.get("budget_tokens")
        if not _num(existing) or existing <= 0:
            return _same(body, updated)   # odd value, but it is the client's
        want = min(existing, budget) if (mode == "cap" and budget is not None) else existing
        if max_touched and limit is not None:
            want = min(want, limit - 1)
        if want != existing and want >= MIN_TOKEN_LIMIT:
            updated["thinking"] = {**thinking, "budget_tokens": want}
        return _same(body, updated)

    # The client enabled thinking but sent no budget: llama.cpp's shim defaults
    # it to 10000, which at a ceiling of our choosing means all thinking and an
    # empty answer. Whenever we hold a lever on this request (a budget
    # override, or a cap that moved max - the early return above proves at
    # least one), state the budget ourselves under the effective max.
    if limit is None:
        limit = _ANTHROPIC_SHIM_DEFAULT_MAX      # the shim's max_tokens default
    want = limit - 1
    if budget is not None and budget < want:
        want = budget
    if want >= MIN_TOKEN_LIMIT:
        updated["thinking"] = {**thinking, "budget_tokens": want}
    return _same(body, updated)


def _same(original: dict, updated: dict) -> dict:
    """Hand back the original object when nothing changed, so callers can tell
    an untouched request from a rewritten one (and tests can assert identity)."""
    return original if updated == original else updated


def _num(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _set_max(body: dict, cap: int | None, mode: str, keys: tuple[str, ...],
             write_key: str) -> bool:
    """Cap the response tokens. Returns True if this pass set or lowered one
    of the keys (the budget then has to stay under the new ceiling).

    Every key the client sent is clamped where it is: llama.cpp picks the
    winner between n_predict and max_tokens itself, so adding a second key
    would just be ignored. A present value <= 0 means 'unlimited' to
    llama.cpp/Ollama (num_predict -1/-2), so cap mode replaces it - a ceiling
    that silently does nothing is worse than one that bites."""
    if cap is None:
        return False
    touched = False
    for key in keys:
        if not _num(body.get(key)):
            continue
        value = body[key]
        if value <= 0:
            if mode == "cap":
                body[key] = cap
                touched = True
            continue
        if mode == "cap" and value > cap:
            body[key] = cap
            touched = True
    if not any(_num(body.get(key)) for key in keys):
        body[write_key] = cap
        touched = True
    return touched


def _effective_max(body: dict, keys: tuple[str, ...]) -> int | None:
    values = [body[key] for key in keys if _num(body.get(key)) and body[key] > 0]
    return min(values) if values else None


def _chat_thinking_off(body: dict) -> bool:
    """Effective thinking is off - then a budget is pointless (and on llama.cpp
    a 0 budget is itself the way to say 'no thinking')."""
    effort = body.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip().lower() == "none":
        return True
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str) \
            and reasoning["effort"].strip().lower() == "none":
        return True
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False:
        return True
    return any(_num(body.get(key)) and body[key] == 0 for key in _BUDGET_KEYS)


def _set_budget(body: dict, budget: int | None, mode: str, max_keys: tuple[str, ...],
                max_touched: bool) -> None:
    """The thinking budget. llama.cpp reads both reasoning_budget_tokens and
    thinking_budget_tokens from the body, so a client's own key is clamped in
    place instead of adding the alias next to it, and nothing is injected when
    thinking is off. A budget at or above the response cap leaves no room for
    an answer, so it is always kept under it."""
    limit = _effective_max(body, max_keys)
    present = [key for key in _BUDGET_KEYS if _num(body.get(key))]
    if present:
        for key in present:
            value = body[key]
            if value == 0:
                continue                      # 'no thinking': the client's own answer
            want = min(value, budget) if (mode == "cap" and budget is not None) else value
            if value < 0:                     # -1: unlimited, llama.cpp's sentinel
                if mode != "cap" or budget is None:
                    continue
                want = budget
            if max_touched and limit is not None:
                want = min(want, limit - 1)
            if want != value and want >= MIN_TOKEN_LIMIT:
                body[key] = want
        return
    if budget is None:
        return
    want = min(budget, limit - 1) if limit is not None else budget
    if want >= MIN_TOKEN_LIMIT:
        body["reasoning_budget_tokens"] = want
