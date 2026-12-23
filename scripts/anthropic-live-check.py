#!/usr/bin/env python3
# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Check llamaMan's Anthropic Messages API on a live instance, with the
official Anthropic SDK, the way an Anthropic client would use it.

    pip install anthropic
    LLAMAMAN_API_KEY=llm-... python3 scripts/anthropic-live-check.py --model <name>

--base-url defaults to http://localhost:42069; point it at any node of a
cluster to check routing too. --model is a name /v1/models lists; the first
request starts it if it isn't running.

Each check prints PASS, FAIL or INFO. INFO is not a llamaMan failure: the
model didn't call the tool, didn't think, or used all its tokens before
answering; or --model works but the list shows it under another name (as
with Strata's strata/<tag> names). Exit code: 0 when nothing failed, 1 when a
check failed, 2 when the SDK is missing.
"""

import argparse
import os
import sys

try:
    import anthropic
except ImportError:
    anthropic = None

# Room for a model that thinks before it answers.
ROOM = 1024
HELLO = [{"role": "user", "content": "Say hello in five words."}]
WEATHER_ASK = [{"role": "user", "content": "What's the weather in Paris? Use the tool."}]
WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                     "required": ["city"]},
}


class Info(Exception):
    """The model chose differently; not a llamaMan failure."""


def _text(message):
    return "".join(b.text for b in message.content if b.type == "text")


def _answer(message, what="reply"):
    """The message's text; a FAIL when there is none, unless the model used
    every token before writing any (it thinks first): that's INFO."""
    text = _text(message).strip()
    if not text and message.stop_reason == "max_tokens":
        raise Info(f"used all its tokens before any text: {[b.type for b in message.content]}")
    assert text, f"empty {what} (stop={message.stop_reason})"
    return text


def _tool_calls(message):
    calls = [b for b in message.content if b.type == "tool_use"]
    if not calls:
        raise Info(f"the model didn't call the tool (stop={message.stop_reason})")
    call = calls[0]
    assert message.stop_reason == "tool_use", f"stop={message.stop_reason}"
    assert call.name == "get_weather", f"called {call.name!r}"
    assert isinstance(call.input, dict) and call.input, f"input={call.input!r}"
    return call


def check_models(client, model):
    ids = [m.id for m in client.models.list()]
    assert ids, "the list is empty"
    wanted = model if model in ids else ids[0]
    one = client.models.retrieve(wanted)
    assert one.id == wanted and one.type == "model", f"lookup gave {one!r}"
    if model not in ids:
        raise Info(f"{len(ids)} listed and lookup works, but not under {model!r} "
                   "(llamaMan also answers to names the list doesn't show, like Strata's)")
    return f"{len(ids)} listed"


def check_chat(client, model):
    msg = client.messages.create(model=model, max_tokens=ROOM, messages=HELLO)
    assert msg.type == "message" and msg.role == "assistant", f"got {msg.type}/{msg.role}"
    _answer(msg)
    assert msg.usage.input_tokens > 0, "no input_tokens"
    return f"stop={msg.stop_reason}, {msg.usage.input_tokens} in / {msg.usage.output_tokens} out"


def check_stream(client, model):
    ask = [{"role": "user", "content": "Count from 1 to 5."}]
    with client.messages.stream(model=model, max_tokens=ROOM, messages=ask) as stream:
        pieces = list(stream.text_stream)
        final = stream.get_final_message()
    _answer(final, "stream")
    assert "".join(pieces).strip(), f"no text deltas (stop={final.stop_reason})"
    assert final.stop_reason, "no stop_reason"
    return f"{len(pieces)} text deltas, stop={final.stop_reason}"


def check_count_tokens(client, model):
    n = client.messages.count_tokens(model=model, messages=HELLO).input_tokens
    assert n > 0, f"input_tokens={n}"
    return f"input_tokens={n}"


def check_tool_round_trip(client, model):
    first = client.messages.create(model=model, max_tokens=ROOM, tools=[WEATHER], messages=WEATHER_ASK)
    call = _tool_calls(first)
    result = [{"type": "tool_result", "tool_use_id": call.id, "content": "18C, light rain"}]
    follow = WEATHER_ASK + [{"role": "assistant", "content": first.content},
                            {"role": "user", "content": result}]
    answer = client.messages.create(model=model, max_tokens=ROOM, tools=[WEATHER], messages=follow)
    _answer(answer, "answer after the tool result")
    return f"input={call.input}"


def check_tool_stream(client, model):
    with client.messages.stream(model=model, max_tokens=ROOM, tools=[WEATHER],
                                messages=WEATHER_ASK) as stream:
        final = stream.get_final_message()
    return f"input={_tool_calls(final).input}"


def check_thinking(client, model):
    ask = [{"role": "user", "content": "Is 391 prime? Answer briefly."}]
    with client.messages.stream(model=model, max_tokens=4096, messages=ask,
                                thinking={"type": "enabled", "budget_tokens": 2048}) as stream:
        final = stream.get_final_message()
    kinds = [b.type for b in final.content]
    if not _text(final).strip() and final.stop_reason == "max_tokens":
        raise Info(f"ran out of tokens before answering: {kinds}")
    assert _text(final).strip(), f"no answer: {kinds}, stop={final.stop_reason}"
    if "thinking" not in kinds:
        raise Info(f"no thinking block (the model or its preset may not think): {kinds}")
    return f"blocks={kinds}"


def check_unknown_model(client, _model):
    try:
        client.messages.create(model="llamaman-live-check-no-such-model", max_tokens=8, messages=HELLO)
    except anthropic.NotFoundError as e:
        return e.message
    raise AssertionError("no error raised")


def check_wrong_key(base_url):
    client = anthropic.Anthropic(base_url=base_url, api_key="llm-not-a-real-key", max_retries=0)
    try:
        client.models.list()
    except anthropic.AuthenticationError as e:
        return e.message
    raise Info("a wrong key was accepted: require_auth is off")


def run(base_url, model, key, on_result=None):
    """Run every check; returns [(status, name, detail)] in order."""
    key = key or "none"
    by_x_api_key = anthropic.Anthropic(base_url=base_url, api_key=key, max_retries=0)
    by_bearer = anthropic.Anthropic(base_url=base_url, auth_token=key, max_retries=0)
    checks = [
        ("models list and lookup", lambda: check_models(by_x_api_key, model)),
        ("chat, key in x-api-key", lambda: check_chat(by_x_api_key, model)),
        ("chat, key as Bearer", lambda: check_chat(by_bearer, model)),
        ("streamed chat", lambda: check_stream(by_x_api_key, model)),
        ("count_tokens", lambda: check_count_tokens(by_x_api_key, model)),
        ("tool call round trip", lambda: check_tool_round_trip(by_x_api_key, model)),
        ("tool call streamed", lambda: check_tool_stream(by_x_api_key, model)),
        ("thinking", lambda: check_thinking(by_x_api_key, model)),
        ("unknown model is a 404", lambda: check_unknown_model(by_x_api_key, model)),
        ("wrong key is a 401", lambda: check_wrong_key(base_url)),
    ]
    results = []
    for name, check in checks:
        try:
            row = ("PASS", name, check())
        except Info as e:
            row = ("INFO", name, str(e))
        except AssertionError as e:
            row = ("FAIL", name, str(e))
        except anthropic.APIStatusError as e:
            row = ("FAIL", name, f"{e.status_code} {type(e).__name__}: {e.message}")
        except Exception as e:  # noqa: BLE001 - a check reports whatever went wrong
            row = ("FAIL", name, f"{type(e).__name__}: {e}")
        results.append(row)
        if on_result:
            on_result(row)
    return results


def _print_row(row):
    status, name, detail = row
    print(f"{status:<4}  {name}" + (f" - {detail}" if detail else ""), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:42069")
    parser.add_argument("--model", required=True, help="a model name /v1/models lists")
    parser.add_argument("--key", default=os.environ.get("LLAMAMAN_API_KEY", ""),
                        help="API key (default: $LLAMAMAN_API_KEY)")
    args = parser.parse_args(argv)
    if anthropic is None:
        print("The Anthropic SDK is needed: pip install anthropic", file=sys.stderr)
        return 2

    print(f"anthropic {anthropic.__version__} -> {args.base_url}, model {args.model}\n", flush=True)
    results = run(args.base_url, args.model, args.key, on_result=_print_row)
    counts = {s: sum(1 for r in results if r[0] == s) for s in ("PASS", "FAIL", "INFO")}
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['INFO']} info")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
