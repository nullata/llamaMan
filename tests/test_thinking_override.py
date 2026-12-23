"""Thinking override (#142): a per-instance thinking level that fills in for
requests that don't choose one, and never replaces a request's own choice."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.instances as instances_api
import api.llamaman as llamaman_api
import api.presets as presets_api
import proxy
from core.engines import ENGINES
from core.state import instances, instances_lock
from core.thinking import (
    apply_anthropic_thinking, apply_openai_thinking, apply_thinking_for_path, carry_thinking,
    ollama_think_to_openai, parse_thinking_config, thinking_override,
)

OFF = {"thinking_override": "off"}
HIGH = {"thinking_override": "high"}
CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class ParseTests(unittest.TestCase):

    def test_values(self):
        for value in ("", "off", "low", "medium", "high"):
            self.assertEqual(parse_thinking_config({"thinking_override": value}),
                             ({"thinking_override": value}, None))
        self.assertEqual(parse_thinking_config({}), ({"thinking_override": ""}, None))
        self.assertEqual(parse_thinking_config({"thinking_override": " OFF "})[0],
                         {"thinking_override": "off"})

    def test_rejects_unknown(self):
        for bad in ("none", "max", "xhigh", 3, True):
            self.assertIsNotNone(parse_thinking_config({"thinking_override": bad})[1])


class OwnLevelsTests(unittest.TestCase):
    """A model with levels of its own (Qwen4-35B-A3B on Strata, #176)."""

    LEVELS = ("low", "high", "xhigh")

    def parse(self, **body):
        config, err = parse_thinking_config(body, self.LEVELS)
        return err or config["thinking_override"]

    def test_values(self):
        for value in ("", "off", "low", "high", "xhigh"):
            self.assertEqual(self.parse(thinking_override=value), value)
        self.assertEqual(self.parse(thinking_override="medium"), "high")     # what Strata runs it as
        self.assertIn("off, low, high, xhigh", self.parse(thinking_override="max"))

    def test_an_old_thinking_effort_becomes_the_override(self):
        self.assertEqual(self.parse(strata_effort="XHigh"), "xhigh")
        self.assertEqual(self.parse(strata_effort="off", thinking_override=""), "off")
        self.assertEqual(self.parse(strata_effort="low", thinking_override="high"), "high")
        self.assertIn("strata_effort", self.parse(strata_effort="lots"))
        # any other model never had one
        self.assertEqual(parse_thinking_config({"strata_effort": "low"}), ({"thinking_override": ""}, None))

    def test_a_saved_thinking_effort_still_applies(self):
        self.assertEqual(thinking_override({"strata_effort": "xhigh", "thinking_override": ""}), "xhigh")
        self.assertEqual(thinking_override({"strata_effort": "low", "thinking_override": "off"}), "off")
        out = apply_openai_thinking(CHAT, {"strata_effort": "xhigh"})
        self.assertEqual(out["reasoning_effort"], "xhigh")

    def test_a_preset_replaces_both(self):
        config = {"strata_effort": "low", "thinking_override": ""}
        carry_thinking(config, {"ctx_size": 1})                              # says nothing about it
        self.assertEqual(thinking_override(config), "low")
        carry_thinking(config, {"strata_effort": "xhigh", "thinking_override": ""})
        self.assertEqual(thinking_override(config), "xhigh")
        carry_thinking(config, {"thinking_override": ""})                    # saved again as pass-through
        self.assertEqual((thinking_override(config), "strata_effort" in config), ("", False))


class ResponsesTests(unittest.TestCase):
    """/v1/responses on a Strata instance: the level goes in `reasoning.effort`."""

    BODY = {"model": "m", "input": "hi"}

    def apply(self, body, level, engine="strata"):
        return apply_thinking_for_path(body, "/v1/responses", {"thinking_override": level, "engine": engine})

    def test_fills_the_gap(self):
        self.assertEqual(self.apply(self.BODY, "high")["reasoning"], {"effort": "high"})
        self.assertEqual(self.apply(self.BODY, "off")["reasoning"], {"effort": "none"})
        self.assertEqual(self.apply({**self.BODY, "reasoning": {"summary": "auto"}}, "low")["reasoning"],
                         {"summary": "auto", "effort": "low"})
        self.assertNotIn("reasoning", self.BODY)

    def test_leaves_a_choice_and_llamacpp_alone(self):
        for body in ({**self.BODY, "reasoning": {"effort": "low"}}, {**self.BODY, "reasoning": "x"}):
            self.assertIs(self.apply(body, "high"), body)
        self.assertIs(self.apply(self.BODY, ""), self.BODY)
        self.assertIs(apply_thinking_for_path(self.BODY, "/v1/responses", HIGH), self.BODY)


class OpenAITests(unittest.TestCase):

    def test_pass_through_changes_nothing(self):
        self.assertIs(apply_openai_thinking(CHAT, {}), CHAT)
        self.assertIs(apply_openai_thinking(CHAT, {"thinking_override": ""}), CHAT)

    def test_off(self):
        out = apply_openai_thinking(CHAT, OFF)
        self.assertEqual(out["reasoning_effort"], "none")
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", CHAT)   # the request itself isn't mutated

    def test_level_keeps_other_template_kwargs(self):
        out = apply_openai_thinking({**CHAT, "chat_template_kwargs": {"foo": 1}}, HIGH)
        self.assertEqual(out["reasoning_effort"], "high")
        self.assertEqual(out["chat_template_kwargs"], {"foo": 1, "reasoning_effort": "high"})

    def test_the_requests_own_choice_wins(self):
        for own in ({"reasoning_effort": "low"},
                    {"reasoning": {"effort": "low"}},
                    {"chat_template_kwargs": {"enable_thinking": True}},
                    {"chat_template_kwargs": {"enable_thinking": False}},
                    {"chat_template_kwargs": {"reasoning_effort": "low"}},
                    {"reasoning_budget_tokens": 2048}):
            body = {**CHAT, **own}
            self.assertIs(apply_openai_thinking(body, OFF), body, own)


class AnthropicTests(unittest.TestCase):

    def test_off_and_level(self):
        self.assertEqual(apply_anthropic_thinking(CHAT, OFF)["thinking"], {"type": "disabled"})
        out = apply_anthropic_thinking({**CHAT, "output_config": {"format": "x"}}, HIGH)
        self.assertEqual(out["output_config"], {"format": "x", "effort": "high"})

    def test_the_requests_own_choice_wins(self):
        for own in ({"thinking": {"type": "enabled", "budget_tokens": 4096}},
                    {"output_config": {"effort": "low"}}):
            body = {**CHAT, **own}
            self.assertIs(apply_anthropic_thinking(body, OFF), body, own)


class OllamaThinkTests(unittest.TestCase):

    def test_think_is_carried_over_and_counts_as_the_clients_choice(self):
        off = ollama_think_to_openai({"think": False}, dict(CHAT))
        self.assertEqual(off["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIs(apply_openai_thinking(off, HIGH), off)

        on = ollama_think_to_openai({"think": True}, dict(CHAT))
        self.assertEqual(on["chat_template_kwargs"], {"enable_thinking": True})
        self.assertIs(apply_openai_thinking(on, OFF), on)

        level = ollama_think_to_openai({"think": "low"}, dict(CHAT))
        self.assertEqual(level["reasoning_effort"], "low")

    def test_no_think_leaves_it_to_the_override(self):
        body = dict(CHAT)
        self.assertIs(ollama_think_to_openai({}, body), body)


class ProxyPortTests(unittest.TestCase):
    """The instance's own port: chat and Anthropic messages are rewritten,
    raw-prompt completions and other paths are not."""

    def rewrite(self, path, body, config):
        out = proxy._apply_proxy_sampling_request_overrides(json.dumps(body).encode(), path, config)
        return json.loads(out)

    def test_chat_and_messages(self):
        self.assertEqual(self.rewrite("/v1/chat/completions", CHAT, OFF)["reasoning_effort"], "none")
        self.assertEqual(self.rewrite("/v1/messages", CHAT, OFF)["thinking"], {"type": "disabled"})

    def test_other_paths_untouched(self):
        for path in ("/v1/completions", "/completion", "/v1/embeddings"):
            self.assertEqual(self.rewrite(path, CHAT, OFF), CHAT, path)

    def test_works_alongside_the_sampling_override(self):
        config = {**OFF, "proxy_sampling_override_enabled": True, "proxy_sampling_temperature": 0.3}
        out = self.rewrite("/v1/chat/completions", CHAT, config)
        self.assertEqual(out["temperature"], 0.3)
        self.assertEqual(out["reasoning_effort"], "none")
        # /v1/messages gets the override too, on Anthropic's fields only (#201).
        messages = self.rewrite("/v1/messages", CHAT, config)
        self.assertEqual(messages["temperature"], 0.3)
        self.assertNotIn("presence_penalty", messages)


class _InstancesCase(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            self._saved = dict(instances)
            instances.clear()

    def tearDown(self):
        with instances_lock:
            instances.clear()
            instances.update(self._saved)


class LaunchAndPresetTests(_InstancesCase):

    @patch("api.instances.save_state")
    @patch("api.instances.start_idle_proxy")
    @patch("api.instances._run_container")
    @patch("api.instances.find_available_port", return_value=9001)
    @patch("api.instances.is_port_available", return_value=True)
    def test_an_override_puts_the_port_behind_the_proxy(self, _avail, _find, run, start_proxy, _save):
        run.return_value = (Mock(id="cid"), None)
        inst, err = instances_api.launch_instance(
            model_path="/models/chat.gguf", port=8000, ctx_size=4096, thinking_override="off")
        self.assertIsNone(err)
        self.assertEqual(inst["config"]["thinking_override"], "off")
        start_proxy.assert_called_once_with(inst["id"], 8000, 9001)

    def test_relaunch_kwargs_carry_it(self):
        kwargs = instances_api.launch_kwargs_from_config({"thinking_override": "low"}, "/models/chat.gguf")
        self.assertEqual(kwargs["thinking_override"], "low")

    def test_preset_saves_it_and_applies_it_live(self):
        app = Flask(__name__)
        app.register_blueprint(presets_api.bp)
        storage = Mock()
        storage.get_preset.return_value = {}
        with instances_lock:
            instances["i1"] = {"id": "i1", "model_path": "/models/chat.gguf", "status": "healthy",
                               "port": 8000, "config": {}}
        with patch("api.presets.get_storage", return_value=storage), \
             patch("api.presets.save_state"):
            resp = app.test_client().put("/api/presets/models/chat.gguf",
                                         json={"ctx_size": 4096, "thinking_override": "medium"})
            bad = app.test_client().put("/api/presets/models/chat.gguf",
                                        json={"ctx_size": 4096, "thinking_override": "max"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(storage.save_preset.call_args.args[1]["thinking_override"], "medium")
        self.assertEqual(instances["i1"]["config"]["thinking_override"], "medium")
        self.assertEqual(bad.status_code, 400)

    def test_relaunch_kwargs_turn_an_old_effort_into_the_override(self):
        kwargs = instances_api.launch_kwargs_from_config(
            {"engine": "strata", "strata_effort": "xhigh", "strata_kv": "k8v4"}, "/strata/qwen4-35b-a3b-Compact")
        self.assertEqual((kwargs["thinking_override"], kwargs["engine_options"]), ("xhigh", {"strata_kv": "k8v4"}))

    def test_strata_accepts_the_field(self):
        self.assertIn("thinking_override", ENGINES["strata"].launch_fields)


class ModelApiTests(_InstancesCase):

    def _post(self, path, body, config):
        app = Flask(__name__)
        app.register_blueprint(llamaman_api.bp)
        inst = {"id": "inst-1", "port": 8000, "status": "healthy", "config": config}
        with patch("api.llamaman._ensure_model_running", return_value=(inst, None)), \
             patch("api.llamaman.get_gate", return_value=None), \
             patch("api.llamaman._proxy_non_streaming") as forward:
            forward.return_value = {"model": "m", "message": {"role": "assistant", "content": "ok"}, "done": True}
            app.test_client().post(path, json=body)
        return forward.call_args.args[2]

    def test_ollama_chat_applies_the_override(self):
        sent = self._post("/api/chat", {**CHAT, "stream": False}, OFF)
        self.assertEqual(sent["reasoning_effort"], "none")
        self.assertEqual(sent["chat_template_kwargs"]["enable_thinking"], False)

    def test_ollama_think_beats_the_override(self):
        sent = self._post("/api/chat", {**CHAT, "stream": False, "think": True}, OFF)
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": True})
        self.assertNotIn("reasoning_effort", sent)


if __name__ == "__main__":
    unittest.main()
