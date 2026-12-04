"""Token limit overrides: optional per-instance thinking-budget and
response-cap values that fill a request's own limits (fill mode, the default)
or clamp them down as an operator ceiling (cap mode). Blank = inactive."""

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
from core.thinking import apply_openai_thinking
from core.token_limits import (
    apply_anthropic_token_limits, apply_completions_token_limits,
    apply_openai_chat_token_limits, apply_token_limits_for_path,
    parse_token_limits_config, token_limits_active,
)

BUDGET4K = {"thinking_budget_tokens_override": 4096}
CAP2K = {"max_tokens_override": 2048}
BOTH = {**BUDGET4K, **CAP2K}
CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class ParseTests(unittest.TestCase):

    def test_blank_is_none_and_inactive(self):
        self.assertEqual(parse_token_limits_config({}),
                         ({"thinking_budget_tokens_override": None,
                           "max_tokens_override": None,
                           "token_limit_mode": "fill"}, None))
        for blank in (None, "", "  "):
            self.assertEqual(parse_token_limits_config(
                {"max_tokens_override": blank})[0]["max_tokens_override"], None)

    def test_numbers_and_numeric_strings(self):
        cfg, err = parse_token_limits_config(
            {"thinking_budget_tokens_override": "2048", "max_tokens_override": 8192,
             "token_limit_mode": " CAP "})
        self.assertIsNone(err)
        self.assertEqual(cfg, {"thinking_budget_tokens_override": 2048,
                               "max_tokens_override": 8192, "token_limit_mode": "cap"})
        self.assertEqual(parse_token_limits_config({"max_tokens_override": 4096.0})[0]
                         ["max_tokens_override"], 4096)

    def test_rejects_junk(self):
        for bad in (0, -1, -2, True, "abc", 12.5, 2_000_000):
            self.assertIsNotNone(parse_token_limits_config({"max_tokens_override": bad})[1], bad)
            self.assertIsNotNone(parse_token_limits_config(
                {"thinking_budget_tokens_override": bad})[1], bad)
        self.assertIsNotNone(parse_token_limits_config({"token_limit_mode": "clamp"})[1])
        # no partial state on error
        self.assertEqual(parse_token_limits_config({"max_tokens_override": 0, "token_limit_mode": "cap"})[0], {})


class ChatFillTests(unittest.TestCase):

    def test_nothing_set_changes_nothing(self):
        self.assertIs(apply_openai_chat_token_limits(CHAT, {}), CHAT)

    def test_fill_adds_only_what_the_request_omits(self):
        # Both limits active, client set nothing: fill writes both.
        out = apply_openai_chat_token_limits(CHAT, BOTH | {"token_limit_mode": "fill"})
        self.assertEqual(out["max_tokens"], 2048)
        self.assertEqual(out["reasoning_budget_tokens"], 2047)   # under the cap

    def test_fill_keeps_the_clients_own_values(self):
        body = {**CHAT, "max_tokens": 999, "reasoning_budget_tokens": 111}
        self.assertIs(apply_openai_chat_token_limits(body, BOTH), body)
        # A client using the other budget alias counts too - clamped in place,
        # never duplicated alongside reasoning_budget_tokens.
        body = {**CHAT, "thinking_budget_tokens": 111}
        self.assertIs(apply_openai_chat_token_limits(body, BUDGET4K), body)

    def test_max_completion_tokens_counts_as_the_clients_choice(self):
        body = {**CHAT, "max_completion_tokens": 999}
        out = apply_openai_chat_token_limits(body, CAP2K)
        self.assertIs(out, body)   # fill: untouched
        # cap never raises: 999 stays under the 2048 ceiling
        out = apply_openai_chat_token_limits(body, {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_completion_tokens"], 999)
        body = {**CHAT, "max_completion_tokens": 9999}
        out = apply_openai_chat_token_limits(body, {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_completion_tokens"], 2048)
        self.assertNotIn("max_tokens", out)   # clamped where it was, not re-added

    def test_budget_stays_under_the_cap(self):
        out = apply_openai_chat_token_limits(
            CHAT, {"thinking_budget_tokens_override": 8000, "max_tokens_override": 2048})
        self.assertEqual(out["max_tokens"], 2048)
        self.assertEqual(out["reasoning_budget_tokens"], 2047)

    def test_thinking_override_off_means_no_budget(self):
        # The real pipeline runs the thinking pass first: it marks thinking
        # off in the body, and the budget pass honours that.
        config = {"thinking_override": "off", **BUDGET4K}
        out = apply_openai_chat_token_limits(apply_openai_thinking(CHAT, config), config)
        self.assertNotIn("reasoning_budget_tokens", out)
        for own in ({"reasoning_effort": "none"},
                    {"chat_template_kwargs": {"enable_thinking": False}},
                    {"reasoning_budget_tokens": 0}):
            body = {**CHAT, **own}
            self.assertIs(apply_openai_chat_token_limits(body, BUDGET4K), body, own)

    def test_cap_mode_lowerers_but_never_raises(self):
        out = apply_openai_chat_token_limits({**CHAT, "max_tokens": 999},
                                             {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_tokens"], 999)          # never raise
        out = apply_openai_chat_token_limits({**CHAT, "max_tokens": 9999},
                                             {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_tokens"], 2048)         # ceiling bites

    def test_cap_mode_replaces_unlimited(self):
        # Ollama num_predict -1/-2 -> max_tokens -1: a ceiling that does
        # nothing is worse than one that bites.
        body = {**CHAT, "max_tokens": -1}
        out = apply_openai_chat_token_limits(body, {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_tokens"], 2048)
        self.assertIs(apply_openai_chat_token_limits(body, CAP2K), body)  # fill: unlimited stays

    def test_cap_reclamps_a_client_budget_above_the_ceiling(self):
        body = {**CHAT, "reasoning_budget_tokens": 8000, "max_tokens": 16000}
        out = apply_openai_chat_token_limits(body, {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_tokens"], 2048)
        self.assertEqual(out["reasoning_budget_tokens"], 2047)


class CompletionsTests(unittest.TestCase):

    def test_openai_completions_writes_max_tokens(self):
        out = apply_completions_token_limits({"model": "m", "prompt": "x"}, CAP2K)
        self.assertEqual(out["max_tokens"], 2048)

    def test_native_completion_writes_n_predict(self):
        out = apply_completions_token_limits({"model": "m", "prompt": "x"},
                                             CAP2K, write_key="n_predict")
        self.assertEqual(out["n_predict"], 2048)
        self.assertNotIn("max_tokens", out)

    def test_present_key_is_clamped_in_place(self):
        # n_predict wins in llama.cpp's parser, so clamp the key that is
        # there, do not add a second one that would be ignored.
        body = {"model": "m", "prompt": "x", "n_predict": 9999}
        out = apply_completions_token_limits(body, {**CAP2K, "token_limit_mode": "cap"},
                                             write_key="n_predict")
        self.assertEqual(out["n_predict"], 2048)
        self.assertNotIn("max_tokens", out)


class AnthropicTests(unittest.TestCase):

    def test_fill_is_a_noop_for_max_tokens(self):
        # max_tokens is required by the API, so a well-formed client always
        # brings its own - fill mode never touches it.
        body = {**CHAT, "max_tokens": 500}
        self.assertIs(apply_anthropic_token_limits(body, CAP2K), body)

    def test_cap_clamps_max_tokens(self):
        body = {**CHAT, "max_tokens": 5000}
        out = apply_anthropic_token_limits(body, {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_tokens"], 2048)

    def test_budget_only_for_enabled_thinking(self):
        # No thinking block: never create one (that would turn thinking on).
        out = apply_anthropic_token_limits({**CHAT, "max_tokens": 9999}, BUDGET4K)
        self.assertNotIn("thinking", out)
        # Explicitly disabled, or any other type: left alone.
        for block in ({"type": "disabled"}, {"type": "adaptive"}):
            body = {**CHAT, "max_tokens": 9999, "thinking": block}
            self.assertIs(apply_anthropic_token_limits(body, BUDGET4K), body, block)
        # Enabled: injected under the thinking key.
        out = apply_anthropic_token_limits(
            {**CHAT, "max_tokens": 9999, "thinking": {"type": "enabled"}}, BUDGET4K)
        self.assertEqual(out["thinking"], {"type": "enabled", "budget_tokens": 4096})

    def test_cap_alone_states_the_budget_under_the_ceiling(self):
        # Thinking enabled without a budget: llama.cpp's shim defaults it to
        # 10000. Cap mode lowering max to 4096 WITHOUT any budget override
        # must write a budget under the new ceiling, or the reply is all
        # thinking and an empty answer.
        body = {**CHAT, "max_tokens": 32000, "thinking": {"type": "enabled"}}
        out = apply_anthropic_token_limits(
            body, {"max_tokens_override": 4096, "token_limit_mode": "cap"})
        self.assertEqual(out["max_tokens"], 4096)
        self.assertEqual(out["thinking"]["budget_tokens"], 4095)

    def test_injected_budget_stays_under_max(self):
        # A tight max (below Anthropic's 1024 preference) still gets a stated
        # budget: llama.cpp's shim does not enforce 1024, and budget >= max is
        # the failure that actually breaks the reply.
        out = apply_anthropic_token_limits(
            {**CHAT, "max_tokens": 1000, "thinking": {"type": "enabled"}}, BUDGET4K)
        self.assertEqual(out["thinking"]["budget_tokens"], 999)

    def test_no_lever_means_no_budget(self):
        # No budget override and cap left max alone: not our problem to fix.
        body = {**CHAT, "max_tokens": 9999, "thinking": {"type": "enabled"}}
        self.assertIs(apply_anthropic_token_limits(body, CAP2K), body)

    def test_cap_reclamps_the_clients_budget(self):
        body = {**CHAT, "max_tokens": 16000, "thinking": {"type": "enabled", "budget_tokens": 8000}}
        out = apply_anthropic_token_limits(
            body, {"max_tokens_override": 4096, "thinking_budget_tokens_override": 6000,
                   "token_limit_mode": "cap"})
        self.assertEqual(out["max_tokens"], 4096)
        self.assertEqual(out["thinking"]["budget_tokens"], 4095)


class ResponsesTests(unittest.TestCase):

    def test_max_output_tokens(self):
        body = {"model": "m", "input": "hi", "max_output_tokens": 9999}
        out = apply_token_limits_for_path(body, "/v1/responses",
                                          {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_output_tokens"], 2048)


class PathDispatchTests(unittest.TestCase):

    def test_paths(self):
        out = apply_token_limits_for_path(CHAT, "/v1/chat/completions", CAP2K)
        self.assertEqual(out["max_tokens"], 2048)
        out = apply_token_limits_for_path({"prompt": "x"}, "/completion", CAP2K)
        self.assertEqual(out["n_predict"], 2048)
        # No thinking budget on a raw prompt: no chat template to think with.
        out = apply_token_limits_for_path({"prompt": "x"}, "/v1/completions", BOTH)
        self.assertNotIn("reasoning_budget_tokens", out)
        # Unknown path untouched.
        self.assertIs(apply_token_limits_for_path(CHAT, "/v1/embeddings", BOTH), CHAT)


class ProxyPortTests(unittest.TestCase):
    """The instance's own port: applied after the thinking pass, alongside the
    sampling override, and only on token-limit paths."""

    def rewrite(self, path, body, config):
        out = proxy._apply_proxy_sampling_request_overrides(json.dumps(body).encode(), path, config)
        return json.loads(out)

    def test_idempotent_double_apply(self):
        # The model API applies overrides and then the instance's proxy could
        # too (it does not - it forwards to the raw server - but a second pass
        # must be harmless all the same).
        for path in ("/v1/chat/completions", "/v1/messages", "/completion"):
            once = self.rewrite(path, CHAT, BOTH | {"token_limit_mode": "cap"})
            twice = self.rewrite(path, once, BOTH | {"token_limit_mode": "cap"})
            self.assertEqual(once, twice, path)

    def test_responses_path_through_the_proxy(self):
        out = self.rewrite("/v1/responses", {"model": "m", "input": "hi"},
                           {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(out["max_output_tokens"], 2048)

    def test_chat_gets_both(self):
        out = self.rewrite("/v1/chat/completions", CHAT, BOTH)
        self.assertEqual(out["max_tokens"], 2048)
        self.assertEqual(out["reasoning_budget_tokens"], 2048 - 1)   # budget clamped under cap

    def test_thinking_off_with_a_budget_override_injects_no_budget(self):
        config = {"thinking_override": "off", "thinking_budget_tokens_override": 4096}
        out = self.rewrite("/v1/chat/completions", CHAT, config)
        self.assertEqual(out["reasoning_effort"], "none")
        self.assertNotIn("reasoning_budget_tokens", out)

    def test_works_alongside_the_sampling_and_thinking_overrides(self):
        config = {**BOTH, "thinking_override": "high",
                  "proxy_sampling_override_enabled": True, "proxy_sampling_temperature": 0.3}
        out = self.rewrite("/v1/chat/completions", CHAT, config)
        self.assertEqual(out["temperature"], 0.3)
        self.assertEqual(out["reasoning_effort"], "high")
        self.assertEqual(out["max_tokens"], 2048)
        self.assertEqual(out["reasoning_budget_tokens"], 2047)

    def test_embedding_path_untouched(self):
        self.assertEqual(self.rewrite("/v1/embeddings", CHAT, BOTH), CHAT)


class LaunchAndPresetTests(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            self._saved = dict(instances)
            instances.clear()

    def tearDown(self):
        with instances_lock:
            instances.clear()
            instances.update(self._saved)

    @patch("api.instances.save_state")
    @patch("api.instances.start_idle_proxy")
    @patch("api.instances._run_container")
    @patch("api.instances.find_available_port", return_value=9001)
    @patch("api.instances.is_port_available", return_value=True)
    def test_a_limit_puts_the_port_behind_the_proxy(self, _avail, _find, run, start_proxy, _save):
        run.return_value = (Mock(id="cid"), None)
        inst, err = instances_api.launch_instance(
            model_path="/models/chat.gguf", port=8000, ctx_size=4096, max_tokens_override=2048)
        self.assertIsNone(err)
        self.assertEqual(inst["config"]["max_tokens_override"], 2048)
        start_proxy.assert_called_once_with(inst["id"], 8000, 9001)

    def test_relaunch_kwargs_carry_them(self):
        cfg = {"thinking_budget_tokens_override": 4096, "max_tokens_override": 8192,
               "token_limit_mode": "cap"}
        kwargs = instances_api.launch_kwargs_from_config(cfg, "/models/chat.gguf")
        self.assertEqual(kwargs["thinking_budget_tokens_override"], 4096)
        self.assertEqual(kwargs["max_tokens_override"], 8192)
        self.assertEqual(kwargs["token_limit_mode"], "cap")

    def test_preset_saves_and_applies_live(self):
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
                                         json={"ctx_size": 4096, "max_tokens_override": 2048,
                                               "token_limit_mode": "cap"})
            bad = app.test_client().put("/api/presets/models/chat.gguf",
                                        json={"ctx_size": 4096, "max_tokens_override": 0})
        self.assertEqual(resp.status_code, 200)
        saved = storage.save_preset.call_args.args[1]
        self.assertEqual(saved["max_tokens_override"], 2048)
        self.assertEqual(saved["token_limit_mode"], "cap")
        self.assertEqual(instances["i1"]["config"]["max_tokens_override"], 2048)
        self.assertEqual(bad.status_code, 400)

    def test_preset_re_save_clears_an_removed_limit(self):
        app = Flask(__name__)
        app.register_blueprint(presets_api.bp)
        storage = Mock()
        storage.get_preset.return_value = {}
        with instances_lock:
            instances["i1"] = {"id": "i1", "model_path": "/models/chat.gguf", "status": "healthy",
                               "port": 8000,
                               "config": {"max_tokens_override": 2048, "token_limit_mode": "cap"}}
        with patch("api.presets.get_storage", return_value=storage), \
             patch("api.presets.save_state"):
            resp = app.test_client().put("/api/presets/models/chat.gguf",
                                         json={"ctx_size": 4096})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(instances["i1"]["config"]["max_tokens_override"], None)

    def test_strata_accepts_the_fields(self):
        for key in ("thinking_budget_tokens_override", "max_tokens_override", "token_limit_mode"):
            self.assertIn(key, ENGINES["strata"].launch_fields)

    def test_active_helper(self):
        self.assertFalse(token_limits_active({}))
        self.assertFalse(token_limits_active({"max_tokens_override": None}))
        self.assertTrue(token_limits_active({"thinking_budget_tokens_override": 1}))


class ModelApiTests(unittest.TestCase):

    def _post(self, path, body, config):
        app = Flask(__name__)
        app.register_blueprint(llamaman_api.bp)
        inst = {"id": "inst-1", "port": 8000, "status": "healthy", "config": config}
        with patch("api.llamaman._ensure_model_running", return_value=(inst, None)), \
             patch("api.llamaman.get_gate", return_value=None), \
             patch("api.llamaman._proxy_non_streaming") as proxy_fwd, \
             patch("api.llamaman.request_local_worker") as worker:
            proxy_fwd.return_value = {"model": "m", "message": {"role": "assistant", "content": "ok"}, "done": True}
            worker.return_value = Mock(status_code=200,
                                       json=lambda: {"model": "m", "choices": [], "done": True})
            app.test_client().post(path, json=body)
        if proxy_fwd.call_args is not None:
            return proxy_fwd.call_args.args[2]
        return worker.call_args.kwargs["json"]

    def test_ollama_chat_applies_both_limits(self):
        sent = self._post("/api/chat", {**CHAT, "stream": False}, BOTH)
        self.assertEqual(sent["max_tokens"], 2048)
        self.assertEqual(sent["reasoning_budget_tokens"], 2047)

    def test_ollama_num_predict_counts_as_the_clients_cap(self):
        sent = self._post("/api/chat", {"model": "m", "messages": CHAT["messages"],
                                        "stream": False, "options": {"num_predict": 300}}, CAP2K)
        self.assertEqual(sent["max_tokens"], 300)

    def test_ollama_num_predict_minus_one_is_capped_in_cap_mode(self):
        body = {"model": "m", "messages": CHAT["messages"], "stream": False,
                "options": {"num_predict": -1}}
        sent = self._post("/api/chat", body, {**CAP2K, "token_limit_mode": "cap"})
        self.assertEqual(sent["max_tokens"], 2048)
        sent = self._post("/api/chat", body, CAP2K)
        self.assertEqual(sent["max_tokens"], -1)   # fill: their "unlimited" stays

    def test_openai_model_api_applies_them(self):
        sent = self._post("/v1/chat/completions", CHAT, BOTH)
        self.assertEqual(sent["max_tokens"], 2048)
        self.assertEqual(sent["reasoning_budget_tokens"], 2047)


if __name__ == "__main__":
    unittest.main()
