# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A toggle per sampling field under Proxy-Side Sampling Overrides (#232).

With the overrides on, only the fields switched on in proxy_sampling_fields
replace the client's values; the client's own values pass through for the
rest. Min P and Frequency Penalty join the five fields of before. A config
or preset saved without the list keeps those five switched on, so it behaves
as it did. The list and the new fields go everywhere the old fields go:
presets, launches, restarts, running instances, a container adopted at
startup, a cluster's share-queue group and Strata's launch fields.
"""

import inspect
import json
import os
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))

import api.instances as instances_api
import api.presets as presets_api
import proxy
from core.proxy_sampling import (
    PROXY_SAMPLING_OVERRIDE_KEYS,
    apply_anthropic_sampling_overrides,
    apply_proxy_sampling_overrides,
    parse_proxy_sampling_config,
)
from core.state import instances, instances_lock

BEFORE = ["temperature", "top_k", "top_p", "presence_penalty", "repeat_penalty"]
NEW_KEYS = ("proxy_sampling_min_p", "proxy_sampling_frequency_penalty", "proxy_sampling_fields")

CONFIG = {
    "proxy_sampling_override_enabled": True,
    "proxy_sampling_temperature": 0.5,
    "proxy_sampling_top_k": 20,
    "proxy_sampling_top_p": 0.9,
    "proxy_sampling_min_p": 0.1,
    "proxy_sampling_presence_penalty": 1.0,
    "proxy_sampling_frequency_penalty": 0.4,
    "proxy_sampling_repeat_penalty": 1.1,
}

CLIENT = {"model": "m", "temperature": 1.2, "top_k": 99, "top_p": 0.2, "min_p": 0.3,
          "presence_penalty": 1.5, "frequency_penalty": -0.5, "repeat_penalty": 1.3}


def _on(*fields):
    return {**CONFIG, "proxy_sampling_fields": list(fields)}


def _sent(path, config, body=None):
    raw = json.dumps(body if body is not None else {"model": "m"}).encode()
    return json.loads(proxy._apply_proxy_sampling_request_overrides(raw, path, config))


class ParseTests(unittest.TestCase):

    def test_the_list_and_the_two_new_fields_are_kept(self):
        cfg, err = parse_proxy_sampling_config({
            "proxy_sampling_override_enabled": True,
            "proxy_sampling_fields": ["min_p", "temperature", "frequency_penalty"],
            "proxy_sampling_min_p": 0.1,
            "proxy_sampling_frequency_penalty": 0.5,
        })
        self.assertIsNone(err)
        # In the fields' own order, whatever order they came in.
        self.assertEqual(cfg["proxy_sampling_fields"], ["temperature", "min_p", "frequency_penalty"])
        self.assertEqual((cfg["proxy_sampling_min_p"], cfg["proxy_sampling_frequency_penalty"]), (0.1, 0.5))

    def test_without_a_list_the_five_fields_of_before_are_on(self):
        cfg, err = parse_proxy_sampling_config({"proxy_sampling_override_enabled": True})
        self.assertIsNone(err)
        self.assertEqual(cfg["proxy_sampling_fields"], BEFORE)
        self.assertEqual((cfg["proxy_sampling_min_p"], cfg["proxy_sampling_frequency_penalty"]), (0.05, 0.0))

    def test_an_empty_list_is_kept(self):
        cfg, err = parse_proxy_sampling_config({"proxy_sampling_fields": []})
        self.assertIsNone(err)
        self.assertEqual(cfg["proxy_sampling_fields"], [])

    def test_min_p_outside_0_to_1_is_refused(self):
        for value in (-0.1, 1.5):
            _, err = parse_proxy_sampling_config({"proxy_sampling_min_p": value})
            self.assertEqual(err, "proxy_sampling_min_p must be >= 0 and <= 1", value)
        _, err = parse_proxy_sampling_config({"proxy_sampling_min_p": "lots"})
        self.assertEqual(err, "proxy_sampling_min_p must be a number")

    def test_frequency_penalty_outside_minus_2_to_2_is_refused(self):
        for value in (-2.5, 2.5):
            _, err = parse_proxy_sampling_config({"proxy_sampling_frequency_penalty": value})
            self.assertEqual(err, "proxy_sampling_frequency_penalty must be >= -2 and <= 2", value)
        _, err = parse_proxy_sampling_config({"proxy_sampling_frequency_penalty": "lots"})
        self.assertEqual(err, "proxy_sampling_frequency_penalty must be a number")

    def test_an_unknown_field_is_refused(self):
        _, err = parse_proxy_sampling_config({"proxy_sampling_fields": ["temperature", "min_k"]})
        self.assertEqual(err, "proxy_sampling_fields has an unknown field 'min_k' (known: temperature, "
                              "top_k, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty)")

    def test_a_list_that_isnt_one_is_refused(self):
        for value in ("temperature", {"temperature": True}, [1]):
            _, err = parse_proxy_sampling_config({"proxy_sampling_fields": value})
            self.assertEqual(err, "proxy_sampling_fields must be a list of field names", value)


class ApplyTests(unittest.TestCase):

    def test_only_the_fields_switched_on_replace_the_clients(self):
        sent = apply_proxy_sampling_overrides(CLIENT, _on("temperature", "min_p"))
        self.assertEqual(sent, {**CLIENT, "temperature": 0.5, "min_p": 0.1})

    def test_min_p_and_frequency_penalty_reach_the_chat_and_completion_routes(self):
        for path in ("/v1/chat/completions", "/v1/completions", "/completion", "/chat/completions"):
            sent = _sent(path, _on("min_p", "frequency_penalty"))
            self.assertEqual(sent, {"model": "m", "min_p": 0.1, "frequency_penalty": 0.4}, path)

    def test_a_config_from_before_the_list_forces_the_five_fields(self):
        before = {k: v for k, v in CONFIG.items()
                  if k not in ("proxy_sampling_min_p", "proxy_sampling_frequency_penalty")}
        sent = apply_proxy_sampling_overrides(CLIENT, before)
        self.assertEqual(sent, {**CLIENT, "temperature": 0.5, "top_k": 20, "top_p": 0.9,
                                "presence_penalty": 1.0, "repeat_penalty": 1.1})

    def test_repeat_penalty_0_is_still_not_sent(self):
        config = {**_on("repeat_penalty"), "proxy_sampling_repeat_penalty": 0.0}
        self.assertEqual(apply_proxy_sampling_overrides({"model": "m"}, config), {"model": "m"})
        self.assertEqual(apply_proxy_sampling_overrides(CLIENT, config)["repeat_penalty"], 1.3)

    def test_an_empty_list_leaves_the_clients_values(self):
        self.assertEqual(apply_proxy_sampling_overrides(CLIENT, _on()), CLIENT)

    def test_the_messages_api_gets_only_its_fields_among_those_on(self):
        config = _on("temperature", "min_p", "frequency_penalty")
        self.assertEqual(apply_anthropic_sampling_overrides({"model": "m", "top_p": 0.2}, config),
                         {"model": "m", "temperature": 0.5, "top_p": 0.2})
        self.assertEqual(_sent("/v1/messages", config), {"model": "m", "temperature": 0.5})

    def test_the_messages_api_from_before_the_list_gets_its_three(self):
        self.assertEqual(apply_anthropic_sampling_overrides({"model": "m"}, CONFIG),
                         {"model": "m", "temperature": 0.5, "top_k": 20, "top_p": 0.9})

    def test_off_leaves_the_body_alone(self):
        config = {**_on("temperature"), "proxy_sampling_override_enabled": False}
        self.assertIs(apply_proxy_sampling_overrides(CLIENT, config), CLIENT)
        self.assertIs(apply_anthropic_sampling_overrides(CLIENT, config), CLIENT)


class _Instances(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            self._saved = {k: dict(v) for k, v in instances.items()}
            instances.clear()

    def tearDown(self):
        with instances_lock:
            instances.clear()
            instances.update(self._saved)


class PlumbingTests(_Instances):

    def test_every_key_is_listed_so_a_cluster_group_shares_it(self):
        import api.cluster as cluster_api
        for key in NEW_KEYS:
            self.assertIn(key, PROXY_SAMPLING_OVERRIDE_KEYS)
            self.assertIn(key, cluster_api._GROUP_SAMPLING_KEYS)

    def test_a_launch_takes_every_key_parsing_gives(self):
        # The launch endpoint passes the parsed config as launch_instance()'s
        # keyword arguments.
        cfg, _ = parse_proxy_sampling_config({})
        params = inspect.signature(instances_api.launch_instance).parameters
        self.assertEqual([k for k in cfg if k not in params], [])

    @patch("api.instances.save_state")
    @patch("api.instances.start_idle_proxy")
    @patch("api.instances._run_container")
    @patch("api.instances.find_available_port", return_value=9001)
    @patch("api.instances.is_port_available", return_value=True)
    def test_a_launch_records_them(self, _avail, _find, run, _proxy, _save):
        run.return_value = (Mock(id="cid"), None)
        inst, err = instances_api.launch_instance(
            model_path="/models/chat.gguf", port=8000, ctx_size=4096,
            proxy_sampling_override_enabled=True, proxy_sampling_fields=["min_p"],
            proxy_sampling_min_p=0.2, proxy_sampling_frequency_penalty=0.3)
        self.assertIsNone(err)
        self.assertEqual({k: inst["config"][k] for k in NEW_KEYS},
                         {"proxy_sampling_min_p": 0.2, "proxy_sampling_frequency_penalty": 0.3,
                          "proxy_sampling_fields": ["min_p"]})

    @patch("api.instances.save_state")
    @patch("api.instances.start_idle_proxy")
    @patch("api.instances._run_container")
    @patch("api.instances.find_available_port", return_value=9001)
    @patch("api.instances.is_port_available", return_value=True)
    def test_a_launch_without_the_list_keeps_the_five(self, _avail, _find, run, _proxy, _save):
        run.return_value = (Mock(id="cid"), None)
        inst, err = instances_api.launch_instance(
            model_path="/models/chat.gguf", port=8000, ctx_size=4096, proxy_sampling_override_enabled=True)
        self.assertIsNone(err)
        self.assertEqual(inst["config"]["proxy_sampling_fields"], BEFORE)

    def test_a_restart_carries_them(self):
        kwargs = instances_api.launch_kwargs_from_config(_on("top_p", "min_p"), "/models/chat.gguf")
        self.assertEqual((kwargs["proxy_sampling_fields"], kwargs["proxy_sampling_min_p"],
                          kwargs["proxy_sampling_frequency_penalty"]), (["top_p", "min_p"], 0.1, 0.4))

    def test_a_restart_of_a_config_from_before_keeps_the_five(self):
        kwargs = instances_api.launch_kwargs_from_config({"proxy_sampling_override_enabled": True},
                                                         "/models/chat.gguf")
        self.assertEqual(kwargs["proxy_sampling_fields"], BEFORE)

    def test_a_restart_takes_them_from_the_preset(self):
        storage = Mock()
        storage.get_preset.return_value = _on("min_p")
        with patch("storage.get_storage", return_value=storage):
            merged = instances_api._merge_preset_into_config("/models/chat.gguf", {"ctx_size": 4096})
        self.assertEqual({k: merged[k] for k in NEW_KEYS},
                         {"proxy_sampling_min_p": 0.1, "proxy_sampling_frequency_penalty": 0.4,
                          "proxy_sampling_fields": ["min_p"]})

    def test_a_preset_save_keeps_them_and_a_running_instance_takes_them(self):
        app = Flask(__name__)
        app.register_blueprint(presets_api.bp)
        storage = Mock()
        storage.get_preset.return_value = {}
        with instances_lock:
            instances["i1"] = {"id": "i1", "model_path": "/models/chat.gguf", "status": "healthy",
                               "port": 8000, "config": {"proxy_sampling_override_enabled": True}}
        with patch("api.presets.get_storage", return_value=storage), \
             patch("api.presets.save_state"):
            resp = app.test_client().put("/api/presets/models/chat.gguf", json={
                "ctx_size": 4096, "proxy_sampling_override_enabled": True,
                "proxy_sampling_fields": ["frequency_penalty"], "proxy_sampling_min_p": 0.2,
                "proxy_sampling_frequency_penalty": -0.6})
            bad = app.test_client().put("/api/presets/models/chat.gguf", json={
                "ctx_size": 4096, "proxy_sampling_fields": ["min_k"]})
        self.assertEqual(resp.status_code, 200, resp.get_json())
        want = {"proxy_sampling_min_p": 0.2, "proxy_sampling_frequency_penalty": -0.6,
                "proxy_sampling_fields": ["frequency_penalty"]}
        saved = storage.save_preset.call_args.args[1]
        self.assertEqual({k: saved[k] for k in NEW_KEYS}, want)
        self.assertEqual({k: instances["i1"]["config"][k] for k in NEW_KEYS}, want)
        self.assertEqual(bad.status_code, 400)

    def test_an_adopted_container_takes_them_from_its_preset(self):
        container = Mock()
        container.id = "cid-1"
        container.name = "llamaman-abcd1234"
        container.labels = {
            "llamaman.instance_id": "abcd1234-0000", "llamaman.model_path": "/models/chat.gguf",
            "llamaman.port": "9003", "llamaman.config": json.dumps({"ctx_size": 4096}),
        }
        storage = Mock()
        storage.get_preset.return_value = _on("min_p")
        from core import state
        with patch("core.helpers.list_llama_containers", return_value=[container]), \
             patch("storage.get_storage", return_value=storage), \
             patch("core.state.resolve_llama_endpoint", return_value=("h", 8080)), \
             patch("core.state.start_container_log_relay"), \
             patch("core.state.save_state"):
            self.assertEqual(state.adopt_orphans(), 1)
        config = instances["abcd1234-0000"]["config"]
        self.assertEqual({k: config[k] for k in NEW_KEYS},
                         {"proxy_sampling_min_p": 0.1, "proxy_sampling_frequency_penalty": 0.4,
                          "proxy_sampling_fields": ["min_p"]})
        # The repeat penalty comes from the preset too, like the other four.
        self.assertEqual(config["proxy_sampling_repeat_penalty"], 1.1)

    def test_strata_launches_take_them(self):
        from core.engines.strata import StrataEngine
        for key in NEW_KEYS:
            self.assertIn(key, StrataEngine.launch_fields)


if __name__ == "__main__":
    unittest.main()
