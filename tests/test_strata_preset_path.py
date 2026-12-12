# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A Strata instance's settings are the preset of the file it was launched
from, not of its Strata name (#163).

A Strata instance runs under its model id (/strata/qwen-IQ3_S) and records the
GGUF it was launched from as config.engine_source_path. The launch form and
Model settings save the preset under that file. Waking, restarting, live
preset changes and preset reads for running instances must use it too, or an
older preset under the Strata name replaces the current settings."""

import os
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.instances as instances_api
import api.presets as presets_api
from core.helpers import preset_path_for
from core.state import instances, instances_lock

STRATA_ID = "/strata/qwen-IQ3_S"
SOURCE = "/models/strata/iq3_s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
GGUF = "/models/chat/chat.gguf"

PRESETS = {
    # An older preset under the Strata name: no queue group.
    STRATA_ID: {"engine": "strata", "share_queue": False, "share_queue_group": "",
                "idle_timeout_min": 5},
    # The current one, under the launch file.
    SOURCE: {"engine": "strata", "share_queue": True, "share_queue_group": "qwen-3.8-flash-next",
             "idle_timeout_min": 180},
    GGUF: {"share_queue": True, "share_queue_group": "chat-group"},
}


def _strata_config(**extra):
    return {"engine": "strata", "engine_source_path": SOURCE, "share_queue": True,
            "share_queue_group": "qwen-3.8-flash-next", "idle_timeout_min": 180,
            "max_concurrent": 1, **extra}


class _Case(unittest.TestCase):

    def setUp(self):
        self.storage = Mock()
        self.storage.get_preset.side_effect = lambda path: dict(PRESETS.get(path) or {})
        self.storage.list_nodes.return_value = []
        for target in ("storage.get_storage", "api.instances.get_storage", "api.llamaman.get_storage"):
            p = patch(target, return_value=self.storage)
            p.start()
            self.addCleanup(p.stop)
        with instances_lock:
            saved = dict(instances)
            instances.clear()

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)


class PresetPathTests(unittest.TestCase):

    def test_strata_instance_uses_its_launch_file(self):
        self.assertEqual(preset_path_for(STRATA_ID, {"engine_source_path": SOURCE}), SOURCE)

    def test_other_instances_use_their_model_path(self):
        for config in ({}, None, {"engine_source_path": ""}):
            self.assertEqual(preset_path_for(GGUF, config), GGUF)


class MergeTests(_Case):

    def test_waking_a_strata_instance_keeps_its_queue_group(self):
        merged = instances_api._merge_preset_into_config(STRATA_ID, _strata_config())
        self.assertTrue(merged["share_queue"])
        self.assertEqual(merged["share_queue_group"], "qwen-3.8-flash-next")
        self.assertEqual(merged["idle_timeout_min"], 180)
        self.storage.get_preset.assert_called_with(SOURCE)

    def test_a_change_saved_to_the_launch_file_applies_on_wake(self):
        PRESETS[SOURCE] = {**PRESETS[SOURCE], "share_queue_group": "renamed"}
        self.addCleanup(PRESETS.__setitem__, SOURCE, {**PRESETS[SOURCE], "share_queue_group": "qwen-3.8-flash-next"})
        merged = instances_api._merge_preset_into_config(STRATA_ID, _strata_config())
        self.assertEqual(merged["share_queue_group"], "renamed")

    def test_strata_keeps_its_one_request_cap(self):
        merged = instances_api._merge_preset_into_config(STRATA_ID, _strata_config(max_concurrent=4))
        self.assertEqual(merged["max_concurrent"], 1)

    def test_llamacpp_instance_unchanged(self):
        merged = instances_api._merge_preset_into_config(GGUF, {"share_queue": False})
        self.assertEqual(merged["share_queue_group"], "chat-group")
        self.storage.get_preset.assert_called_with(GGUF)


class LivePresetTests(_Case):

    def _apply(self, path, preset):
        with patch("proxy.refresh_gate"), patch("api.presets.save_state"):
            presets_api._apply_live_preset_changes(path, preset)

    def test_saving_the_launch_file_reaches_the_running_strata_instance(self):
        with instances_lock:
            instances["s"] = {"id": "s", "status": "healthy", "model_path": STRATA_ID,
                              "config": _strata_config(share_queue=False, share_queue_group="")}
        self._apply(SOURCE, {"share_queue": True, "share_queue_group": "Qwen-Group", "max_concurrent": 4})
        cfg = instances["s"]["config"]
        self.assertEqual((cfg["share_queue"], cfg["share_queue_group"]), (True, "qwen-group"))
        self.assertEqual(cfg["max_concurrent"], 1)

    def test_a_preset_under_the_strata_name_no_longer_touches_it(self):
        with instances_lock:
            instances["s"] = {"id": "s", "status": "healthy", "model_path": STRATA_ID,
                              "config": _strata_config()}
        self._apply(STRATA_ID, {"share_queue": False, "share_queue_group": ""})
        self.assertEqual(instances["s"]["config"]["share_queue_group"], "qwen-3.8-flash-next")


class ContextLookupTests(_Case):

    def test_a_running_strata_instance_gives_its_files_context(self):
        import api.llamaman as llamaman_api
        with instances_lock:
            instances["s"] = {"id": "s", "status": "healthy", "model_path": STRATA_ID,
                              "config": _strata_config(ctx_size=131072, share_queue=False,
                                                       share_queue_group="")}
        self.assertEqual(llamaman_api._effective_ctx_for_model(SOURCE, {}), 131072)


if __name__ == "__main__":
    unittest.main()
