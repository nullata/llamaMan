# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Runtime settings (issue #124): environment variables seed a value until it
is saved; then the stored value wins. Node-scoped values are per node."""

import os
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from core import runtime_settings as rs


class RuntimeSettingsTests(unittest.TestCase):
    def setUp(self):
        self.settings = {}
        self.storage = Mock()
        self.storage.get_settings.side_effect = lambda: self.settings

        def merge(patch):
            for k, v in patch.items():
                if isinstance(v, dict):
                    cur = self.settings.setdefault(k, {})
                    for k2, v2 in v.items():
                        if isinstance(v2, dict):
                            cur.setdefault(k2, {}).update(v2)
                        else:
                            cur[k2] = v2
                else:
                    self.settings[k] = v
            return self.settings
        self.storage.merge_settings.side_effect = merge
        for p in (patch("storage.get_storage", return_value=self.storage),
                  patch("core.runtime_settings._node_id", return_value="node-a"),
                  patch.dict(os.environ, {}, clear=False)):
            p.start()
            self.addCleanup(p.stop)
        for spec in rs.SPECS:
            if spec.env:
                os.environ.pop(spec.env, None)
        os.environ.pop("LLAMAMAN_AUDIO_UPLOAD_MAX_MB", None)
        rs.invalidate()

    def test_default_when_nothing_is_set(self):
        self.assertEqual(rs.resolve("request_timeout_s"), (300, "default"))

    def test_environment_variable_until_saved(self):
        os.environ["REQUEST_TIMEOUT"] = "900"
        self.assertEqual(rs.resolve("request_timeout_s"), (900, "env"))
        rs.save({"request_timeout_s": 1200})
        self.assertEqual(rs.resolve("request_timeout_s"), (1200, "stored"))
        self.assertEqual(self.settings["runtime"]["request_timeout_s"], 1200)

    def test_node_scoped_values_are_per_node(self):
        rs.save({"max_models": 3})
        self.assertEqual(self.settings["nodes"], {"node-a": {"max_models": 3}})
        with patch("core.runtime_settings._node_id", return_value="node-b"):
            rs.invalidate()
            self.assertEqual(rs.resolve("max_models"), (1, "default"))

    def test_invalid_values_are_rejected_and_nothing_is_saved(self):
        with self.assertRaises(rs.SettingError):
            rs.save({"request_timeout_s": 600, "max_models": -1})
        with self.assertRaises(rs.SettingError):
            rs.save({"not_a_setting": 1})
        self.storage.merge_settings.assert_not_called()

    def test_invalid_environment_value_falls_back_to_default(self):
        os.environ["MODEL_LOAD_TIMEOUT"] = "soon"
        self.assertEqual(rs.resolve("model_load_timeout_s"), (300, "default"))

    def test_a_setting_added_after_the_move_has_no_environment_variable(self):
        # Environment configuration is deprecated, so a setting added since
        # (the audio upload limit, #227) is set in Settings only.
        self.assertIsNone(rs.BY_KEY["audio_upload_max_mb"].env)
        os.environ["LLAMAMAN_AUDIO_UPLOAD_MAX_MB"] = "100"
        self.assertEqual(rs.resolve("audio_upload_max_mb"), (25, "default"))
        row = next(d for d in rs.describe() if d["key"] == "audio_upload_max_mb")
        self.assertEqual((row["env"], row["env_set"], row["source"]), (None, False, "default"))
        self.assertEqual(rs.env_sourced(), [])
        rs.save({"audio_upload_max_mb": 50})
        self.assertEqual(rs.resolve("audio_upload_max_mb"), (50, "stored"))

    def test_env_sourced_lists_variables_still_in_use(self):
        os.environ["LLAMAMAN_MAX_MODELS"] = "2"
        self.assertEqual(rs.env_sourced(), ["LLAMAMAN_MAX_MODELS"])
        rs.save({"max_models": 2})
        self.assertEqual(rs.env_sourced(), [])


if __name__ == "__main__":
    unittest.main()
