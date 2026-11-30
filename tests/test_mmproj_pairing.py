import os
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))

import api.presets as presets_api
from core.mmproj_pairing import attach_mmproj_pairs, forget_pairings, is_mmproj


def model(path, repo="", **extra):
    return {"path": path, "type": "gguf", "repo_id": repo, **extra}


Q4 = "/models/a/v-Q4.gguf"
Q8 = "/models/b/v-Q8.gguf"
OTHER = "/models/c/other.gguf"
PROJ = "/models/mmproj--o--v/mmproj.gguf"
PROJ2 = "/models/mmproj--o--other/mmproj.gguf"


def library():
    return [model(Q4, "o/v"), model(Q8, "o/v"), model(OTHER, "o/other"),
            model(PROJ, "o/v"), model(PROJ2, "o/other")]


def pairs(presets=None, models=None):
    return {m["path"]: m for m in attach_mmproj_pairs(models or library(), presets or {})}


class PairingTests(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(is_mmproj(PROJ))
        self.assertTrue(is_mmproj("/models/x--o--r/mmproj/F16.gguf"))
        self.assertTrue(is_mmproj("/models/m/mmproj-model-f16.gguf"))
        self.assertFalse(is_mmproj(Q4))
        self.assertFalse(is_mmproj("/models/o--mmproj-repo/model.gguf"))

    def test_same_repository_groups_every_quant(self):
        out = pairs()
        self.assertEqual(out[PROJ]["pairing"], "auto")
        self.assertEqual(out[PROJ]["paired_models"], [Q4, Q8])
        self.assertEqual(out[Q4]["mmproj_paths"], [PROJ])
        self.assertEqual(out[OTHER]["mmproj_paths"], [PROJ2])

    def test_manual_choice_overrides_automatic(self):
        out = pairs({PROJ: {"mmproj_pair": OTHER}})
        self.assertEqual(out[PROJ]["pairing"], "manual")
        self.assertEqual(out[PROJ]["paired_models"], [OTHER])
        self.assertNotIn("mmproj_paths", out[Q4])

    def test_unpaired_stays_unpaired(self):
        out = pairs({PROJ: {"mmproj_pair": "none"}})
        self.assertEqual(out[PROJ]["paired_models"], [])

    def test_unknown_source_is_unpaired_until_chosen(self):
        lib = [model(Q4), model(PROJ)]
        self.assertEqual(pairs(models=lib)[PROJ]["paired_models"], [])
        self.assertEqual(pairs({PROJ: {"mmproj_pair": Q4}}, lib)[PROJ]["paired_models"], [Q4])

    def test_strata_and_archived_files_are_left_alone(self):
        lib = [model(PROJ, "o/v"), model(Q4, "o/v", engine_only="strata"),
               model(Q8, "o/v", archived=True)]
        self.assertEqual(pairs(models=lib)[PROJ]["paired_models"], [])

    def test_deleting_either_side_drops_the_manual_pairing(self):
        for deleted in ("/models/c", OTHER, PROJ):
            storage = Mock()
            storage.get_all_presets.return_value = {
                PROJ: {"mmproj_pair": OTHER, "note": "n"}}
            with patch("core.mmproj_pairing.get_storage", return_value=storage):
                forget_pairings(deleted)
            storage.save_preset.assert_called_once_with(PROJ, {"note": "n"})

    def test_patch_sets_and_clears_the_pairing(self):
        app = Flask(__name__)
        app.register_blueprint(presets_api.bp)
        client = app.test_client()
        stored = {"note": "n"}
        storage = Mock()
        storage.get_preset.side_effect = lambda p: dict(stored)
        storage.save_preset.side_effect = lambda p, d: (stored.clear(), stored.update(d))
        with patch.object(presets_api, "get_storage", return_value=storage):
            url = "/api/presets" + PROJ
            client.patch(url, json={"mmproj_pair": "none"})
            self.assertEqual(stored, {"note": "n", "mmproj_pair": "none"})
            client.patch(url, json={"mmproj_pair": ""})
            self.assertEqual(stored, {"note": "n"})


if __name__ == "__main__":
    unittest.main()
