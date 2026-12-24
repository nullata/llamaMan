# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A folder model's name keeps its dots (#206).

Model names came from the path's stem, which cuts at the last dot: right for
`Foo.Q4_K_M.gguf`, wrong for a folder. `Qwen2.5-7B-Instruct` was named
`qwen2`, so asking for the name the library lists found nothing. Only a model
file's own extension (.gguf, .strata) is dropped now.
"""

import os
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman
from core.helpers import model_name_from_path

FOLDER = "/models/Qwen2.5-7B-Instruct"


class Names(unittest.TestCase):

    def test_folder_name_keeps_its_dots(self):
        self.assertEqual(model_name_from_path(FOLDER), "qwen2.5-7b-instruct")
        self.assertEqual(model_name_from_path("/models/org/Llama-3.1-8B"), "llama-3.1-8b")
        self.assertEqual(model_name_from_path("/models/Qwen2.5-7B/"), "qwen2.5-7b")

    def test_file_name_still_drops_extension(self):
        for path, name in (("/models/Foo-Q4_K_M.gguf", "foo-q4_k_m"),
                           ("/models/UPPER.Q8_0.GGUF", "upper.q8_0"),
                           ("/models/a.b.gguf", "a.b"),
                           ("/models/inkling/SQ-20.strata", "sq-20"),
                           ("/models/plain", "plain")):
            self.assertEqual(model_name_from_path(path), name, path)


class Lookup(unittest.TestCase):

    def test_a_folder_model_is_found_by_its_full_name(self):
        folder = {"name": "Qwen2.5-7B-Instruct", "path": FOLDER, "type": "hf"}
        with patch.object(llamaman, "_library", return_value=[folder]), \
                patch("core.model_alias.resolve_to_path", return_value=None):
            self.assertEqual(llamaman._find_model_by_name("qwen2.5-7b-instruct"), folder)
            self.assertEqual(llamaman._find_model_by_name("Qwen2.5-7B-Instruct"), folder)


if __name__ == "__main__":
    unittest.main()
