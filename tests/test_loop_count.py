import os
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))

from core.helpers import build_llama_cmd
from core.loop_count import loop_info, parse_loop_count

DORY = {"general.architecture": "dory", "dory.num_loops": 2}
INKLING = {"general.architecture": "inkling2_loop", "inkling2_loop.loop.count": 3}
PLAIN = {"general.architecture": "llama"}


def cmd(meta, **config):
    with patch("api.models.get_cached_gguf_metadata", return_value=meta):
        return build_llama_cmd("/models/m.gguf", 8000, config)


class LoopCountTests(unittest.TestCase):
    def test_detects_either_key(self):
        self.assertEqual(loop_info(DORY), {"loop_key": "dory.num_loops", "loop_count": 2})
        self.assertEqual(loop_info(INKLING)["loop_key"], "inkling2_loop.loop.count")
        self.assertEqual(loop_info(PLAIN), {})

    def test_value_adds_override(self):
        out = cmd(DORY, loop_count="4")
        self.assertEqual(out[out.index("--override-kv") + 1], "dory.num_loops=int:4")

    def test_blank_or_plain_model_changes_nothing(self):
        self.assertEqual(cmd(DORY, loop_count=None), cmd(DORY))
        self.assertEqual(cmd(DORY, loop_count=""), cmd(DORY))
        self.assertNotIn("--override-kv", cmd(PLAIN, loop_count=4))

    def test_extra_args_override_wins(self):
        out = cmd(DORY, loop_count=4, extra_args="--override-kv dory.num_loops=int:1")
        self.assertEqual(out.count("--override-kv"), 1)
        self.assertIn("dory.num_loops=int:1", out)

    def test_parse(self):
        self.assertEqual(parse_loop_count({}), ({"loop_count": None}, None))
        self.assertEqual(parse_loop_count({"loop_count": " 3 "}), ({"loop_count": 3}, None))
        for bad in (0, -1, "two", 2.5):
            self.assertIsNotNone(parse_loop_count({"loop_count": bad})[1])


if __name__ == "__main__":
    unittest.main()
