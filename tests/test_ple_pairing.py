# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""A split GGUF whose last part is a shared PLE table kept elsewhere
(ISTA-DASLab's Qwen4-35B-A3B builds: file 1 of 2, the n-gram table in
ngram/). llamaMan pairs the model with a table from its own repository and
passes it with --ple, only while the split set is incomplete on disk."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from core.helpers import build_llama_cmd
from core.ple_pairing import attach_ple_pairs, missing_split_parts, ple_for_launch

REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
BUILD = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"


def _touch(*parts):
    path = os.path.join(*parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").close()
    return path


class _Models(unittest.TestCase):
    """The folders llamaMan's downloads make: one per file, sources recorded."""

    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.build = _touch(self.models, f"{BUILD[:-5]}--ISTA", BUILD)
        self.q8 = _touch(self.models, "ngram-Q8_0--ISTA", "ngram", "Qwen4-35B-A3B-ngram-Q8_0.gguf")
        self.sources = {os.path.dirname(self.build): REPO, os.path.join(self.models, "ngram-Q8_0--ISTA"): REPO}
        storage = Mock()
        storage.get_settings.return_value = {}
        for target, value in (("config.MODELS_DIR", self.models),
                              ("core.model_sources.get_model_sources", lambda _s=None: self.sources),
                              ("storage.get_storage", lambda: storage)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)


class MissingPartsTests(_Models):

    def test_a_lone_first_part(self):
        self.assertEqual(missing_split_parts(self.build),
                         ["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"])

    def test_a_complete_set_and_a_single_file(self):
        _touch(os.path.dirname(self.build), "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")
        self.assertEqual(missing_split_parts(self.build), [])
        self.assertEqual(missing_split_parts(self.q8), [])


class LibraryTests(unittest.TestCase):

    def entry(self, path, repo=REPO, **extra):
        return {"path": path, "type": "gguf", "repo_id": repo, **extra}

    def test_pairs_by_repository_and_prefers_bf16(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        build = _touch(tmp, "b", BUILD)
        other = _touch(tmp, "o", "Other-Q4-00001-of-00002.gguf")
        out = attach_ple_pairs([
            self.entry(build), self.entry(other, repo="someone/else"),
            self.entry("/m/q8/ngram/t-Q8_0.gguf", is_ple=True),
            self.entry("/m/bf16/ngram/t-BF16.gguf", is_ple=True),
            self.entry("/m/x/t-BF16.gguf", repo="someone/third", is_ple=True),
        ])
        by = {m["path"]: m for m in out}
        self.assertEqual(by[build]["ple_path"], "/m/bf16/ngram/t-BF16.gguf")
        self.assertEqual(by[build]["missing_parts"], ["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"])
        self.assertNotIn("ple_path", by[other])
        self.assertEqual(by["/m/bf16/ngram/t-BF16.gguf"]["paired_models"], [build])
        self.assertNotIn("paired_models", by["/m/q8/ngram/t-Q8_0.gguf"])

    def test_archived_tables_and_models_without_a_source_are_left_alone(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        build = _touch(tmp, "b", BUILD)
        out = attach_ple_pairs([self.entry(build), self.entry("/a/t.gguf", is_ple=True, archived=True)])
        self.assertNotIn("ple_path", out[0])
        out = attach_ple_pairs([self.entry(build, repo=""), self.entry("/m/t.gguf", is_ple=True)])
        self.assertNotIn("ple_path", out[0])


class LaunchTests(_Models):

    def test_the_table_is_passed_with_ple(self):
        self.assertEqual(ple_for_launch(self.build, {}), self.q8)
        cmd = build_llama_cmd(self.build, 8080, {"extra_args": "--jinja"})
        i = cmd.index("--ple")
        self.assertEqual(cmd[i + 1], self.q8)
        self.assertLess(i, cmd.index("--jinja"))

    def test_own_ple_or_shard_in_extra_args_wins(self):
        for extra in ("--ple /x.gguf", "--shard=/x.gguf", "-c 4096 --shard /a,/b"):
            self.assertEqual(ple_for_launch(self.build, {"extra_args": extra}), "", extra)
            self.assertEqual(build_llama_cmd(self.build, 8080, {"extra_args": extra}).count("--ple"),
                             extra.count("--ple"))

    def test_a_complete_model_gets_nothing(self):
        _touch(os.path.dirname(self.build), "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")
        self.assertNotIn("--ple", build_llama_cmd(self.build, 8080, {}))

    def test_a_table_from_another_repository_is_not_used(self):
        self.sources[os.path.join(self.models, "ngram-Q8_0--ISTA")] = "someone/else"
        self.assertEqual(ple_for_launch(self.build, {}), "")

    def test_a_storage_failure_launches_without_it(self):
        with patch("storage.get_storage", Mock(side_effect=RuntimeError("db down"))):
            self.assertEqual(ple_for_launch(self.build, {}), "")


if __name__ == "__main__":
    unittest.main()
