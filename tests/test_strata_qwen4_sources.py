# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Qwen4-35B-A3B's GGUF builds from repos other than Unsloth's (#229):
ISTA-DASLab's GSQ-RCO files, SC117's and Abiray's abliterated ones, ukisai's
Swift ones and AtomicChat's Uncensored ones. Upstream fetches each build's
first file from its own repo at the commit it pins (qwen4_family.gguf_source)
and its word table - shard 2 - from Unsloth's repo, out of the folder of the
build that has that table (gguf_remote). llamaMan saves the table beside the
first file as its second part, so the library shows one whole model, and
mounts it under the table's name, which setup looks for first."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.engines.strata as S

FAM = "qwen4-35b-a3b"
UNSLOTH, UNSLOTH_REV = "unsloth/Qwen4-35B-A3B-GGUF", "252c"
ISTA, ISTA_REV = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "57c1"
ATOMIC, ATOMIC_REV = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "c2fc"
GSQ, AD, UD = "GSQ-RCO-IQ2_S", "AD-Uncensored-IQ2_XXS", "UD-Q6_K_XL"
GSQ_1 = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
GSQ_2 = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
AD_1 = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"
AD_2 = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf"
Q8_TABLE = "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"           # also UD-Q6_K_XL's own shard 2
IQ4_TABLE = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
SIZES = {GSQ_1: 13_386_391_840, AD_1: 11_619_170_592, Q8_TABLE: 21_760_487_616, IQ4_TABLE: 11_520_258_240}

FAKE_SETUP = textwrap.dedent('''
    FAMILIES = {"qwen": {"title": "Q", "name": "q", "hf": "https://h/a/resolve/r/{q}/",
                         "file": "Q-{q}-0000{i}-of-00002.gguf"}}
    MODELS = {"IQ2_XS": {"download_gb": 68.0, "ram_gb": 48, "families": ("qwen",)}}
    HF_REVISIONS = {"a": "r"}
    OWN_PATH_FAMILIES = {}
    from strata_control import qwen4_family
    QWEN4_FAMILIES = {qwen4_family.FAMILY: {
        "title": "Qwen Qwen4-35B-A3B", "tag": qwen4_family.TAG, "name": qwen4_family.FAMILY,
        "arch": "qwen4exp_q4_lite", "qwen4": True, "vision": True,
        "models": {"Compact": {"ram_gb": 24}, "UD-Q6_K_XL": {"ram_gb": 53},
                   "GSQ-RCO-IQ2_S": {"ram_gb": 36}, "AD-Uncensored-IQ2_XXS": {"ram_gb": 24}}}}
''')
FAKE_FIT = textwrap.dedent('''
    def max_context_for(b):
        return 1048576 if b != "Compact" else 524288
''')
# Upstream's shape (strata_control/qwen4_family.py), trimmed.
FAKE_FAMILY = textwrap.dedent(f'''
    FAMILY = "qwen4-35b-a3b"
    TAG = "qwen4-35b-a3b-"
    BUILDS = ("Compact",)
    PLE_KINDS = ("Q4",)
    DEFAULT_PLE = "Q4"
    MTP_FILE = "Qwen4-35B-A3B-MTP.strata"
    LOOP_FILE = "Qwen4-35B-A3B-Loop.safetensors"
    TOKENIZER_DIR = "tokenizer"
    TOKENIZER_FILES = {{"tokenizer.json": (13_305_274, "a")}}
    EFFORTS = ("off", "low", "high", "xhigh")
    DEFAULT_EFFORT = "high"
    FILES = {{"Qwen4-35B-A3B-Compact.strata": 11_489_329_152, "Qwen4-35B-A3B-PLE-Q4.gguf": 11_520_226_288,
             MTP_FILE: 375_226_368, LOOP_FILE: 147_355_424}}
    def build_file(b):
        return "Qwen4-35B-A3B-Compact.strata"
    def ple_file(p):
        return "Qwen4-35B-A3B-PLE-Q4.gguf"
    def size_of(n):
        return FILES[n]
    def loop_ready(b, backend=None):
        return True
    def kv_choices(b, backend=None):
        return ["int8", "fp16"]
    def sources():
        return [{{"kind": "http", "base": "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"}}]
    GGUF_BUILDS = ("UD-Q6_K_XL", "GSQ-RCO-IQ2_S", "AD-Uncensored-IQ2_XXS")
    GGUF_REPO = {UNSLOTH!r}
    GGUF_REVISION = {UNSLOTH_REV!r}
    _TABLES = {{"Q8_0": ({Q8_TABLE!r}, {SIZES[Q8_TABLE]}, "UD-Q6_K_XL/" + {Q8_TABLE!r}),
               "IQ4_NL": ({IQ4_TABLE!r}, {SIZES[IQ4_TABLE]}, "UD-Q4_K_XL/" + {IQ4_TABLE!r})}}
    _ROWS = {{"UD-Q6_K_XL": (None, None, "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", 30_450_999_392, "Q8_0"),
             "GSQ-RCO-IQ2_S": ({ISTA!r}, {ISTA_REV!r}, {GSQ_1!r}, {SIZES[GSQ_1]}, "Q8_0"),
             "AD-Uncensored-IQ2_XXS": ({ATOMIC!r}, {ATOMIC_REV!r}, {AD_1!r}, {SIZES[AD_1]}, "IQ4_NL")}}
    def gguf_files(b):
        r = _ROWS[b]
        return {{"shard1": (r[2], r[3], "x"), "shard2": _TABLES[r[4]][:2] + ("y",)}}
    def gguf_remote(b):
        r = _ROWS[b]
        return {{"shard1": r[2] if r[0] else b + "/" + r[2], "shard2": _TABLES[r[4]][2]}}
    def gguf_source(b, role="shard1"):
        r = _ROWS[b]
        return (r[0], r[1]) if role == "shard1" and r[0] else (GGUF_REPO, GGUF_REVISION)
    def gguf_trunk_view(b):
        return "trunk40-" + b + ".gguf"
''')
# An image from before gguf_source: its builds from other repos can't be told apart.
OLD_FAMILY = FAKE_FAMILY.split("\ndef gguf_source")[0] + "\n" + textwrap.dedent('''
    def gguf_trunk_view(b):
        return "trunk40-" + b + ".gguf"
''')


def run_dump(family=FAKE_FAMILY):
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "strata_control"))
        for name, src in (("setup.py", FAKE_SETUP), ("strata_control/__init__.py", ""),
                          ("strata_control/qwen4_family.py", family), ("strata_control/qwen4_fit.py", FAKE_FIT)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        out = subprocess.run([sys.executable, "-c", S._DUMP_SCRIPT], cwd=d,
                             capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


class DumpTests(unittest.TestCase):

    def test_the_older_fake_has_no_gguf_source(self):
        self.assertIn("def gguf_source", FAKE_FAMILY)
        self.assertNotIn("gguf_source", OLD_FAMILY)
        self.assertIn("def gguf_remote", OLD_FAMILY)

    def test_each_gguf_build_names_where_its_files_come_from(self):
        gg = run_dump()["qwen4"][FAM]["gguf"]
        self.assertEqual(gg[GSQ]["sources"], {"shard1": [ISTA, ISTA_REV, GSQ_1],
                                              "shard2": [UNSLOTH, UNSLOTH_REV, "UD-Q6_K_XL/" + Q8_TABLE]})
        self.assertEqual(gg[AD]["sources"]["shard2"], [UNSLOTH, UNSLOTH_REV, "UD-Q4_K_XL/" + IQ4_TABLE])
        self.assertEqual(gg[UD]["sources"]["shard1"],
                         [UNSLOTH, UNSLOTH_REV, "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"])

    def test_an_image_from_before_gguf_source_names_none(self):
        gg = run_dump(OLD_FAMILY)["qwen4"][FAM]["gguf"]
        self.assertNotIn("sources", gg[GSQ])


class _WithQwen4(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._saved = (copy.deepcopy(S.FAMILIES), copy.deepcopy(S.SIZES), dict(S.HF_REVISIONS))
        with patch("config.logger"):
            S._apply_catalogue(*S.catalogue_from_dump(run_dump()))

    @classmethod
    def tearDownClass(cls):
        S._apply_catalogue(*cls._saved)

    def setUp(self):
        self.eng = S.StrataEngine()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for p in (patch("config.MODELS_DIR", self.tmp.name), patch.object(S, "model_download", return_value=None),
                  patch.object(S, "_host_path_for_models_subdir", side_effect=lambda p: p)):
            p.start()
            self.addCleanup(p.stop)

    def work(self, build):
        return os.path.join(self.tmp.name, "strata", f"{FAM}-{build.lower()}")

    def files(self, d, *names):
        os.makedirs(d, exist_ok=True)
        for n in names:
            open(os.path.join(d, n), "wb").close()
        return d


class CatalogueTests(_WithQwen4):

    def test_a_build_from_another_repo_is_listed(self):
        m = S.FAMILIES[FAM]["models"][GSQ]
        self.assertEqual((m["repo"], m["subdir"], m["prep"], m["max_context"]), (ISTA, False, True, 1048576))
        self.assertEqual(m["download_gb"], round((SIZES[GSQ_1] + SIZES[Q8_TABLE]) / 1e9, 1))
        self.assertEqual(S.shard_files(FAM, GSQ), [GSQ_1, GSQ_2])
        self.assertEqual(S.shard_files(FAM, AD), [AD_1, AD_2])
        for name in (GSQ_1, GSQ_2):
            self.assertEqual(S.model_for_file("/m/" + name), (FAM, GSQ))
        self.assertEqual(S.model_for_file("/m/" + Q8_TABLE), (FAM, UD))        # still UD-Q6_K_XL's shard 2
        self.assertFalse(S.is_companion_file("/m/" + Q8_TABLE))
        self.assertTrue(S.is_companion_file("/m/trunk40-GSQ-RCO-IQ2_S.gguf"))
        self.assertEqual(self.eng.upstream_model_name(f"strata/{FAM}-{GSQ}"), "qwen4-35b-a3b-gsq-rco-iq2_s")

    def test_unsloths_builds_keep_their_folders(self):
        m = S.FAMILIES[FAM]["models"][UD]
        self.assertEqual((m["repo"], m["subdir"], m["shards"]), (UNSLOTH, True, 2))
        self.assertEqual(S.HF_REVISIONS[UNSLOTH], UNSLOTH_REV)

    def test_an_image_from_before_gguf_source_leaves_them_out(self):
        with patch("config.logger") as log:
            families, _, _ = S.catalogue_from_dump(run_dump(OLD_FAMILY))
        self.assertEqual([b for b in families[FAM]["models"] if b != "Compact"], [UD])
        self.assertTrue(any(GSQ in str(c.args) for c in log.warning.call_args_list))


class PlanTests(_WithQwen4):

    def test_the_first_file_alone_from_its_repo_and_the_table_from_unsloths(self):
        plan = self.eng.download_plan(f"strata/{FAM}-{GSQ}")
        # Alone: ukisai's and AtomicChat's repos hold a shard 2 of their own,
        # which is not the table setup pins for the build.
        self.assertEqual((plan["repo_id"], plan["revision"], plan["filename"], plan["filename_path"]),
                         (ISTA, ISTA_REV, GSQ_1, GSQ_1))
        self.assertEqual((plan["extra_files"], plan["extra_sources"]),
                         ([], [{"name": GSQ_2, "repo": UNSLOTH, "revision": UNSLOTH_REV, "path": "UD-Q6_K_XL/" + Q8_TABLE}]))
        self.assertEqual(plan["dest_path"], self.work(GSQ))
        ad = self.eng.download_plan(f"strata/{FAM}-{AD}")
        self.assertEqual((ad["repo_id"], ad["revision"], ad["extra_sources"][0]["path"]),
                         (ATOMIC, ATOMIC_REV, "UD-Q4_K_XL/" + IQ4_TABLE))

    def test_unsloths_builds_download_as_before(self):
        plan = self.eng.download_plan(f"strata/{FAM}-{UD}")
        self.assertEqual((plan["repo_id"], plan["filename"], plan["filename_path"], plan["extra_sources"]),
                         (UNSLOTH, "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", "", []))


class LaunchTests(_WithQwen4):

    MODEL = f"strata/{FAM}-{GSQ}"

    def test_setup_finds_the_table_under_its_own_name(self):
        work = self.files(self.work(GSQ), GSQ_1, GSQ_2)
        self.assertIsNone(self.eng.launch_blocker(os.path.join(work, GSQ_1)))
        self.assertIsNone(self.eng.launch_blocker(self.MODEL))
        self.assertEqual(self.eng._shard_volumes(self.MODEL, {}),
                         {work: {"bind": S.GGUF_MOUNT, "mode": "rw"},
                          os.path.join(work, GSQ_2): {"bind": f"{S.GGUF_MOUNT}/{Q8_TABLE}", "mode": "rw"}})

    def test_a_build_without_its_table_is_refused(self):
        work = self.files(self.work(GSQ), GSQ_1)
        self.assertIn(GSQ_2, self.eng.launch_blocker(os.path.join(work, GSQ_1)))

    def test_a_library_copy_elsewhere_is_mounted_under_setups_names(self):
        d = self.files(os.path.join(self.tmp.name, "mine"), AD_1, AD_2)
        src = os.path.join(d, AD_1)
        self.assertIsNone(self.eng.launch_blocker(src))
        work = self.work(AD)
        self.assertEqual(self.eng._shard_volumes(f"strata/{FAM}-{AD}", {"engine_source_path": src}),
                         {work: {"bind": S.GGUF_MOUNT, "mode": "rw"},
                          src: {"bind": f"{S.GGUF_MOUNT}/{AD_1}", "mode": "rw"},
                          os.path.join(d, AD_2): {"bind": f"{S.GGUF_MOUNT}/{IQ4_TABLE}", "mode": "rw"}})


if __name__ == "__main__":
    unittest.main()
