# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Hy4.1-Flash on Strata 0.2.44+ (#229): HY4_FAMILIES lists GGUF builds now
(ISTA-DASLab's GSQ-RCO, AngelSlim's, Xylolabs'), read from strata_control/
hy4_gguf.py, whose files come from several repos. The Hy4.0 .strata builds
moved to the table's legacy_models: setup still runs them, so a node that has
one keeps it, but they are listed only when downloaded and never fetched
again. Both kinds share the family's folder, MODELS_DIR/strata/hy4-flash."""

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

HY4 = "hy4-flash"
ANGEL_REPO, ANGEL_REV = "AngelSlim/Hy4.1-flash-GGUF", "6e4532ba"
COMP_REPO, COMP_REV = "strata-engine/Hy4.1-Flash-Strata", "6b6d5cd2"
GSQ_REPO, GSQ_REV = "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF", "d889a8ef"
OLD_REPO = "strata-engine/Hy4-Flash-Strata"
S1 = "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"
S2 = "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf"
GSQ = "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"
ENGRAM = "Hy4.1-flash-Engram-BF16.gguf"
DFLY = "Hy4.1-flash-DFly2.1-Q8_0.gguf"
GSQ_DFLY = "dfly-Hy4.1-flash-Q8_0.gguf"
MMPROJ = "mmproj-Hy4.1-flash-Q8_0.gguf"
OLD = "Hy4-Flash-SQ-64.strata"
OLD_ENGRAM = "Hy4-Flash-Engram-Q8.strata"
SIZES = {S1: 62_736_392_224, S2: 63_360_616_128, GSQ: 44_406_053_824, ENGRAM: 126_721_232_160,
         DFLY: 907_787_200, GSQ_DFLY: 910_535_456, MMPROJ: 784_523_840}

# Upstream's shape at the time of writing, trimmed (terminal/setup.py,
# strata_control/hy4_gguf.py and the Hy4.0 strata_control/hy4_family.py).
FAKE_SETUP = textwrap.dedent('''
    FAMILIES = {"qwen": {"title": "Q", "name": "q", "hf": "https://h/a/resolve/r/{q}/",
                         "file": "Q-{q}-0000{i}-of-00002.gguf"}}
    MODELS = {"IQ2_XS": {"download_gb": 68.0, "ram_gb": 48, "families": ("qwen",)}}
    HF_REVISIONS = {"a": "r"}
    HY4_FAMILIES = {"hy4-flash": {
        "title": "Tencent Hy4.1-Flash", "tag": "hy4-flash-", "name": "hy4-flash", "arch": "hy4flash",
        "hy4": True, "vision": True,
        "models": {"GSQ-RCO-IQ2_XXS": {"ram_gb": 48, "format": "gguf"}, "IQ2_CH": {"ram_gb": 64, "format": "gguf"}},
        "legacy_models": {"SQ-64": {"ram_gb": 62, "format": "strata"}}}}
''')
FAKE_GGUF = textwrap.dedent(f'''
    FAMILY = "hy4-flash"
    MAX_CONTEXT = 1048576
    CONTEXTS = (4096, 131072, 1048576)
    MAX_PARALLEL = 16
    _ANGEL = "https://huggingface.co/{ANGEL_REPO}/resolve/{ANGEL_REV}/"
    _COMP = "https://huggingface.co/{COMP_REPO}/resolve/{COMP_REV}/"
    _GSQ = "https://huggingface.co/{GSQ_REPO}/resolve/{GSQ_REV}/"
    _BUILDS = {{"IQ2_CH": [{S1!r}, {S2!r}, {DFLY!r}, {MMPROJ!r}],
               "GSQ-RCO-IQ2_XXS": [{GSQ!r}, {ENGRAM!r}, {GSQ_DFLY!r}, {MMPROJ!r}]}}
    _BASE = {{{S1!r}: _ANGEL, {S2!r}: _ANGEL, {DFLY!r}: _COMP, {MMPROJ!r}: _GSQ,
             {GSQ!r}: _GSQ, {ENGRAM!r}: _GSQ, {GSQ_DFLY!r}: _GSQ}}
    _SIZES = {SIZES!r}
    def first_shard_name(build):
        return _BUILDS[build][0]
    def files_of(build, vision=True, *, dfly=True, shard2_present=False, env=None, shipped=None):
        return list(_BUILDS[build])
    def size_of(name):
        return _SIZES.get(name)
    def url_of(name, env=None, shipped=None):
        return _BASE[name] + name
''')
FAKE_OLD = textwrap.dedent(f'''
    BASE = "https://huggingface.co/{OLD_REPO}/resolve/main"
    ENGRAM_FILE = {OLD_ENGRAM!r}
    VISION_FILE = "Hy4-Flash-Vision.strata"
    CONTEXTS = [8192, 131072]
    FILES = {{{OLD!r}: (62030467072, ""), ENGRAM_FILE: (67584905216, ""), VISION_FILE: (934092800, "")}}
    def build_file(b):
        return {{"SQ-64": {OLD!r}}}[b]
    def sources():
        return [{{"kind": "http", "base": BASE, "files": {{}}}}]
    def urls_for(name, src):
        return [src["base"] + "/" + name]
''')


def run_dump(gguf=FAKE_GGUF):
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "strata_control"))
        files = [("setup.py", FAKE_SETUP), ("strata_control/__init__.py", ""),
                 ("strata_control/hy4_family.py", FAKE_OLD)]
        if gguf is not None:
            files.append(("strata_control/hy4_gguf.py", gguf))
        for name, src in files:
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        out = subprocess.run([sys.executable, "-c", S._DUMP_SCRIPT], cwd=d,
                             capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


class DumpTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dump = run_dump()

    def test_the_gguf_builds_are_read_from_their_module(self):
        self.assertEqual(self.dump["unread"], [])
        h = self.dump["builds"][HY4]
        self.assertEqual((h["kind"], h["tag"], h["max_context"], h["parallel_max"], h["levels"]),
                         ("hy4", "hy4-flash-", 1048576, 1, []))
        self.assertEqual(list(h["models"]), ["GSQ-RCO-IQ2_XXS", "IQ2_CH"])
        ch = h["models"]["IQ2_CH"]
        self.assertEqual(ch["file"], S1)
        self.assertEqual({n: (v["repo"], v["revision"]) for n, v in ch["files"].items()},
                         {S1: (ANGEL_REPO, ANGEL_REV), S2: (ANGEL_REPO, ANGEL_REV),
                          DFLY: (COMP_REPO, COMP_REV), MMPROJ: (GSQ_REPO, GSQ_REV)})
        self.assertEqual(h["left_out"], ["SQ-64"])        # a .strata build: the old reader's

    def test_the_old_strata_builds_are_read_as_legacy(self):
        old = self.dump["files"][HY4]
        self.assertEqual(list(old["models"]), ["SQ-64"])
        self.assertTrue(old["models"]["SQ-64"]["legacy"])

    def test_an_image_without_the_gguf_module_reads_as_before(self):
        dump = run_dump(gguf=None)
        self.assertEqual(dump["unread"], [])
        self.assertNotIn(HY4, dump["builds"])
        self.assertIn(HY4, dump["files"])


class _WithHy41(unittest.TestCase):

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
        p = patch("config.MODELS_DIR", self.tmp.name)
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(S, "model_download", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def folder(self, *names):
        d = os.path.join(self.tmp.name, "strata", HY4)
        os.makedirs(d, exist_ok=True)
        for n in names:
            open(os.path.join(d, n), "wb").close()
        return d

    def listed(self):
        return [m["path"] for m in self.eng.virtual_models() if m["family"] == HY4]


class CatalogueTests(_WithHy41):

    def test_one_family_holds_both_kinds(self):
        fam = S.FAMILIES[HY4]
        self.assertEqual(list(fam["models"]), ["GSQ-RCO-IQ2_XXS", "IQ2_CH", "SQ-64"])
        old = fam["models"]["SQ-64"]
        self.assertEqual((old["repo"], old["companions"], old["legacy"]), (OLD_REPO, [OLD_ENGRAM], True))
        self.assertEqual((S.model_attr(HY4, "SQ-64", "vision"), S.model_attr(HY4, "IQ2_CH", "vision")), (False, True))
        self.assertEqual(S.companion_files(HY4, "IQ2_CH"), [S2, DFLY, MMPROJ])

    def test_an_old_build_is_listed_only_when_downloaded(self):
        self.assertEqual(self.listed(), ["/strata/hy4-flash-GSQ-RCO-IQ2_XXS", "/strata/hy4-flash-IQ2_CH"])
        self.folder(OLD, OLD_ENGRAM)
        self.assertEqual(self.listed()[-1], "/strata/hy4-flash-SQ-64")

    def test_an_old_build_is_not_downloaded_again(self):
        self.assertIsNone(self.eng.download_plan(f"strata/{HY4}-SQ-64"))

    def test_an_old_build_still_launches(self):
        self.folder(OLD, OLD_ENGRAM)
        self.assertIsNone(self.eng.launch_blocker(f"strata/{HY4}-SQ-64"))
        _, err = self.eng.parse_options({}, f"strata/{HY4}-SQ-64")
        self.assertIsNone(err)
        self.assertEqual(S.model_for_file("/m/" + OLD), (HY4, "SQ-64"))

    def test_companions_are_not_models(self):
        for name in (S2, DFLY, MMPROJ, ENGRAM, GSQ_DFLY, OLD_ENGRAM):
            self.assertTrue(S.is_companion_file("/m/" + name), name)
        self.assertEqual(S.model_for_file("/m/" + S1), (HY4, "IQ2_CH"))
        self.assertEqual(S.model_for_file("/m/" + GSQ), (HY4, "GSQ-RCO-IQ2_XXS"))


class PlanTests(_WithHy41):

    def test_the_second_shard_and_the_companions_come_with_the_build(self):
        plan = self.eng.download_plan(f"strata/{HY4}-IQ2_CH")
        self.assertEqual((plan["repo_id"], plan["revision"], plan["filename"]), (ANGEL_REPO, ANGEL_REV, S1))
        self.assertEqual(plan["extra_files"], [S2])
        self.assertEqual([(s["name"], s["repo"], s["revision"]) for s in plan["extra_sources"]],
                         [(DFLY, COMP_REPO, COMP_REV), (MMPROJ, GSQ_REPO, GSQ_REV)])
        self.assertEqual(plan["download_gb"], round((SIZES[S1] + SIZES[S2] + SIZES[DFLY] + SIZES[MMPROJ]) / 1e9, 1))

    def test_every_build_shares_the_familys_folder(self):
        gsq = self.eng.download_plan(f"strata/{HY4}-GSQ-RCO-IQ2_XXS")
        self.assertEqual((gsq["repo_id"], gsq["extra_files"], gsq["extra_sources"]),
                         (GSQ_REPO, [ENGRAM, GSQ_DFLY, MMPROJ], []))
        self.assertEqual(gsq["dest_path"], self.eng.download_plan(f"strata/{HY4}-IQ2_CH")["dest_path"])
        self.assertTrue(gsq["dest_path"].endswith(os.path.join("strata", HY4)))


class LaunchTests(_WithHy41):

    MODEL = f"strata/{HY4}-IQ2_CH"

    def test_drafting_is_auto_or_off(self):
        # setup's --mtp on swaps the DFly2.1 drafter for the MTP head
        self.assertEqual(S.family_options(HY4, "IQ2_CH"),
                         {"strata_mtp": {"values": ["", "auto", "off"], "default": ""}})
        _, err = self.eng.parse_options({"strata_mtp": "on"}, self.MODEL)
        self.assertEqual(err, "strata_mtp must be empty (the image's default) or one of auto, off")
        self.assertEqual(S.family_options(HY4, "SQ-64"), {})

    def test_one_request_at_a_time_and_the_usual_levels(self):
        _, err = self.eng.parse_options({"strata_parallel": "2"}, self.MODEL)
        self.assertEqual(err, "strata_parallel must be a whole number from 1 to 1")
        self.assertIsNone(self.eng.thinking_levels(self.MODEL))
        opts, _ = self.eng.parse_options({"ctx_size": 1048576}, self.MODEL)
        with patch.object(self.eng, "needs_reinstall", return_value=False), \
                patch.object(self.eng, "_shard_volumes", return_value={}):
            env = self.eng.environment(self.MODEL, {**opts, "ctx_size": 1048576})
        self.assertNotIn("PARALLEL_SETUP", env)
        self.assertEqual((env["FAMILY"], env["MODEL"], env["CONTEXT"]), (HY4, "IQ2_CH", "1048576"))

    def test_pictures_work_on_hy41_but_not_on_the_old_builds(self):
        _, err = self.eng.parse_options({"strata_vision": "yes"}, self.MODEL)
        self.assertIsNone(err)
        _, err = self.eng.parse_options({"strata_vision": "yes"}, f"strata/{HY4}-SQ-64")
        self.assertIn("no image encoder", err)

    def test_the_folder_is_mounted_and_the_build_runs_from_it(self):
        d = self.folder(S1, S2, DFLY, MMPROJ)
        self.assertIsNone(self.eng.launch_blocker(self.MODEL))
        self.assertEqual(list(self.eng._shard_volumes(self.MODEL, {})), [S._host_path_for_models_subdir(d)])
        os.remove(os.path.join(d, S2))
        self.assertIn(S2, self.eng.launch_blocker(os.path.join(d, S1)))

    def test_the_served_name_is_the_tag_and_build(self):
        self.assertEqual(self.eng.upstream_model_name(self.MODEL), "hy4-flash-iq2_ch")


if __name__ == "__main__":
    unittest.main()
