# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Strata's families of the common module shape (#229): a *_FAMILIES table in
setup.py and a strata_control/<name>_family.py module with FAMILY, TAG,
files_of(build), size_of(name), urls_for(name), MAX_CONTEXT, PARALLEL_MAX and
REASONING_LEVELS. The dump reads every build as its files, each with the repo,
revision and path it is fetched from, so a build whose companions sit in
another repo (Muse-Glimmer's Unsloth builds) is one download. Every build of a
family shares one folder, which setup reads with --gguf-dir."""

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

GLIMMER = "glimmer"
GSQ_REPO, GSQ_REV = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "50d3ef7c"
UNSLOTH_REPO, UNSLOTH_REV = "unsloth/Muse-Glimmer-1.5-30B-GGUF", "3fd47b68"
META_REPO, META_REV = "meta-models/Muse-Glimmer-1.5-30B-GGUF", "916bf4e6"
GSQ = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
UD = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
EXT = "Muse-Glimmer-1.5-30B-UD-Q5_K_L.gguf"
INT4 = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
MMPROJ = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
DFLASH = "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
DFLASH_INT4 = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
SIZES = {GSQ: 13_442_000_000, UD: 18_900_000_000, EXT: 21_700_000_000, INT4: 17_300_000_000,
         MMPROJ: 2_050_000_000, DFLASH: 1_640_000_000, DFLASH_INT4: 1_500_000_000,
         "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf": 11_000_000_000}
LEVELS = ("low", "medium", "high", "xhigh")

# Upstream's shape at the time of writing, trimmed (terminal/setup.py and
# strata_control/glimmer_family.py): the main builds in "models", the
# extended ones in "legacy_models".
FAKE_SETUP = textwrap.dedent('''
    FAMILIES = {"qwen": {"title": "Q", "name": "q", "hf": "https://h/a/resolve/r/{q}/",
                         "file": "Q-{q}-0000{i}-of-00002.gguf"}}
    MODELS = {"IQ2_XS": {"download_gb": 68.0, "ram_gb": 48, "families": ("qwen",)}}
    HF_REVISIONS = {"a": "r"}
    from strata_control import glimmer_family
    GLIMMER_FAMILIES = {"glimmer": {
        "title": "Meta Muse-Glimmer 1.5 30B", "tag": "glimmer-", "name": "glimmer", "arch": "muse-glimmer",
        "glimmer": True, "vision": True,
        "models": {"GSQ-RCO-IQ3_S": {"ram_gb": 16, "format": "gguf"}, "UD-Q4_K_XL": {"ram_gb": 24, "format": "gguf"},
                   "INT4-Q4_K": {"ram_gb": 20, "format": "gguf"}, "UD-IQ1_S": {"ram_gb": 8, "format": "gguf"}},
        "legacy_models": {"UD-Q5_K_L": {"ram_gb": 28, "format": "gguf"},
                          "UD-Q2_K_XL": {"ram_gb": 12, "format": "gguf"}}}}
    ODD_FAMILIES = {"odd": {"title": "Odd", "tag": "odd-", "name": "odd", "models": {"A": {"ram_gb": 8}}}}
    MYSTERY_FAMILIES = {"mystery": {"title": "M", "tag": "mystery-", "name": "mystery", "models": {"A": {}}}}
''')
FAKE_GLIMMER = textwrap.dedent(f'''
    FAMILY = "glimmer"
    TAG = "glimmer-"
    MAX_CONTEXT = 1048576
    CONTEXTS = (4096, 131072, 1048576)
    PARALLEL_CHOICES = (1, 2, 4, 8, 16, 32, 64)
    PARALLEL_MAX = 64
    REASONING_LEVELS = {LEVELS!r}
    MMPROJ_FILE = {MMPROJ!r}
    DFLASH_FILE = {DFLASH!r}
    _GSQ = "https://huggingface.co/{GSQ_REPO}/resolve/{GSQ_REV}/"
    _UNSLOTH = "https://huggingface.co/{UNSLOTH_REPO}/resolve/{UNSLOTH_REV}/"
    _META = "https://huggingface.co/{META_REPO}/resolve/{META_REV}/"
    _FILES = {{"GSQ-RCO-IQ3_S": {GSQ!r}, "UD-Q4_K_XL": {UD!r}, "INT4-Q4_K": {INT4!r}, "UD-Q5_K_L": {EXT!r},
              "UD-IQ1_S": "Muse-Glimmer-1.5-30B-UD-IQ1_S.gguf", "UD-Q2_K_XL": "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"}}
    _BASE = {{{GSQ!r}: _GSQ, {UD!r}: _UNSLOTH, {EXT!r}: _UNSLOTH, {INT4!r}: _META, {MMPROJ!r}: _GSQ,
             {DFLASH!r}: _GSQ, {DFLASH_INT4!r}: _META, "Muse-Glimmer-1.5-30B-UD-IQ1_S.gguf": _UNSLOTH,
             "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf": "https://www.modelscope.cn/models/x/y/resolve/master/"}}
    _SIZES = {SIZES!r}
    def build_file(build):
        return _FILES[build]
    def files_of(build, vision=True, dflash=True):
        out = [build_file(build)]
        if vision:
            out.append(MMPROJ_FILE)
        if dflash:
            out.append({DFLASH_INT4!r} if build.startswith("INT4") else DFLASH_FILE)
        return out
    def size_of(name):
        return _SIZES.get(name)
    def urls_for(filename, src=None):
        return [_BASE[filename] + filename] if filename in _BASE else []
''')
# A module of another shape (NemoChonk's urls_for takes a source): not read.
FAKE_ODD = textwrap.dedent('''
    FAMILY = "odd"
    TAG = "odd-"
    MAX_CONTEXT = 8192
    PARALLEL_MAX = 1
    REASONING_LEVELS = ("low",)
    def build_file(build):
        return "Odd-A.gguf"
    def files_of(build):
        return ["Odd-A.gguf"]
    def size_of(name):
        return 1
    def urls_for(name, source):
        return [source["base"] + "/" + name]
''')


def run_dump(setup=FAKE_SETUP, glimmer=FAKE_GLIMMER):
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "strata_control"))
        for name, src in (("setup.py", setup), ("strata_control/__init__.py", ""),
                          ("strata_control/glimmer_family.py", glimmer),
                          ("strata_control/odd_family.py", FAKE_ODD)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        out = subprocess.run([sys.executable, "-c", S._DUMP_SCRIPT], cwd=d,
                             capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


class DumpTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dump = run_dump()

    def test_a_family_module_of_the_common_shape_is_read(self):
        self.assertEqual(self.dump["unread"], ["MYSTERY_FAMILIES", "ODD_FAMILIES"])
        g = self.dump["builds"][GLIMMER]
        self.assertEqual((g["kind"], g["title"], g["name"], g["tag"], g["arch"], g["vision"]),
                         ("glimmer", "Meta Muse-Glimmer 1.5 30B", "glimmer", "glimmer-", "muse-glimmer", True))
        self.assertEqual((g["max_context"], g["parallel_max"], g["levels"]), (1048576, 64, list(LEVELS)))
        self.assertEqual(list(g["models"]), ["GSQ-RCO-IQ3_S", "UD-Q4_K_XL", "INT4-Q4_K", "UD-Q5_K_L"])

    def test_a_build_with_a_file_of_no_known_size_or_source_is_left_out(self):
        # UD-IQ1_S has no size, UD-Q2_K_XL is not on Hugging Face.
        self.assertEqual(self.dump["builds"][GLIMMER]["left_out"], ["UD-IQ1_S", "UD-Q2_K_XL"])

    def test_each_file_names_its_repo_revision_and_path(self):
        ud = self.dump["builds"][GLIMMER]["models"]["UD-Q4_K_XL"]
        self.assertEqual((ud["file"], ud["ram_gb"], ud["format"]), (UD, 24, "gguf"))
        self.assertEqual(ud["files"], {
            UD: {"bytes": SIZES[UD], "repo": UNSLOTH_REPO, "revision": UNSLOTH_REV, "path": UD},
            MMPROJ: {"bytes": SIZES[MMPROJ], "repo": GSQ_REPO, "revision": GSQ_REV, "path": MMPROJ},
            DFLASH: {"bytes": SIZES[DFLASH], "repo": GSQ_REPO, "revision": GSQ_REV, "path": DFLASH},
        })

    def test_extended_builds_are_read_and_marked(self):
        models = self.dump["builds"][GLIMMER]["models"]
        self.assertEqual((models["UD-Q5_K_L"]["extended"], models["GSQ-RCO-IQ3_S"]["extended"]), (True, False))


def _convert(dump):
    with patch("config.logger") as log:
        tables = S.catalogue_from_dump(dump)
    return tables, log


class CatalogueTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dump = run_dump()

    def test_conversion(self):
        (families, _, revisions), _ = _convert(copy.deepcopy(self.dump))
        g = families[GLIMMER]
        self.assertEqual((g["title"], g["served"], g["arch"], g["tag"]),
                         ("Meta Muse-Glimmer 1.5 30B", "glimmer", "muse-glimmer", "glimmer-"))
        self.assertTrue(g["own_path"] and g["builds"] and g["shared_dir"] and g["vision"])
        self.assertEqual((g["max_context"], g["parallel_max"], g["efforts"]), (1048576, 64, list(LEVELS)))
        self.assertEqual(list(g["models"]), ["GSQ-RCO-IQ3_S", "UD-Q4_K_XL", "INT4-Q4_K", "UD-Q5_K_L"])
        ud = g["models"]["UD-Q4_K_XL"]
        self.assertEqual((ud["file"], ud["repo"], ud["ram_gb"], ud["companions"]),
                         (UD, UNSLOTH_REPO, 24, [MMPROJ, DFLASH]))
        self.assertEqual(ud["download_gb"], round((SIZES[UD] + SIZES[MMPROJ] + SIZES[DFLASH]) / 1e9, 1))
        self.assertEqual((revisions[UNSLOTH_REPO], revisions[GSQ_REPO], revisions[META_REPO]),
                         (UNSLOTH_REV, GSQ_REV, META_REV))

    def test_a_family_llamaman_does_not_run_yet_is_left_out(self):
        dump = copy.deepcopy(self.dump)
        dump["builds"][GLIMMER]["kind"] = "mystery"
        (families, _, _), log = _convert(dump)
        self.assertNotIn(GLIMMER, families)
        self.assertIn("doesn't run it yet", log.warning.call_args.args[0])

    def test_a_model_file_in_a_repo_subfolder_leaves_the_build_out(self):
        # setup finds the model file by its name in the family folder, where
        # the downloader writes it under its path in the repo.
        dump = copy.deepcopy(self.dump)
        dump["builds"][GLIMMER]["models"]["UD-Q4_K_XL"]["files"][UD]["path"] = "UD-Q4_K_XL/" + UD
        (families, _, _), _ = _convert(dump)
        self.assertNotIn("UD-Q4_K_XL", families[GLIMMER]["models"])
        self.assertIn("GSQ-RCO-IQ3_S", families[GLIMMER]["models"])


class _WithGlimmer(unittest.TestCase):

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

    def folder(self, *names):
        d = os.path.join(self.tmp.name, "strata", GLIMMER)
        os.makedirs(d, exist_ok=True)
        for n in names:
            open(os.path.join(d, n), "wb").close()
        return d


class PlanTests(_WithGlimmer):

    def test_the_plan_fetches_companions_from_their_own_repos(self):
        plan = self.eng.download_plan(f"strata/{GLIMMER}-UD-Q4_K_XL")
        self.assertEqual((plan["repo_id"], plan["filename"], plan["revision"]), (UNSLOTH_REPO, UD, UNSLOTH_REV))
        self.assertEqual(plan["extra_files"], [])
        self.assertEqual(plan["extra_sources"], [
            {"name": MMPROJ, "repo": GSQ_REPO, "revision": GSQ_REV, "path": MMPROJ},
            {"name": DFLASH, "repo": GSQ_REPO, "revision": GSQ_REV, "path": DFLASH},
        ])

    def test_companions_in_the_models_repo_are_extra_files(self):
        plan = self.eng.download_plan(f"strata/{GLIMMER}-GSQ-RCO-IQ3_S")
        self.assertEqual((plan["repo_id"], plan["filename"]), (GSQ_REPO, GSQ))
        self.assertEqual((plan["extra_files"], plan["extra_sources"]), ([MMPROJ, DFLASH], []))
        mixed = self.eng.download_plan(f"strata/{GLIMMER}-INT4-Q4_K")
        self.assertEqual((mixed["extra_files"], [s["name"] for s in mixed["extra_sources"]]),
                         ([DFLASH_INT4], [MMPROJ]))

    def test_builds_share_the_family_folder(self):
        a = self.eng.download_plan(f"strata/{GLIMMER}-UD-Q4_K_XL")
        b = self.eng.download_plan(f"strata/{GLIMMER}-UD-Q5_K_L")
        self.assertEqual(a["dest_path"], b["dest_path"])
        self.assertTrue(a["dest_path"].endswith(os.path.join("strata", GLIMMER)))

    def test_the_download_endpoint_passes_the_sources(self):
        from flask import Flask

        import api.engines as engines_api
        app = Flask(__name__)
        app.register_blueprint(engines_api.bp)
        with patch("config.MODELS_DIR", self.tmp.name), patch("config.STRATA_ENABLED", True), \
                patch("api.engines.get_vendor", return_value="cuda"), \
                patch("api.downloads.start_download", return_value=({"id": "d"}, None, 201)) as start:
            resp = app.test_client().post("/api/engines/strata/download",
                                          json={"model": f"strata/{GLIMMER}-UD-Q4_K_XL"})
        self.assertEqual(resp.status_code, 201)
        self.assertEqual([s["name"] for s in start.call_args.kwargs["extra_sources"]], [MMPROJ, DFLASH])

    def test_companions_are_not_models(self):
        self.assertTrue(S.is_companion_file("/m/" + MMPROJ))
        self.assertTrue(S.is_companion_file("/m/" + DFLASH_INT4))
        self.assertIsNone(S.model_for_file("/m/" + MMPROJ))
        self.assertEqual(S.model_for_file("/m/" + UD), (GLIMMER, "UD-Q4_K_XL"))


class LaunchTests(_WithGlimmer):

    MODEL = f"strata/{GLIMMER}-UD-Q4_K_XL"

    def env(self, opts):
        with patch.object(self.eng, "needs_reinstall", return_value=False), \
                patch.object(self.eng, "_shard_volumes", return_value={}):
            return self.eng.environment(self.MODEL, opts)

    def test_setup_gets_parallel_pictures_and_drafting(self):
        opts, err = self.eng.parse_options({"strata_parallel": "16", "strata_vision": "cpu",
                                            "strata_mtp": "off", "ctx_size": 1048576}, self.MODEL)
        self.assertIsNone(err)
        env = self.env({**opts, "ctx_size": 1048576})
        self.assertEqual({k: env[k] for k in ("FAMILY", "MODEL", "CONTEXT", "VISION", "PARALLEL", "PARALLEL_SETUP", "MTP")},
                         {"FAMILY": GLIMMER, "MODEL": "UD-Q4_K_XL", "CONTEXT": "1048576", "VISION": "cpu",
                          "PARALLEL": "16", "PARALLEL_SETUP": "1", "MTP": "off"})
        self.assertNotIn("TAG", env)        # its tag is glimmer-: the entry script's default
        # setup plans its memory for the slots: a new count sets up again
        self.assertEqual(self.eng.setup_settings(self.MODEL, opts)["parallel"], 16)
        self.assertIn('[ -n "${PARALLEL_SETUP:-}" ]; then set -- "$@" --parallel "$PARALLEL"', S.ENTRY_SCRIPT)

    def test_the_family_folder_is_mounted_whole(self):
        d = self.folder(UD, MMPROJ, DFLASH)
        with patch("config.MODELS_DIR", self.tmp.name), patch.object(S, "model_download", return_value=None):
            vols = self.eng._shard_volumes(self.MODEL, {})
            self.assertIsNone(self.eng.launch_blocker(self.MODEL))
            self.assertEqual(list(vols), [S._host_path_for_models_subdir(d)])
        self.assertEqual([v["bind"] for v in vols.values()], [S.GGUF_MOUNT])

    def test_a_build_without_its_companions_is_refused(self):
        d = self.folder(UD, MMPROJ)
        with patch.object(S, "model_download", return_value=None):
            self.assertIn(DFLASH, self.eng.launch_blocker(os.path.join(d, UD)))

    def test_parallel_is_capped_at_the_familys_limit(self):
        _, err = self.eng.parse_options({"strata_parallel": "65"}, self.MODEL)
        self.assertEqual(err, "strata_parallel must be a whole number from 1 to 64")
        self.assertEqual(self.eng.max_concurrency_for({"strata_parallel": 64}, self.MODEL), 64)

    def test_the_thinking_levels_are_the_familys(self):
        self.assertEqual(self.eng.thinking_levels(self.MODEL), LEVELS)

    def test_context_up_to_1m(self):
        _, err = self.eng.parse_options({"ctx_size": 2097152}, self.MODEL)
        self.assertIn("1048576", err)
        entry = next(m for m in self.eng.virtual_models() if m["path"] == "/strata/glimmer-UD-Q4_K_XL")
        # (a Flash-Next entry keeps max_context None: its form reads the choices)
        self.assertEqual((entry["max_context"], entry["context_choices"][-1]), (1048576, 1048576))
        self.assertEqual(entry["parallel_max"], 64)
        # Flash-Next's menu stops at 512K
        qwen = next(m for m in self.eng.virtual_models() if m["family"] == "qwen")
        self.assertEqual(qwen["context_choices"][-1], 524288)

    def test_the_expert_type_check_is_skipped(self):
        d = self.folder(UD, MMPROJ, DFLASH)
        with patch.object(S, "model_download", return_value=None), \
                patch.object(S, "unsupported_expert_types", return_value={1: ["Q3_K"]}) as check:
            self.assertIsNone(self.eng.launch_blocker(os.path.join(d, UD)))
        check.assert_not_called()

    def test_the_served_name_is_the_tag_and_build(self):
        self.assertEqual(S.setup_tag(GLIMMER, "UD-Q4_K_XL"), "glimmer-ud-q4_k_xl")
        self.assertEqual(self.eng.upstream_model_name(self.MODEL), "glimmer-ud-q4_k_xl")

    def test_drafting_is_a_choice(self):
        self.assertEqual(S.family_options(GLIMMER, "UD-Q4_K_XL"),
                         {"strata_mtp": {"values": ["", "auto", "on", "off"], "default": ""}})


if __name__ == "__main__":
    unittest.main()
