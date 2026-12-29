# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""NemoChonk-Nano-95B-A7B on Strata 0.2.44+ (#229): NEMOCHONK_FAMILIES, read
from strata_control/nemochonk_family.py. Its urls_for(name, source) needs a
source; sources_for_file(name) picks it (CHiPS-Abliterated packs from
Kujirachan's repo, GSQ-RCO GGUFs from ISTA-DASLab's, the rest from Strata's
own). A CHiPS pack is held under the official pack's name in its repo, so it
is saved under its own name. The tokenizer files sit in the repo's
tokenizer/ folder and setup reads them from <folder>/tokenizer/."""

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

NEMO = "nemochonk"
OFFICIAL = "strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata"
GSQ_REPO, GSQ_REV = "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF", "e9144389"
CHIPS_REPO, CHIPS_REV = "Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata", "4df19563"
ULTRA = "NemoChonk-Nano-95B-A7B-Ultra.strata"
CHIPS = "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata"
GSQ = "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"
VISION = "NemoChonk-Nano-95B-A7B-Vision.strata"
DMTP5 = "NemoChonk-Nano-95B-A7B-DMTP5.strata"
TOKENIZER = ["tokenizer/tekken.json", "tokenizer/chat_template.jinja"]
SIZES = {ULTRA: 50_699_124_736, CHIPS: 50_699_124_736, GSQ: 39_965_122_144,
         VISION: 1_742_110_720, DMTP5: 1_075_544_064}

# Upstream's shape at the time of writing, trimmed (terminal/setup.py and
# strata_control/nemochonk_family.py).
FAKE_SETUP = textwrap.dedent('''
    FAMILIES = {"qwen": {"title": "Q", "name": "q", "hf": "https://h/a/resolve/r/{q}/",
                         "file": "Q-{q}-0000{i}-of-00002.gguf"}}
    MODELS = {"IQ2_XS": {"download_gb": 68.0, "ram_gb": 48, "families": ("qwen",)}}
    HF_REVISIONS = {"a": "r"}
    NEMOCHONK_FAMILIES = {"nemochonk": {
        "title": "Mistral 5 Nano NemoChonk-Nano-95B-A7B", "tag": "nemochonk-", "name": "nemochonk",
        "arch": "nemochonk", "nemochonk": True, "vision": True,
        "models": {"GSQ-RCO-IQ3_S": {"ram_gb": 16, "format": "gguf"}, "Ultra": {"ram_gb": 16},
                   "CHiPS-Ultra": {"ram_gb": 16}},
        "legacy_models": {"Q4_K_M": {"ram_gb": 16, "format": "gguf"}}}}
''')
FAKE_NEMO = textwrap.dedent(f'''
    FAMILY = "nemochonk"
    TAG = "nemochonk-"
    MAX_CONTEXT = 1048576
    PARALLEL_MAX = 1
    REASONING_LEVELS = ("low", "high", "max")
    VISION_FILE = {VISION!r}
    DMTP5_FILE = {DMTP5!r}
    TOKENIZER_DIR = "tokenizer"
    TOKENIZER_NEEDED = ("tekken.json", "chat_template.jinja")
    TOKENIZER_FILES = {{"tekken.json": (33528416, ""), "chat_template.jinja": (3117, ""),
                       "tokenizer_config.json": (237, "")}}
    _BUILD = {{"GSQ-RCO-IQ3_S": {GSQ!r}, "Ultra": {ULTRA!r}, "CHiPS-Ultra": {CHIPS!r}}}
    _SIZES = {SIZES!r}
    def build_file(build="Ultra"):
        return _BUILD[build]
    def files_of(build=None, vision=True, dmtp5=False):
        return [_BUILD[build]] + ([VISION_FILE] if vision else []) + ([DMTP5_FILE] if dmtp5 else [])
    def size_of(name):
        return _SIZES.get(name)
    def sources():
        return [{{"kind": "http", "base": "https://huggingface.co/{OFFICIAL}/resolve/main", "files": {{}}}},
                {{"kind": "http", "base": "https://www.modelscope.cn/models/x/resolve/master", "files": {{}}}}]
    def gsqrco_sources():
        return [{{"kind": "http", "base": "https://huggingface.co/{GSQ_REPO}/resolve/{GSQ_REV}", "files": {{}}}}]
    def chips_sources():
        return [{{"kind": "http", "base": "https://huggingface.co/{CHIPS_REPO}/resolve/{CHIPS_REV}", "files": {{}}}}]
    def sources_for_file(name):
        if "CHiPS" in name:
            return chips_sources()
        if "GSQ-RCO" in name:
            return gsqrco_sources()
        return sources()
    def urls_for(name, source):
        remote = name.replace("CHiPS-Abliterated-", "")      # the CHiPS repo keeps the official names
        if name in TOKENIZER_FILES:
            remote = TOKENIZER_DIR + "/" + name
        return [source["base"] + "/" + remote]
''')


def run_dump():
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "strata_control"))
        for name, src in (("setup.py", FAKE_SETUP), ("strata_control/__init__.py", ""),
                          ("strata_control/nemochonk_family.py", FAKE_NEMO)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        out = subprocess.run([sys.executable, "-c", S._DUMP_SCRIPT], cwd=d,
                             capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


class DumpTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dump = run_dump()

    def test_each_file_comes_from_the_source_upstream_picks_for_it(self):
        self.assertEqual(self.dump["unread"], [])
        n = self.dump["builds"][NEMO]
        self.assertEqual((n["kind"], n["max_context"], n["parallel_max"], n["levels"]),
                         ("nemochonk", 1048576, 1, ["low", "high", "max"]))
        self.assertEqual(list(n["models"]), ["GSQ-RCO-IQ3_S", "Ultra", "CHiPS-Ultra"])
        self.assertEqual(n["left_out"], ["Q4_K_M"])              # a community build
        files = {b: m["files"] for b, m in n["models"].items()}
        self.assertEqual(files["CHiPS-Ultra"][CHIPS],
                         {"bytes": SIZES[CHIPS], "repo": CHIPS_REPO, "revision": CHIPS_REV, "path": ULTRA})
        self.assertEqual((files["GSQ-RCO-IQ3_S"][GSQ]["repo"], files["GSQ-RCO-IQ3_S"][VISION]["repo"]),
                         (GSQ_REPO, OFFICIAL))
        self.assertEqual(files["Ultra"][ULTRA], {"bytes": SIZES[ULTRA], "repo": OFFICIAL, "revision": "main",
                                                 "path": ULTRA})

    def test_the_drafter_and_the_tokenizer_come_with_each_build(self):
        for b, m in self.dump["builds"][NEMO]["models"].items():
            self.assertEqual(list(m["files"])[1:], [VISION, DMTP5, *TOKENIZER], b)
            self.assertEqual(m["files"]["tokenizer/tekken.json"],
                             {"bytes": 33528416, "repo": OFFICIAL, "revision": "main", "path": "tokenizer/tekken.json"})


class _WithNemo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._saved = (copy.deepcopy(S.FAMILIES), copy.deepcopy(S.SIZES), dict(S.HF_REVISIONS))
        cls.dump = run_dump()
        with patch("config.logger"):
            S._apply_catalogue(*S.catalogue_from_dump(cls.dump))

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
        d = os.path.join(self.tmp.name, "strata", NEMO)
        for n in names:
            os.makedirs(os.path.dirname(os.path.join(d, n)), exist_ok=True)
            open(os.path.join(d, n), "wb").close()
        return d


class CatalogueTests(_WithNemo):

    def test_every_build_is_offered_with_its_companions(self):
        self.assertEqual(list(S.FAMILIES[NEMO]["models"]), ["GSQ-RCO-IQ3_S", "Ultra", "CHiPS-Ultra"])
        self.assertEqual(S.companion_files(NEMO, "CHiPS-Ultra"), [VISION, DMTP5, *TOKENIZER])

    def test_a_file_in_a_folder_is_kept_only_where_its_repo_keeps_it(self):
        for name in ("tok/tekken.json", "../tekken.json"):
            dump = copy.deepcopy(self.dump)
            files = dump["builds"][NEMO]["models"]["Ultra"]["files"]
            files[name] = {**files.pop("tokenizer/tekken.json"), "path": "tokenizer/tekken.json"}
            if name.startswith(".."):
                files[name]["path"] = name
            with patch("config.logger") as log:
                fams, _, _ = S.catalogue_from_dump(dump)
            self.assertNotIn("Ultra", fams[NEMO]["models"], name)
            self.assertIn("unexpected entry", str(log.warning.call_args_list))

    def test_companions_are_not_models(self):
        for name in (VISION, DMTP5):
            self.assertTrue(S.is_companion_file("/m/" + name), name)
        self.assertEqual(S.model_for_file("/m/" + CHIPS), (NEMO, "CHiPS-Ultra"))
        self.assertEqual(S.model_for_file("/m/" + ULTRA), (NEMO, "Ultra"))


class PlanTests(_WithNemo):

    def test_an_official_build_comes_from_strata_engines_repo(self):
        plan = self.eng.download_plan(f"strata/{NEMO}-Ultra")
        self.assertEqual((plan["repo_id"], plan["revision"], plan["filename"]), (OFFICIAL, "main", ULTRA))
        self.assertEqual((plan["extra_files"], plan["extra_sources"]), ([VISION, DMTP5, *TOKENIZER], []))
        self.assertEqual(plan.get("filename_path", ""), "")

    def test_a_gsq_rco_build_takes_the_rest_from_strata_engines_repo(self):
        plan = self.eng.download_plan(f"strata/{NEMO}-GSQ-RCO-IQ3_S")
        self.assertEqual((plan["repo_id"], plan["revision"], plan["filename"], plan["extra_files"]),
                         (GSQ_REPO, GSQ_REV, GSQ, []))
        self.assertEqual([(s["name"], s["repo"], s["revision"], s["path"]) for s in plan["extra_sources"]],
                         [(VISION, OFFICIAL, "main", VISION), (DMTP5, OFFICIAL, "main", DMTP5),
                          *((t, OFFICIAL, "main", t) for t in TOKENIZER)])

    def test_a_chips_build_is_saved_under_its_own_name(self):
        plan = self.eng.download_plan(f"strata/{NEMO}-CHiPS-Ultra")
        self.assertEqual((plan["repo_id"], plan["revision"], plan["filename"], plan["filename_path"]),
                         (CHIPS_REPO, CHIPS_REV, CHIPS, ULTRA))
        self.assertEqual([s["repo"] for s in plan["extra_sources"]], [OFFICIAL] * 4)
        self.assertTrue(plan["dest_path"].endswith(os.path.join("strata", NEMO)))

    def test_the_download_endpoint_passes_the_model_files_path(self):
        from flask import Flask

        import api.engines as engines_api
        app = Flask(__name__)
        app.register_blueprint(engines_api.bp)
        with patch("config.STRATA_ENABLED", True), patch("api.engines.get_vendor", return_value="cuda"), \
                patch("api.downloads.start_download", return_value=({"id": "d"}, None, 201)) as start:
            resp = app.test_client().post("/api/engines/strata/download", json={"model": f"strata/{NEMO}-CHiPS-Ultra"})
        self.assertEqual(resp.status_code, 201)
        self.assertEqual((start.call_args.args[1], start.call_args.kwargs["filename_path"]), (CHIPS, ULTRA))


class LaunchTests(_WithNemo):

    MODEL = f"strata/{NEMO}-CHiPS-Ultra"

    def test_one_request_at_a_time_from_the_familys_folder(self):
        d = self.folder(CHIPS, VISION, DMTP5, *TOKENIZER)
        self.assertIsNone(self.eng.launch_blocker(self.MODEL))
        _, err = self.eng.parse_options({"strata_parallel": "2"}, self.MODEL)
        self.assertEqual(err, "strata_parallel must be a whole number from 1 to 1")
        opts, _ = self.eng.parse_options({}, self.MODEL)
        with patch.object(self.eng, "needs_reinstall", return_value=False):
            env = self.eng.environment(self.MODEL, opts)
        self.assertEqual((env["FAMILY"], env["MODEL"], env["GGUF_DIR"]), (NEMO, "CHiPS-Ultra", S.GGUF_MOUNT))
        self.assertNotIn("PARALLEL_SETUP", env)
        self.assertEqual(list(self.eng._shard_volumes(self.MODEL, {})), [S._host_path_for_models_subdir(d)])
        self.assertEqual(self.eng.upstream_model_name(self.MODEL), "nemochonk-chips-ultra")

    def test_a_build_without_its_tokenizer_is_refused(self):
        d = self.folder(CHIPS, VISION, DMTP5)
        self.assertIn("tokenizer/tekken.json", self.eng.launch_blocker(os.path.join(d, CHIPS)))

    def test_drafting_is_dmtp5(self):
        self.assertEqual(S.family_options(NEMO, "Ultra"),
                         {"strata_mtp": {"values": ["", "auto", "on", "off"], "default": ""}})

    def test_strata_reads_xhigh_as_max(self):
        # NemoChonk's levels are low, high and max; Strata takes xhigh as max.
        self.assertEqual(self.eng.thinking_levels(self.MODEL), ("low", "high", "xhigh"))


if __name__ == "__main__":
    unittest.main()
