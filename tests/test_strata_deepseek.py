# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""DeepSeek-V4.1-Flash-1214 on Strata 0.2.44+ (#229): DSV41_FAMILIES, read
from strata_control/dsv41_family.py. Each build is five GGUF shards plus the
DSpark-3 drafter and the picture reader, from ISTA-DASLab's repo at main, and
an Engram table in one of the formats upstream has a source for, picked at
download: IQ4_NL (ISTA-DASLab's GGUF) or MXFP8 (the last two safetensors of
deepseek-ai's repo). Setup uses whichever is in the folder. Its tag
(deepseek-v4.1-flash-) is not its family key (deepseek41): the run config
and the served name follow the tag."""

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

DS = "deepseek41"
BUILD = "GSQ-RCO-IQ1_S"
MODEL = f"strata/{DS}-{BUILD}"
GSQ_REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
OFFICIAL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
SHARDS = [f"DeepSeek-V4.1-Flash-1214-{BUILD}-0000{i}-of-00005.gguf" for i in range(1, 6)]
IQ4 = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
Q8 = "DeepSeek-V4.1-Flash-1214-Engram-Q8_0.gguf"
S47, S48 = "model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"
DSPARK = "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
MMPROJ = "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
SIZES = {SHARDS[0]: 5_779_749, SHARDS[1]: 20_674_880_256, SHARDS[2]: 19_119_145_088,
         SHARDS[3]: 39_443_632_000, SHARDS[4]: 24_596_993_728, IQ4: 110_595_290_720,
         Q8: 108_233_175_859, DSPARK: 8_506_280_032, MMPROJ: 518_043_616}
MXFP8_GIB = 189.12
BASE = sum(SIZES[n] for n in [*SHARDS, DSPARK, MMPROJ])
MXFP8 = round(MXFP8_GIB * 2 ** 30)      # upstream has no size for each shard, only the table's

# Upstream's shape at the time of writing, trimmed (terminal/setup.py and
# strata_control/dsv41_family.py).
FAKE_SETUP = textwrap.dedent('''
    FAMILIES = {"qwen": {"title": "Q", "name": "q", "hf": "https://h/a/resolve/r/{q}/",
                         "file": "Q-{q}-0000{i}-of-00002.gguf"}}
    MODELS = {"IQ2_XS": {"download_gb": 68.0, "ram_gb": 48, "families": ("qwen",)}}
    HF_REVISIONS = {"a": "r"}
    DSV41_FAMILIES = {"deepseek41": {
        "title": "DeepSeek-V4.1-Flash-1214", "tag": "deepseek-v4.1-flash-", "name": "deepseek41",
        "arch": "deepseek41", "dsv41": True, "vision": True,
        "models": {"GSQ-RCO-IQ1_S": {"ram_gb": 64, "format": "gguf"}}, "legacy_models": {}}}
''')
FAKE_DSV41 = textwrap.dedent(f'''
    FAMILY = "deepseek41"
    TAG = "deepseek-v4.1-flash-"
    MAX_CONTEXT = 1048576
    PARALLEL_MAX = 8
    REASONING_LEVELS = ("none", "low", "medium", "high", "max")
    ENGRAM_IQ4_FILE = {IQ4!r}
    ENGRAM_Q8_FILE = {Q8!r}
    ENGRAM_SAFETENSORS_SHARDS = ({S47!r}, {S48!r})
    ENGRAM_MXFP8_GIB = {MXFP8_GIB!r}
    _SHARDS = {SHARDS!r}
    _SIZES = {SIZES!r}
    def build_file(build):
        return _SHARDS[0]
    def files_of(build, *, vision=True, dspark=True, engram="iq4_nl"):
        engrams = {{"iq4_nl": [ENGRAM_IQ4_FILE], "q8_0": [ENGRAM_Q8_FILE],
                   "mxfp8": list(ENGRAM_SAFETENSORS_SHARDS), "bf16": list(ENGRAM_SAFETENSORS_SHARDS), None: []}}
        return list(_SHARDS) + engrams[engram] + ([{DSPARK!r}] if dspark else []) + ([{MMPROJ!r}] if vision else [])
    def size_of(name):
        return _SIZES.get(name)
    def urls_for(name):
        if name == ENGRAM_Q8_FILE:
            return []                                   # no source publishes it
        if name in ENGRAM_SAFETENSORS_SHARDS:
            return ["https://huggingface.co/{OFFICIAL}/resolve/main/" + name]
        return ["https://huggingface.co/{GSQ_REPO}/resolve/main/" + name]
''')


def run_dump():
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "strata_control"))
        for name, src in (("setup.py", FAKE_SETUP), ("strata_control/__init__.py", ""),
                          ("strata_control/dsv41_family.py", FAKE_DSV41)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        out = subprocess.run([sys.executable, "-c", S._DUMP_SCRIPT], cwd=d,
                             capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


class DumpTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dump = run_dump()

    def test_each_engram_format_with_a_source_is_read(self):
        d = self.dump["builds"][DS]
        self.assertEqual((d["kind"], d["tag"], d["max_context"], d["parallel_max"]),
                         ("dsv41", "deepseek-v4.1-flash-", 1048576, 8))
        b = d["models"][BUILD]
        self.assertEqual(list(b["files"]), [*SHARDS, DSPARK, MMPROJ])
        self.assertEqual(b["engram_default"], "iq4_nl")
        self.assertEqual(b["engrams"], {      # Q8_0: no source; BF16: the same files as MXFP8
            "iq4_nl": {"bytes": SIZES[IQ4], "files": {IQ4: {"bytes": SIZES[IQ4], "repo": GSQ_REPO,
                                                            "revision": "main", "path": IQ4}}},
            "mxfp8": {"bytes": MXFP8, "files": {n: {"bytes": None, "repo": OFFICIAL, "revision": "main", "path": n}
                                                for n in (S47, S48)}}})


class _WithDeepSeek(unittest.TestCase):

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
        d = os.path.join(self.tmp.name, "strata", DS)
        os.makedirs(d, exist_ok=True)
        for n in names:
            open(os.path.join(d, n), "wb").close()
        return d


class CatalogueTests(_WithDeepSeek):

    def test_deepseek_runs_with_its_engram_formats(self):
        m = S.FAMILIES[DS]["models"][BUILD]
        self.assertEqual((m["engrams"], m["engram_default"]), ({"iq4_nl": [IQ4], "mxfp8": [S47, S48]}, "iq4_nl"))
        self.assertEqual(m["download_gb"], round((BASE + SIZES[IQ4]) / 1e9, 1))
        self.assertEqual(S.companion_files(DS, BUILD), [*SHARDS[1:], DSPARK, MMPROJ])
        for name in (IQ4, S47, DSPARK):
            self.assertTrue(S.is_companion_file("/m/" + name), name)

    def test_the_library_offers_each_format_with_its_download_size(self):
        entry = next(e for e in self.eng.virtual_models() if e["family"] == DS)
        self.assertEqual(entry["engrams"], [{"id": "iq4_nl", "download_gb": round((BASE + SIZES[IQ4]) / 1e9, 1)},
                                            {"id": "mxfp8", "download_gb": round((BASE + MXFP8) / 1e9, 1)}])


class PlanTests(_WithDeepSeek):

    def test_iq4_nl_by_default(self):
        plan = self.eng.download_plan(MODEL)
        self.assertEqual((plan["repo_id"], plan["revision"], plan["filename"]), (GSQ_REPO, "main", SHARDS[0]))
        self.assertEqual((plan["extra_files"], plan["extra_sources"]), ([*SHARDS[1:], DSPARK, MMPROJ, IQ4], []))
        self.assertEqual(plan["download_gb"], round((BASE + SIZES[IQ4]) / 1e9, 1))

    def test_mxfp8_from_deepseeks_repo(self):
        plan = self.eng.download_plan(MODEL, engram="mxfp8")
        self.assertEqual(plan["extra_files"], [*SHARDS[1:], DSPARK, MMPROJ])
        self.assertEqual([(s["name"], s["repo"], s["revision"], s["path"]) for s in plan["extra_sources"]],
                         [(S47, OFFICIAL, "main", S47), (S48, OFFICIAL, "main", S48)])
        self.assertEqual(plan["download_gb"], round((BASE + MXFP8) / 1e9, 1))

    def test_a_format_without_a_source_is_not_downloadable(self):
        self.assertIsNone(self.eng.download_plan(MODEL, engram="q8_0"))

    def _post(self, body):
        from flask import Flask

        import api.engines as engines_api
        app = Flask(__name__)
        app.register_blueprint(engines_api.bp)
        with patch("config.STRATA_ENABLED", True), patch("api.engines.get_vendor", return_value="cuda"), \
                patch("api.downloads.start_download", return_value=({"id": "d"}, None, 201)) as start:
            resp = app.test_client().post("/api/engines/strata/download", json=body)
        return resp, start

    def test_the_download_endpoint_takes_the_format(self):
        resp, start = self._post({"model": MODEL, "engram": "mxfp8"})
        self.assertEqual(resp.status_code, 201)
        self.assertEqual([s["name"] for s in start.call_args.kwargs["extra_sources"]], [S47, S48])
        resp, start = self._post({"model": MODEL, "engram": "q8_0"})
        self.assertEqual((resp.status_code, resp.get_json()["error"]), (400, "engram must be one of iq4_nl, mxfp8"))
        start.assert_not_called()


class LaunchTests(_WithDeepSeek):

    def test_the_engram_beside_it_is_either_format(self):
        d = self.folder(*SHARDS, DSPARK, MMPROJ)
        self.assertIn(IQ4, self.eng.launch_blocker(os.path.join(d, SHARDS[0])))
        open(os.path.join(d, S47), "wb").close()
        self.assertIn(IQ4, self.eng.launch_blocker(os.path.join(d, SHARDS[0])))    # half of MXFP8
        open(os.path.join(d, S48), "wb").close()
        self.assertIsNone(self.eng.launch_blocker(os.path.join(d, SHARDS[0])))
        for n in (S47, S48):
            os.remove(os.path.join(d, n))
        open(os.path.join(d, IQ4), "wb").close()
        self.assertIsNone(self.eng.launch_blocker(os.path.join(d, SHARDS[0])))

    def test_setup_plans_up_to_eight_requests_under_its_tag(self):
        opts, err = self.eng.parse_options({"strata_parallel": "4"}, MODEL)
        self.assertIsNone(err)
        with patch.object(self.eng, "needs_reinstall", return_value=False), \
                patch.object(self.eng, "_shard_volumes", return_value={}):
            env = self.eng.environment(MODEL, opts)
        self.assertEqual({k: env[k] for k in ("FAMILY", "MODEL", "TAG", "PARALLEL", "PARALLEL_SETUP")},
                         {"FAMILY": DS, "MODEL": BUILD, "TAG": "deepseek-v4.1-flash-", "PARALLEL": "4",
                          "PARALLEL_SETUP": "1"})
        self.assertIn('prefix="${TAG:-$FAMILY-}"', S.ENTRY_SCRIPT)
        _, err = self.eng.parse_options({"strata_parallel": "9"}, MODEL)
        self.assertEqual(err, "strata_parallel must be a whole number from 1 to 8")

    def test_the_served_name_follows_the_tag(self):
        self.assertEqual(self.eng.upstream_model_name(MODEL), "deepseek-v4.1-flash-gsq-rco-iq1_s")

    def test_setups_are_told_by_the_tag(self):
        # The run config, the pack and the setup fingerprint (and the cleanup
        # of what a deleted model's setup left) go by setup's own name.
        self.assertEqual(S.setup_tag(DS, BUILD), "deepseek-v4.1-flash-gsq-rco-iq1_s")
        line = next(x for x in S.ENTRY_SCRIPT.splitlines() if x.startswith('case "$FAMILY" in qwen)'))
        out = subprocess.run(
            ["sh", "-c", f'FAMILY={DS} TAG=deepseek-v4.1-flash- MODEL={BUILD}; {line}; '
                         '''printf '%s%s' "$prefix" "$MODEL" | tr 'A-Z' 'a-z' '''],
            capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout, S.setup_tag(DS, BUILD))

    def test_levels_and_drafting(self):
        self.assertEqual(self.eng.thinking_levels(MODEL), ("low", "medium", "high", "xhigh"))
        self.assertEqual(S.family_options(DS, BUILD), {"strata_mtp": {"values": ["", "auto", "off"], "default": ""}})


if __name__ == "__main__":
    unittest.main()
