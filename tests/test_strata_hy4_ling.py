# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Hy4-Flash and Ling-3.2-Air on Strata: setup.py keeps each in a table of its
own (HY4_FAMILIES, LING32_FAMILIES) with its files listed by name and the URLs
it fetches each from. Hy4-Flash's builds share one 68 GB Engram file, so a
family's builds live in one folder; Ling-3.2-Air's model is held in two parts
on Hugging Face, which the downloader joins."""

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

HY4, LING = "hy4-flash", "ling-3.2-air"
HY4_REPO, LING_REPO = "strata-engine/Hy4-Flash-Strata", "strata-engine/Ling-3.2-Air-Strata"
ENGRAM = "Hy4-Flash-Engram-Q8.strata"
LING_FILE = "Ling-3.2-Air-SQ-96.strata"
LING_PARTS = [LING_FILE + ".part-aa", LING_FILE + ".part-ab"]

# Upstream's shape at the time of writing, trimmed (terminal/setup.py,
# strata_control/hy4_family.py and ling32_family.py).
FAKE_SETUP = textwrap.dedent('''
    FAMILIES = {"qwen": {"title": "Q", "name": "q", "hf": "https://h/a/resolve/r/{q}/",
                         "file": "Q-{q}-0000{i}-of-00002.gguf"}}
    MODELS = {"IQ2_XS": {"download_gb": 68.0, "ram_gb": 48, "families": ("qwen",)}}
    HF_REVISIONS = {"a": "r"}
    from strata_control import hy4_family, ling32_family
    HY4_FAMILIES = {"hy4-flash": {"title": "Tencent Hy4-Flash", "name": "hy4-flash", "tag": "hy4-flash-",
                                  "arch": "hy4flash", "hy4": True,
                                  "models": {"SQ-64": {"ram_gb": 62}, "SQ-128": {"ram_gb": 114},
                                             "Q4_K_M_MTP_Q8_0": {"ram_gb": 128}}}}
    LING32_FAMILIES = {"ling-3.2-air": {"title": "inclusionAI Ling-3.2-Air", "name": "ling-3.2-air",
                                        "tag": "ling-3.2-air-", "arch": "ling32", "ling32": True,
                                        "models": {"SQ-96": {"ram_gb": 16}}}}
''')
FAKE_HY4 = textwrap.dedent('''
    BASE = "https://huggingface.co/strata-engine/Hy4-Flash-Strata/resolve/main"
    ENGRAM_FILE = "Hy4-Flash-Engram-Q8.strata"
    VISION_FILE = "Hy4-Flash-Vision.strata"
    CONTEXTS = [8192, 32768, 65536, 131072]
    FILES = {"Hy4-Flash-SQ-64.strata": (62030467072, ""), "Hy4-Flash-SQ-128.strata": (113654603776, ""),
             ENGRAM_FILE: (67584905216, ""), VISION_FILE: (934092800, "")}
    def build_file(b):
        return {"SQ-64": "Hy4-Flash-SQ-64.strata", "SQ-128": "Hy4-Flash-SQ-128.strata"}[b]
    def sources():
        return [{"kind": "http", "base": BASE, "files": {}}]
    def urls_for(name, src):
        return [src["base"] + "/" + name]
''')
FAKE_LING = textwrap.dedent('''
    BASE = "https://huggingface.co/strata-engine/Ling-3.2-Air-Strata/resolve/main"
    MODEL_FILE = "Ling-3.2-Air-SQ-96.strata"
    MTP_FILE = "Ling-3.2-Air-MTP.strata"
    VISION_FILE = "Ling-3.2-Air-Vision.strata"
    MAX_CONTEXT = 262144
    THINKING = ("off", "on")
    DEFAULT_THINKING = "off"
    MTP_MODES = ("auto", "on", "off")
    DEFAULT_MTP_MODE = "auto"
    TIERS = ("auto", "A", "B", "C")
    FILES = {MODEL_FILE: (86845456384, "a"), MTP_FILE: (990724096, "b"), VISION_FILE: (869351424, "c")}
    def sources():
        return [{"kind": "http-parts", "base": BASE, "files": {}}]
    def urls_for(name, src):
        if name == MODEL_FILE:
            return [src["base"] + "/" + name + ".part-aa", src["base"] + "/" + name + ".part-ab"]
        return [src["base"] + "/" + name]
''')


def run_dump(setup=FAKE_SETUP, hy4=FAKE_HY4, ling=FAKE_LING):
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "strata_control"))
        for name, src in (("setup.py", setup), ("strata_control/__init__.py", ""),
                          ("strata_control/hy4_family.py", hy4),
                          ("strata_control/ling32_family.py", ling)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        out = subprocess.run([sys.executable, "-c", S._DUMP_SCRIPT], cwd=d,
                             capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


class DumpTests(unittest.TestCase):

    def test_the_dump_reads_both_tables(self):
        dump = run_dump()
        self.assertEqual(dump["unread"], [])
        hy4 = dump["files"][HY4]
        self.assertEqual(list(hy4["models"]), ["SQ-64", "SQ-128"])        # the GGUF build stays out
        self.assertEqual((hy4["companions"], hy4["vision"], hy4["max_context"]), ([ENGRAM], False, 131072))
        ling = dump["files"][LING]
        self.assertEqual(ling["files"][LING_FILE]["paths"], LING_PARTS)
        self.assertEqual(ling["options"]["strata_tier"], {"values": ["auto", "A", "B", "C"], "default": "auto"})

    def test_a_table_of_another_shape_is_named_unread(self):
        dump = run_dump(ling="")
        self.assertEqual(dump["unread"], ["LING32_FAMILIES"])
        self.assertIn(HY4, dump["files"])

    def test_conversion(self):
        families, _, revisions = S.catalogue_from_dump(run_dump())
        hy4, ling = families[HY4], families[LING]
        self.assertEqual((hy4["repo"], revisions[HY4_REPO]), (HY4_REPO, "main"))
        self.assertTrue(hy4["own_path"] and hy4["hy4"] and hy4["shared_dir"])
        self.assertEqual((hy4["companions"], hy4["joins"], hy4["options"]), ([ENGRAM], {}, {}))
        self.assertEqual(hy4["models"]["SQ-64"]["download_gb"], round((62030467072 + 67584905216) / 1e9, 1))
        self.assertEqual(ling["joins"], {LING_FILE: LING_PARTS})
        self.assertTrue(ling["vision"])
        self.assertEqual((ling["max_context"], ling["parallel_max"]), (262144, 1))

    def test_a_file_under_another_name_leaves_the_family_out(self):
        dump = run_dump()
        dump["files"][HY4]["files"][ENGRAM]["paths"] = ["elsewhere/" + ENGRAM]
        families, _, _ = S.catalogue_from_dump(dump)
        self.assertNotIn(HY4, families)
        self.assertIn(LING, families)


class _WithFamilies(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._saved = (copy.deepcopy(S.FAMILIES), copy.deepcopy(S.SIZES), dict(S.HF_REVISIONS))
        S._apply_catalogue(*S.catalogue_from_dump(run_dump()))

    @classmethod
    def tearDownClass(cls):
        S._apply_catalogue(*cls._saved)

    def setUp(self):
        self.eng = S.StrataEngine()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)


class PlanTests(_WithFamilies):

    def test_hy4_builds_share_a_folder_and_the_engram(self):
        a = self.eng.download_plan(f"strata/{HY4}-SQ-64")
        b = self.eng.download_plan(f"strata/{HY4}-SQ-128")
        self.assertEqual(a["dest_path"], b["dest_path"])
        self.assertTrue(a["dest_path"].endswith(os.path.join("strata", HY4)))
        self.assertEqual((a["filename"], a["extra_files"], a["joins"]), ("Hy4-Flash-SQ-64.strata", [ENGRAM], {}))

    def test_ling_is_joined_from_its_parts(self):
        plan = self.eng.download_plan(f"strata/{LING}-SQ-96")
        self.assertEqual(plan["filename"], LING_FILE)
        self.assertEqual(plan["joins"], {LING_FILE: LING_PARTS})
        self.assertEqual(plan["extra_files"], ["Ling-3.2-Air-MTP.strata", "Ling-3.2-Air-Vision.strata"])

    def test_ling_options_reach_setup(self):
        model = f"strata/{LING}-SQ-96"
        opts, err = self.eng.parse_options({"strata_tier": "b", "strata_thinking": "on", "strata_vision": "yes"}, model)
        self.assertIsNone(err)
        self.assertEqual((opts["strata_tier"], opts["strata_thinking"], opts["strata_mtp"]), ("B", "on", ""))
        with patch.object(self.eng, "needs_reinstall", return_value=False), \
                patch.object(self.eng, "_shard_volumes", return_value={}):
            env = self.eng.environment(model, opts)
        self.assertEqual({k: env[k] for k in ("THINKING", "TIER", "VISION")},
                         {"THINKING": "on", "TIER": "B", "VISION": "yes"})
        self.assertNotIn("MTP", env)                        # not picked: the image's default
        self.assertNotIn("EFFORT", env)
        _, err = self.eng.parse_options({"strata_tier": "D"}, model)
        self.assertEqual(err, "strata_tier must be empty (the image's default) or one of auto, A, B, C")
        for flag in ('--thinking "$THINKING"', '--tier "$TIER"', '--mtp "$MTP"'):
            self.assertIn(flag, S.ENTRY_SCRIPT)

    def test_hy4_takes_no_pictures_and_no_choices(self):
        model = f"strata/{HY4}-SQ-64"
        _, err = self.eng.parse_options({"strata_vision": "yes"}, model)
        self.assertIn("no image encoder", err)
        opts, err = self.eng.parse_options({"strata_thinking": "on"}, model)
        self.assertIsNone(err)
        self.assertNotIn("strata_thinking", opts)

    def test_a_build_without_the_engram_is_refused(self):
        d = os.path.join(self.tmp.name, HY4)
        os.makedirs(d)
        build = os.path.join(d, "Hy4-Flash-SQ-64.strata")
        open(build, "wb").close()
        with patch.object(S, "model_download", return_value=None):
            self.assertIn(ENGRAM, self.eng.launch_blocker(build))
            open(os.path.join(d, ENGRAM), "wb").close()
            self.assertIsNone(self.eng.launch_blocker(build))

    def test_companions_are_not_models(self):
        self.assertIsNone(S.model_for_file("/m/" + ENGRAM))
        self.assertTrue(S.is_companion_file("/m/Ling-3.2-Air-Vision.strata"))
        self.assertEqual(S.model_for_file("/m/" + LING_FILE), (LING, "SQ-96"))


class DownloadTests(unittest.TestCase):

    def setUp(self):
        import api.downloads as D
        self.D = D
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.started = []
        self.addCleanup(self._forget)

    def _forget(self):
        with self.D.downloads_lock:
            for i in self.started:
                self.D.downloads.pop(i, None)

    def start(self, listing, filename, **kw):
        D = self.D
        with patch.object(D, "list_repo_files", return_value=listing), \
                patch.object(D, "_spawn_download_process",
                             return_value=(type("P", (), {"pid": 1})(), None, "log")) as spawn, \
                patch.object(D, "save_state"):
            dl, err, code = D.start_download("r/x", filename, "", "", 0, dest_path=self.tmp.name,
                                             revision="main", record_source=False, **kw)
        if dl:
            self.started.append(dl["id"])
        return dl, err, code, spawn

    def test_a_joined_model_file_is_the_downloads_file(self):
        listing = [{"name": p, "size": 5} for p in LING_PARTS] + [{"name": "Ling-3.2-Air-MTP.strata", "size": 1}]
        dl, err, _, spawn = self.start(listing, LING_FILE, extra_files=["Ling-3.2-Air-MTP.strata"],
                                       joins={LING_FILE: LING_PARTS})
        self.assertIsNone(err)
        self.assertEqual((dl["filename"], dl["joins"]), (LING_FILE, {LING_FILE: LING_PARTS}))
        self.assertEqual(spawn.call_args.kwargs["joins"], {LING_FILE: LING_PARTS})
        self.assertTrue({LING_FILE, LING_FILE + ".joining", *LING_PARTS} <= self.D._download_target_files(dl))
        _, err, code, _ = self.start(listing[:1], LING_FILE + "x", joins={LING_FILE + "x": ["gone"]})
        self.assertEqual((code, err), (400, "r/x has no gone"))

    def test_a_shared_file_already_whole_is_kept_and_not_written_twice(self):
        listing = [{"name": n, "size": 3} for n in ("Hy4-Flash-SQ-64.strata", "Hy4-Flash-SQ-128.strata", ENGRAM)]
        with open(os.path.join(self.tmp.name, ENGRAM), "wb") as f:
            f.write(b"abc")
        dl, err, _, _ = self.start(listing, "Hy4-Flash-SQ-64.strata", extra_files=[ENGRAM])
        self.assertIsNone(err)
        self.assertEqual(dl["kept_files"], [ENGRAM])
        # Another build fetching the same Engram at the same time is refused
        _, err, code, _ = self.start(listing, "Hy4-Flash-SQ-128.strata", extra_files=[ENGRAM])
        self.assertEqual(code, 409)
        self.assertIn(ENGRAM, err)
        # Cancelling the first download leaves the Engram that was there before it
        with patch.object(self.D, "cleanup_download_files") as cleanup:
            self.D._cleanup_download(dl)
        self.assertNotIn(ENGRAM, cleanup.call_args.args[1])


class JoinTests(unittest.TestCase):
    """core/downloader.py download_joined: each part is appended and deleted."""

    def setUp(self):
        import core.downloader as DL
        self.DL = DL
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = {LING_PARTS[0]: b"hello ", LING_PARTS[1]: b"world"}
        self.fetched = []
        patcher = patch.multiple(DL, local_dir=self.tmp.name, download_file=self.fake_download,
                                 _write_progress=lambda **kw: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        DL._PROGRESS["parts"] = [{"name": p, "size": len(self.data[p])} for p in LING_PARTS]

    def fake_download(self, name, **kw):
        self.fetched.append(name)
        with open(os.path.join(self.tmp.name, name), "wb") as f:
            f.write(self.data[name])

    def parts(self):
        return [{"name": p, "size": len(self.data[p])} for p in LING_PARTS]

    def test_parts_are_joined_and_removed(self):
        self.DL.download_joined(LING_FILE, self.parts(), 0, 2)
        with open(os.path.join(self.tmp.name, LING_FILE), "rb") as f:
            self.assertEqual(f.read(), b"hello world")
        self.assertEqual(sorted(os.listdir(self.tmp.name)), [LING_FILE])

    def test_a_stopped_join_goes_on_after_the_last_whole_part(self):
        # part 1 joined, part 2 cut short mid-append
        with open(os.path.join(self.tmp.name, LING_FILE + ".joining"), "wb") as f:
            f.write(b"hello wo")
        self.DL.download_joined(LING_FILE, self.parts(), 0, 2)
        self.assertEqual(self.fetched, [LING_PARTS[1]])
        with open(os.path.join(self.tmp.name, LING_FILE), "rb") as f:
            self.assertEqual(f.read(), b"hello world")

    def test_a_part_of_the_wrong_size_stops_the_join(self):
        self.data[LING_PARTS[1]] = b"w"
        parts = self.parts()
        parts[1]["size"] = 5
        with self.assertRaises(RuntimeError):
            self.DL.download_joined(LING_FILE, parts, 0, 2)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, LING_FILE)))


if __name__ == "__main__":
    unittest.main()
