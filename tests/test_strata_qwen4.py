# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Qwen4-35B-A3B on Strata: setup.py keeps it in a table of its own
(QWEN4_FAMILIES, with its files in strata_control/qwen4_family.py). Each
.strata build needs files beside it - the PLE table, the MTP sidecar, the Loop
file and the tokenizer - which llamaman downloads with the build and mounts as
one folder (--gguf-dir). KV Cache, MTP and Loop are setup choices; the thinking
effort is llamaman's Thinking override (#176)."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.engines.strata as S

FAM = "qwen4-35b-a3b"
COMPACT = f"/strata/{FAM}-Compact"
REPO = "strata-engine/Qwen4-35B-A3B-Strata"
COMPANIONS = ["Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata", "Qwen4-35B-A3B-Loop.safetensors",
              "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"]

# Upstream's shape at the time of writing, trimmed (terminal/setup.py and
# terminal/strata_control/qwen4_family.py / qwen4_fit.py).
FAKE_SETUP = textwrap.dedent('''
    FAMILIES = {"qwen": {"title": "Q", "name": "q", "hf": "https://h/a/resolve/r/{q}/",
                         "file": "Q-{q}-0000{i}-of-00002.gguf"}}
    MODELS = {"IQ2_XS": {"download_gb": 68.0, "ram_gb": 48, "families": ("qwen",)}}
    HF_REVISIONS = {"a": "r"}
    OWN_PATH_FAMILIES = {}
    from strata_control import qwen4_family, qwen4_fit
    HY4_FAMILIES = {"hy4-flash": {"title": "Hy4", "models": {"SQ-64": {"ram_gb": 64}}}}
    QWEN4_FAMILIES = {qwen4_family.FAMILY: {
        "title": "Qwen Qwen4-35B-A3B", "tag": qwen4_family.TAG, "name": qwen4_family.FAMILY,
        "arch": "qwen4exp_q4_lite", "qwen4": True, "vision": True,
        "models": {**{b: {"ram_gb": r} for b, r in (("Compact", 24), ("Ultra", 40))},
                   "UD-Q4_K_XL": {"ram_gb": 36}}}}
''')
FAKE_FIT = textwrap.dedent('''
    def max_context_for(b):
        return 1048576 if b.startswith("UD-") else 524288
''')
FAKE_FAMILY = textwrap.dedent('''
    FAMILY = "qwen4-35b-a3b"
    TAG = "qwen4-35b-a3b-"
    BUILDS = ("Compact", "Ultra")
    MODEL_FILES = {b: f"Qwen4-35B-A3B-{b}.strata" for b in BUILDS}
    PLE_KINDS = ("Q4", "Q8")
    DEFAULT_PLE = "Q4"
    PLE_FILES = {"Q4": "Qwen4-35B-A3B-PLE-Q4.gguf", "Q8": "Qwen4-35B-A3B-PLE-Q8_0.gguf"}
    MTP_FILE = "Qwen4-35B-A3B-MTP.strata"
    LOOP_FILE = "Qwen4-35B-A3B-Loop.safetensors"
    TOKENIZER_DIR = "tokenizer"
    TOKENIZER_FILES = {"tokenizer.json": (13_305_274, "a"), "chat_template.jinja": (11_897, "b")}
    EFFORTS = ("off", "low", "high", "xhigh")
    DEFAULT_EFFORT = "high"
    FILES = {MODEL_FILES["Compact"]: (11_489_329_152, "c"), MODEL_FILES["Ultra"]: (28_078_309_376, "d"),
             PLE_FILES["Q4"]: (11_520_226_288, "e"), PLE_FILES["Q8"]: (21_760_423_792, "f"),
             MTP_FILE: (375_226_368, "g"), LOOP_FILE: (147_355_424, "h")}
    def build_file(b):
        return MODEL_FILES[b]
    def ple_file(p):
        return PLE_FILES[p]
    def size_of(n):
        return FILES[n][0]
    def loop_ready(b, backend=None):
        return True
    def kv_choices(b, backend=None):
        return ["int8", "fp16", "k8v4", "fp8", "q4_0"] if b != "Ultra" else ["fp16"]
    def sources():
        return [{"kind": "http", "base": "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"}]
    GGUF_BUILDS = ("UD-Q4_K_XL",)
    GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
    GGUF_REVISION = "85a5"
    def gguf_files(b):
        return {"shard1": (f"Qwen4-35B-A3B-{b}-00001-of-00002.gguf", 24719106144, "x"),
                "shard2": ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240, "y")}
    def gguf_remote(b):
        return {"shard1": f"{b}/Qwen4-35B-A3B-{b}-00001-of-00002.gguf"}
    def gguf_trunk_view(b):
        return "trunk40.gguf"
''')


def run_dump(setup=FAKE_SETUP, family=FAKE_FAMILY, fit=FAKE_FIT):
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "strata_control"))
        for name, src in (("setup.py", setup), ("strata_control/__init__.py", ""),
                          ("strata_control/qwen4_family.py", family),
                          ("strata_control/qwen4_fit.py", fit)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        out = subprocess.run([sys.executable, "-c", S._DUMP_SCRIPT], cwd=d,
                             capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


class DumpTests(unittest.TestCase):

    def test_the_dump_reads_qwen4_and_names_unread_tables(self):
        dump = run_dump()
        q4 = dump["qwen4"][FAM]
        self.assertEqual(list(q4["models"]), ["Compact", "Ultra"])        # the GGUF builds stay out
        self.assertEqual(q4["models"]["Compact"], {"ram_gb": 24, "file": "Qwen4-35B-A3B-Compact.strata",
                                                   "bytes": 11489329152, "max_context": 524288,
                                                   "kv": ["int8", "fp16", "k8v4", "fp8", "q4_0"]})
        self.assertEqual(q4["ple"]["Q4"], ["Qwen4-35B-A3B-PLE-Q4.gguf", 11520226288])
        self.assertEqual(dump["unread"], ["HY4_FAMILIES"])

    def test_an_image_without_qwen4_dumps_none(self):
        dump = run_dump(setup=FAKE_SETUP.split("from strata_control")[0])
        self.assertEqual((dump["qwen4"], dump["unread"]), ({}, []))

    def test_conversion(self):
        families, _sizes, revisions = S.catalogue_from_dump(run_dump())
        fam = families[FAM]
        self.assertTrue(fam["own_path"] and fam["qwen4"])
        self.assertFalse(fam["vision"])                         # the .strata builds take no --vision yet
        self.assertEqual((fam["repo"], fam["parallel_max"]), (REPO, 1))
        self.assertEqual(fam["models"]["Compact"]["max_context"], 524288)
        self.assertEqual(revisions[REPO], "main")
        self.assertEqual(fam["companions"], COMPANIONS)
        # the download is the build and every companion
        self.assertEqual(fam["models"]["Compact"]["download_gb"],
                         round((11489329152 + 11520226288 + 375226368 + 147355424 + 13305274 + 11897) / 1e9, 1))
        self.assertEqual((fam["ple"], fam["default_effort"], fam["loop"]), ("q4", "high", True))

    def test_loop_not_in_the_engine_leaves_its_file_out(self):
        family = FAKE_FAMILY.replace("    return True", "    return False")
        families, _, _ = S.catalogue_from_dump(run_dump(family=family))
        self.assertNotIn("Qwen4-35B-A3B-Loop.safetensors", families[FAM]["companions"])
        self.assertFalse(families[FAM]["loop"])

    def test_kv_formats_per_build(self):
        families, _, _ = S.catalogue_from_dump(run_dump())
        models = families[FAM]["models"]
        self.assertEqual({b: m["kv"] for b, m in models.items()},       # only what llamaman offers
                         {"Compact": ["int8", "q4_0", "k8v4"], "Ultra": [], "UD-Q4_K_XL": ["int8", "q4_0", "k8v4"]})

    def test_an_image_from_before_the_kv_formats_offers_none(self):
        family = FAKE_FAMILY.replace("def kv_choices", "def other")
        families, _, _ = S.catalogue_from_dump(run_dump(family=family))
        self.assertTrue(all(m["kv"] == [] for m in families[FAM]["models"].values()))

    def test_a_bad_entry_keeps_the_rest(self):
        dump = run_dump()
        dump["qwen4"][FAM]["ple"] = {}
        families, _, _ = S.catalogue_from_dump(dump)
        self.assertNotIn(FAM, families)
        self.assertIn("qwen", families)


class _WithQwen4(unittest.TestCase):
    """The catalogue as read from an image with Qwen4-35B-A3B."""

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

    def folder(self, *names):
        d = os.path.join(self.tmp.name, "strata", "qwen4-35b-a3b-compact")
        for n in names:
            os.makedirs(os.path.dirname(os.path.join(d, n)), exist_ok=True)
            open(os.path.join(d, n), "wb").close()
        return d


class CatalogueTests(_WithQwen4):

    def test_ids_tag_and_files(self):
        self.assertEqual(S.parse_model_path(COMPACT), (FAM, "Compact"))
        self.assertEqual(S.parse_model_path("strata/QWEN4-35B-A3B-ultra"), (FAM, "Ultra"))
        # install_qwen4: tag = fam["tag"] + model -> strata-<tag.lower()>.json
        self.assertEqual(S.setup_tag(FAM, "Compact"), "qwen4-35b-a3b-compact")
        self.assertEqual(S.model_for_file("/m/Qwen4-35B-A3B-Ultra.strata"), (FAM, "Ultra"))
        self.assertIsNone(S.model_for_file("/m/Qwen4-35B-A3B-PLE-Q4.gguf"))

    def test_companions_are_not_models(self):
        self.assertTrue(S.is_companion_file("/m/x/Qwen4-35B-A3B-PLE-Q4.gguf"))
        self.assertTrue(S.is_companion_file("/m/x/tokenizer/tokenizer.json"))
        self.assertFalse(S.is_companion_file("/m/x/Qwen4-35B-A3B-Compact.strata"))
        from api.models import discover_models
        self.folder("Qwen4-35B-A3B-Compact.strata", *COMPANIONS)
        found = {os.path.basename(m["path"]): m for m in discover_models(self.tmp.name)}
        self.assertEqual(list(found), ["Qwen4-35B-A3B-Compact.strata"])
        m = found["Qwen4-35B-A3B-Compact.strata"]
        self.assertEqual((m["quant"], m["engine_only"]), ("Compact", "strata"))

    def test_download_plan_fetches_the_companions(self):
        plan = self.eng.download_plan(COMPACT)
        self.assertEqual((plan["repo_id"], plan["filename"], plan["revision"]),
                         (REPO, "Qwen4-35B-A3B-Compact.strata", "main"))
        self.assertEqual(plan["extra_files"], COMPANIONS)

    def test_the_download_is_whole_only_with_every_companion(self):
        d = self.folder("Qwen4-35B-A3B-Compact.strata", *COMPANIONS[:-1])
        with patch.object(S, "shards_base_dir", return_value=d), patch.object(S, "model_download", return_value=None):
            self.assertIsNone(S.local_shard_dir(FAM, "Compact"))
            self.folder(COMPANIONS[-1])
            self.assertEqual(S.local_shard_dir(FAM, "Compact"), d)

    def test_virtual_model_offers_the_choices(self):
        vm = {m["name"]: m for m in self.eng.virtual_models()}
        m = vm[f"strata/{FAM}-Compact"]
        self.assertEqual((m["max_context"], m["parallel_max"], m["vision"]), (524288, 1, False))
        self.assertEqual(m["options"], {
            "strata_mtp": {"values": ["", "auto", "on", "off"], "default": ""},
            "strata_loop": {"values": ["", "off", "on"], "default": ""}})
        self.assertEqual((m["thinking_levels"], m["kv_choices"]),
                         (("low", "high", "xhigh"), ["int8", "q4_0", "k8v4"]))
        flash = vm["strata/qwen-IQ2_XS"]
        self.assertEqual((flash["options"], flash["thinking_levels"], flash["kv_choices"]),
                         ({}, None, ["int8", "q4_0", "k8v4"]))


class LaunchTests(_WithQwen4):

    def test_options(self):
        opts, err = self.eng.parse_options({"ctx_size": 524288}, COMPACT)
        self.assertIsNone(err)
        self.assertEqual((opts["strata_kv"], opts["strata_mtp"], opts["strata_loop"]), ("", "", ""))
        opts, _ = self.eng.parse_options({"strata_kv": "K8V4", "strata_mtp": "Off", "strata_loop": "on"}, COMPACT)
        self.assertEqual((opts["strata_kv"], opts["strata_mtp"], opts["strata_loop"]), ("k8v4", "off", "on"))
        for body, word in (({"strata_kv": "fp8"}, "strata_kv"), ({"strata_mtp": "yes"}, "strata_mtp"),
                           ({"strata_loop": "2"}, "strata_loop"), ({"ctx_size": 1048576}, "524288")):
            _, err = self.eng.parse_options(body, COMPACT)
            self.assertIn(word, err)
        # a build whose engine takes none of the formats: a value left in the form is dropped
        opts, err = self.eng.parse_options({"strata_kv": "q4_0"}, f"/strata/{FAM}-Ultra")
        self.assertEqual((opts["strata_kv"], err), ("", None))
        # the effort is the Thinking override's, not a setup choice
        self.assertNotIn("strata_effort", self.eng.option_keys)
        self.assertNotIn("strata_effort", self.eng.parse_options({"strata_effort": "low"}, COMPACT)[0])

    def test_thinking_levels(self):
        for path in (COMPACT, GGUF):
            self.assertEqual(self.eng.thinking_levels(path), ("low", "high", "xhigh"))
        for path in ("/strata/qwen-IQ2_XS", "/strata/qwen36-Q8_0", "/models/a.gguf", None):
            self.assertIsNone(self.eng.thinking_levels(path))

    def test_environment_and_mount(self):
        d = self.folder("Qwen4-35B-A3B-Compact.strata", *COMPANIONS)
        config = {"ctx_size": 65536, "strata_kv": "k8v4", "strata_mtp": "on", "strata_loop": "on",
                  "engine_source_path": os.path.join(d, "Qwen4-35B-A3B-Compact.strata")}
        with patch.object(self.eng, "needs_reinstall", return_value=False), \
                patch.object(S, "_host_path_for_models_subdir", side_effect=lambda p: p):
            env = self.eng.environment(COMPACT, config)
            vols = self.eng._shard_volumes(COMPACT, config)
        self.assertEqual({k: env[k] for k in ("FAMILY", "MODEL", "KV", "MTP", "LOOP", "PLE", "PARALLEL", "GGUF_DIR")},
                         {"FAMILY": FAM, "MODEL": "Compact", "KV": "k8v4", "MTP": "on", "LOOP": "on",
                          "PLE": "q4", "PARALLEL": "1", "GGUF_DIR": S.GGUF_MOUNT})
        # the whole folder, so setup finds the PLE table and tokenizer/ beside the build
        self.assertEqual(vols, {d: {"bind": S.GGUF_MOUNT, "mode": "rw"}})
        self.assertNotIn("EFFORT", env)
        self.assertIn('set -- "$@" --kv "$KV"', S.ENTRY_SCRIPT)
        self.assertIn('set -- "$@" --loop "$LOOP"', S.ENTRY_SCRIPT)
        self.assertIn('set -- "$@" --ple "$PLE"', S.ENTRY_SCRIPT)
        self.assertIn('set -- "$@" --mtp "$MTP"', S.ENTRY_SCRIPT)

    def test_choices_are_part_of_the_setup(self):
        with patch.object(S.StrataEngine, "_source_identity", return_value="f"):
            a = self.eng.setup_settings(COMPACT, {"strata_kv": "int8"})
            b = self.eng.setup_settings(COMPACT, {"strata_kv": "q4_0"})
            c = self.eng.setup_settings(COMPACT, {"strata_kv": "int8", "strata_loop": "on"})
            d = self.eng.setup_settings(COMPACT, {})
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotIn("EFFORT", d)                       # left to the image
        self.assertNotEqual(a, d)

    def test_a_build_without_its_companions_is_refused(self):
        d = self.folder("Qwen4-35B-A3B-Compact.strata", COMPANIONS[0])
        with patch.object(S, "model_download", return_value=None):
            err = self.eng.launch_blocker(os.path.join(d, "Qwen4-35B-A3B-Compact.strata"))
        self.assertIn("Qwen4-35B-A3B-MTP.strata", err)

    def test_one_request_at_a_time(self):
        self.assertEqual(self.eng.max_concurrency_for({"strata_parallel": 8}, COMPACT), 1)


GGUF = f"/strata/{FAM}-UD-Q4_K_XL"
GGUF_SHARDS = ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]


class GgufTests(_WithQwen4):
    """Unsloth's GGUF builds: setup prepares them at install, beside the shards."""

    def test_the_build_is_listed_from_unsloths_repo(self):
        fam = S.FAMILIES[FAM]
        m = fam["models"]["UD-Q4_K_XL"]
        self.assertEqual((m["repo"], m["shards"], m["max_context"]), ("unsloth/Qwen4-35B-A3B-GGUF", 2, 1048576))
        self.assertEqual(S.HF_REVISIONS["unsloth/Qwen4-35B-A3B-GGUF"], "85a5")
        plan = self.eng.download_plan(GGUF)
        self.assertEqual((plan["filename"], plan["extra_files"]),
                         ("UD-Q4_K_XL/" + GGUF_SHARDS[0], []))
        self.assertEqual(S.model_for_file("/m/" + GGUF_SHARDS[0]), (FAM, "UD-Q4_K_XL"))
        self.assertTrue(S.is_companion_file("/m/strata/x/trunk40.gguf"))

    def test_options_context_and_environment(self):
        opts, err = self.eng.parse_options({"ctx_size": 1048576, "strata_loop": "on"}, GGUF)
        self.assertIsNone(err)
        self.assertNotIn("strata_loop", opts)               # no Loop file in Unsloth's folder
        _, err = self.eng.parse_options({"ctx_size": 1048576}, COMPACT)
        self.assertIn("524288", err)                        # the .strata builds keep their own limit
        with patch.object(self.eng, "needs_reinstall", return_value=False), \
                patch.object(self.eng, "_shard_volumes", return_value={}):
            env = self.eng.environment(GGUF, opts)
        self.assertFalse({"EFFORT", "MTP", "LOOP"} & set(env))  # the image's defaults: no flags
        self.assertNotIn("PLE", env)                        # shard 2 holds the PLE table

    def test_a_library_file_is_mounted_into_a_folder_that_outlives_the_container(self):
        d = os.path.join(self.tmp.name, "unsloth")
        os.makedirs(d)
        for n in GGUF_SHARDS:
            open(os.path.join(d, n), "wb").close()
        work = os.path.join(self.tmp.name, "strata", "qwen4-35b-a3b-ud-q4_k_xl")
        src = os.path.join(d, GGUF_SHARDS[0])
        with patch.object(S, "shards_base_dir", return_value=work), \
                patch.object(S, "_host_path_for_models_subdir", side_effect=lambda p: p), \
                patch.object(S, "model_download", return_value=None):
            self.assertIsNone(self.eng.launch_blocker(src))
            vols = self.eng._shard_volumes(GGUF, {"engine_source_path": src})
        self.assertEqual(vols, {work: {"bind": S.GGUF_MOUNT, "mode": "rw"},
                                **{os.path.join(d, n): {"bind": f"{S.GGUF_MOUNT}/{n}", "mode": "rw"} for n in GGUF_SHARDS}})
        self.assertTrue(os.path.isdir(work))


class PresetTests(_WithQwen4):
    """Thinking Effort presets from before #176, through the API."""

    def test_saving_again_moves_the_effort_to_the_override(self):
        from flask import Flask
        import api.presets as P
        from core.state import instances, instances_lock
        from core.thinking import thinking_override
        app = Flask(__name__)
        app.register_blueprint(P.bp)
        storage = Mock()
        storage.get_preset.return_value = {"engine": "strata", "strata_effort": "low"}
        inst = {"id": "q4", "model_path": COMPACT, "status": "healthy", "port": 8000,
                "config": {"engine": "strata", "strata_effort": "low"}}
        with instances_lock:
            saved = dict(instances)
            instances.clear()
            instances["q4"] = inst

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)
        with patch("api.presets.get_storage", return_value=storage), patch("api.presets.save_state"):
            for body, level in (({"strata_effort": "low"}, "low"), ({"thinking_override": "xhigh"}, "xhigh"),
                                ({"thinking_override": "medium"}, "high"), ({"thinking_override": ""}, "")):
                with self.subTest(body=body):
                    resp = app.test_client().put("/api/presets" + COMPACT, json={
                        "engine": "strata", "ctx_size": 4096, "strata_kv": "q4_0", **body})
                    self.assertEqual(resp.status_code, 200, resp.json)
                    data = storage.save_preset.call_args.args[1]
                    self.assertEqual((data["thinking_override"], data["strata_kv"]), (level, "q4_0"))
                    self.assertNotIn("strata_effort", data)
                    self.assertEqual(thinking_override(inst["config"]), level)      # live
            bad = app.test_client().put("/api/presets" + COMPACT, json={
                "engine": "strata", "ctx_size": 4096, "thinking_override": "max"})
        self.assertEqual(bad.status_code, 400)
        self.assertIn("xhigh", bad.json["error"])


class DownloadTests(unittest.TestCase):
    """The companions are fetched by the build's own download."""

    def test_extra_files_are_checked_and_recorded(self):
        import api.downloads as D
        listing = [{"name": n, "size": 1} for n in ["Qwen4-35B-A3B-Compact.strata", *COMPANIONS]]
        with tempfile.TemporaryDirectory() as d, \
                patch.object(D, "list_repo_files", return_value=listing), \
                patch.object(D, "_spawn_download_process", return_value=(type("P", (), {"pid": 1})(), None, "log")) as spawn, \
                patch.object(D, "save_state"):
            dl, err, _ = D.start_download(REPO, "Qwen4-35B-A3B-Compact.strata", "", "", 0, dest_path=d,
                                          revision="main", record_source=False, extra_files=COMPANIONS)
            self.assertIsNone(err)
            self.assertEqual(dl["extra_files"], COMPANIONS)
            self.assertEqual(spawn.call_args.kwargs["extra_files"], COMPANIONS)
            self.assertTrue(set(COMPANIONS) <= D._download_target_files(dl))
            _, err, code = D.start_download(REPO, "Qwen4-35B-A3B-Compact.strata", "", "", 0, dest_path=d + "-2",
                                            revision="main", record_source=False, extra_files=["nope.gguf"])
            self.assertEqual((code, err), (400, f"{REPO} has no nope.gguf"))
        with D.downloads_lock:
            D.downloads.pop(dl["id"], None)


if __name__ == "__main__":
    unittest.main()
