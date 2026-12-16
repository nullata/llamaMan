# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""#174: the conversation cache settings, which ENTRY_SCRIPT writes into the
run config's user_args at every start (core/engines/strata.py
CONV_CACHE_SCRIPT). The script runs here as it does in the container: a
separate Python with the config's path, the settings in its environment."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.engines.strata as S

MIB, SLOTS = "--conversation-cache-mib", "--conversation-cache-slots"
MAIN_ENGINE = b"\x7fELF...--conversation-cache-mib\x00--conversation-cache-slots\x00..."
Q4LITE_ENGINE = b"\x7fELF...--conversation-cache-mib\x00--parallel\x00..."   # no slots option


class ConvCacheScriptTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.cfg_path = os.path.join(self.dir, "strata-qwen4-35b-a3b-ud-q4_k_xl.json")

    def tearDown(self):
        self._tmp.cleanup()

    def _engine(self, data=MAIN_ENGINE, name="strata"):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def _write(self, cfg):
        with open(self.cfg_path, "w") as f:
            json.dump(cfg, f, indent=1)

    def _read(self):
        with open(self.cfg_path) as f:
            return json.load(f)

    def _run(self, mib=None, slots=None, pythonpath=None):
        env = {k: v for k, v in os.environ.items() if k not in ("CONV_CACHE_MIB", "CONV_CACHE_SLOTS")}
        if mib is not None:
            env["CONV_CACHE_MIB"] = mib
        if slots is not None:
            env["CONV_CACHE_SLOTS"] = slots
        if pythonpath:
            env["PYTHONPATH"] = pythonpath
        r = subprocess.run([sys.executable, "-c", S.CONV_CACHE_SCRIPT, self.cfg_path],
                           env=env, cwd=self.dir, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def _fake_strata_control(self, body):
        pkg = os.path.join(self.dir, "fake", "strata_control")
        os.makedirs(pkg)
        open(os.path.join(pkg, "__init__.py"), "w").close()
        with open(os.path.join(pkg, "engine_component.py"), "w") as f:
            f.write(textwrap.dedent(body))
        return os.path.dirname(pkg)

    def test_both_options_written_when_the_engine_has_them(self):
        self._write({"exe": self._engine(), "args": ["--kv", "int8"]})
        out = self._run(mib="3072", slots="8")
        cfg = self._read()
        self.assertEqual(cfg["user_args"], [MIB, "3072", SLOTS, "8"])
        self.assertEqual(cfg["llamaman_user_args"], [MIB, SLOTS])
        self.assertEqual(cfg["args"], ["--kv", "int8"])            # Strata's own arguments untouched
        self.assertIn(f"llamaman: {MIB} 3072", out)

    def test_option_the_engine_lacks_is_left_out(self):
        # strata-q4-lite stops on --conversation-cache-slots (unknown option).
        self._write({"exe": self._engine(Q4LITE_ENGINE, "strata-q4-lite")})
        out = self._run(mib="2048", slots="8")
        cfg = self._read()
        self.assertEqual(cfg["user_args"], [MIB, "2048"])
        self.assertEqual(cfg["llamaman_user_args"], [MIB])
        self.assertIn(f"{SLOTS} not applied: this Strata engine does not have it", out)

    def test_a_persons_own_options_are_kept_and_the_setting_wins(self):
        self._write({"exe": self._engine(),
                     "user_args": ["--vram-reserve-mib", "0", MIB, "512", "--spec", "2"]})
        self._run(mib="4096")
        self.assertEqual(self._read()["user_args"], ["--vram-reserve-mib", "0", "--spec", "2", MIB, "4096"])

    def test_changing_a_value_replaces_it(self):
        self._write({"exe": self._engine()})
        self._run(mib="3072", slots="8")
        self._run(mib="6144", slots="8")
        self.assertEqual(self._read()["user_args"], [MIB, "6144", SLOTS, "8"])

    def test_clearing_takes_out_only_what_llamaman_wrote(self):
        self._write({"exe": self._engine(), "user_args": ["--spec", "2"]})
        self._run(mib="3072", slots="8")
        self._run(slots="8")                                        # memory cleared
        cfg = self._read()
        self.assertEqual(cfg["user_args"], ["--spec", "2", SLOTS, "8"])
        self.assertEqual(cfg["llamaman_user_args"], [SLOTS])
        self._run()                                                 # both cleared
        cfg = self._read()
        self.assertEqual(cfg["user_args"], ["--spec", "2"])
        self.assertNotIn("llamaman_user_args", cfg)

    def test_cleared_with_nothing_else_removes_the_key(self):
        self._write({"exe": self._engine()})
        self._run(mib="0")                                          # 0 = the cache off
        self.assertEqual(self._read()["user_args"], [MIB, "0"])
        self._run()
        cfg = self._read()
        self.assertNotIn("user_args", cfg)
        self.assertNotIn("llamaman_user_args", cfg)

    def test_a_hand_set_option_survives_when_the_setting_is_empty(self):
        self._write({"exe": self._engine(), "user_args": [MIB, "9000"]})
        before = open(self.cfg_path, "rb").read()
        self._run()
        self.assertEqual(open(self.cfg_path, "rb").read(), before)  # not even rewritten

    def test_unchanged_settings_do_not_rewrite_the_file(self):
        self._write({"exe": self._engine()})
        self._run(mib="3072")
        before = open(self.cfg_path, "rb").read()
        mtime = os.stat(self.cfg_path).st_mtime_ns
        self._run(mib="3072")
        self.assertEqual(open(self.cfg_path, "rb").read(), before)
        self.assertEqual(os.stat(self.cfg_path).st_mtime_ns, mtime)

    def test_relative_exe_is_the_configs_cwd(self):
        self._engine()
        self._write({"exe": "strata", "cwd": self.dir})
        self._run(slots="6")
        self.assertEqual(self._read()["user_args"], [SLOTS, "6"])

    def test_component_reference_resolved_without_hashing(self):
        engine = self._engine()
        path = self._fake_strata_control(f"""
            def expand(value, cfg=None, *, root=None, full=True):
                assert value == "component:strata-q4-lite" and full is False
                return {engine!r}
        """)
        self._write({"exe": "component:strata-q4-lite"})
        self._run(mib="3072", pythonpath=path)
        self.assertEqual(self._read()["user_args"], [MIB, "3072"])

    def test_component_reference_on_an_older_image(self):
        engine = self._engine()
        path = self._fake_strata_control(f"""
            def expand(value, cfg=None):
                return {engine!r}
        """)
        self._write({"exe": "component:strata-engine"})
        self._run(mib="3072", pythonpath=path)
        self.assertEqual(self._read()["user_args"], [MIB, "3072"])

    def test_engine_not_found_writes_nothing(self):
        path = self._fake_strata_control("""
            class EngineMissing(Exception):
                pass
            def expand(value, cfg=None, *, root=None, full=True):
                raise EngineMissing("no engine for this PC")
        """)
        self._write({"exe": "component:strata-engine"})
        out = self._run(mib="3072", pythonpath=path)
        self.assertNotIn("user_args", self._read())
        self.assertIn("engine program not found (no engine for this PC)", out)

    def test_malformed_user_args_left_alone(self):
        self._write({"exe": self._engine(), "user_args": "--spec 2"})
        before = open(self.cfg_path, "rb").read()
        self._run(mib="3072")
        self.assertEqual(open(self.cfg_path, "rb").read(), before)

    def test_entry_script_runs_it_without_stopping_the_start(self):
        line = next(l for l in S.ENTRY_SCRIPT.splitlines() if "CONV_CACHE_SCRIPT" in l and "$PY" in l)
        self.assertIn('"$cfg"', line)
        self.assertIn("||", line)                                  # a failure never ends the start (set -e)
        self.assertLess(S.ENTRY_SCRIPT.index(line), S.ENTRY_SCRIPT.index("exec \"$PY\" serve/server.py"))


if __name__ == "__main__":
    unittest.main()
