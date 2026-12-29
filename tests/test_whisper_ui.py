# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""whisper.cpp in the page (#227, stage D).

The launch form shows only what whisper.cpp reads: its own Language, Threads
and CPU-only fields, and none of the shared fields for text models (context
size, thinking, sampling, anti-loop, PDF). With CPU only ticked the image
dropdown follows to the CPU image, and an image left on the automatic one is
not sent, so a preset runs on any node. Engines with recommended models get a
Models button and list beside the engine picker; the Docker Images card lists
the images a node can use even before they are pulled; Settings has the
audio upload limit.

The helpers are plain functions (static/js/engine_ui.js for the shared ones,
static/js/whisper_ui.js for whisper.cpp's own) run here under Node (GitHub's
runner has it; skipped where it isn't installed). The page markup is read
from templates/index.html.
"""

import json
import os
import re
import shutil
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

JS_DIR = os.path.join(REPO_ROOT, "static", "js")
ENGINE_UI_JS = os.path.join(JS_DIR, "engine_ui.js")
WHISPER_UI_JS = os.path.join(JS_DIR, "whisper_ui.js")
RUNTIME_SETTINGS_JS = os.path.join(JS_DIR, "runtime_settings.js")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")
NODE = shutil.which("node")

IMG = "ghcr.io/ggml-org/whisper.cpp"
WHISPER = {"name": "whisper", "label": "whisper.cpp", "default": False,
           "launch_fields": ["auto_restart_on_crash", "exclude_from_max_models", "gpu_devices", "idle_timeout_min",
                             "image", "max_concurrent", "max_queue_depth", "memory_limit", "share_queue",
                             "share_queue_fallback", "share_queue_group", "whisper_cpu_only",
                             "whisper_language", "whisper_threads"],
           "option_keys": ["whisper_cpu_only", "whisper_threads", "whisper_language"],
           "cpu_image": f"{IMG}:main"}
DEFAULT = {"name": "llamacpp", "label": "llama.cpp", "default": True, "launch_fields": None}


def _call(path, fn, *args):
    script = (
        "const ui = require(process.argv[1]);"
        "const [fn, args] = JSON.parse(process.argv[2]);"
        "if (typeof ui[fn] !== 'function') { console.error(`no function ${fn}`); process.exit(2); }"
        "process.stdout.write(JSON.stringify(ui[fn](...args) ?? null));"
    )
    if not os.path.exists(path):
        raise AssertionError(f"{os.path.relpath(path, REPO_ROOT)} does not exist")
    out = subprocess.run([NODE, "-e", script, path, json.dumps([fn, list(args)])],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise AssertionError(out.stderr.strip())
    return json.loads(out.stdout)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _end(html, start):
    """Where the element whose opening tag starts at `start` ends (balanced
    on its own tag name, enough for this page)."""
    tag = re.match(r"<(\w+)", html[start:]).group(1)
    depth = 0
    for m in re.finditer(rf"<(/?){tag}\b[^>]*>", html[start:]):
        depth += -1 if m.group(1) else 1
        if depth == 0:
            return start + m.end()
    raise AssertionError(f"the <{tag}> at {start} is not closed")


def _element(html, marker):
    """The element whose opening tag contains `marker`, whole."""
    at = html.find(marker)
    if at < 0:
        raise AssertionError(f"{marker!r} is not in the page")
    start = at if html.startswith("<", at) else html.rfind("<", 0, at)
    return html[start:_end(html, start)]


def _enclosing(html, marker, attr):
    """The opening tag of the innermost element around `marker` that has
    `attr`, or None."""
    at = html.find(marker)
    if at < 0:
        raise AssertionError(f"{marker!r} is not in the page")
    for m in reversed(list(re.finditer(r"<(div|section|label|p|ul)\b[^>]*>", html[:at]))):
        if attr in m.group(0) and _end(html, m.start()) > at:
            return m.group(0)
    return None


@unittest.skipUnless(NODE, "node is not installed")
class FieldVisibilityTests(unittest.TestCase):

    def test_an_engine_shows_a_group_it_reads(self):
        self.assertTrue(_call(ENGINE_UI_JS, "engineShowsGroup", WHISPER, "memory_limit"))
        self.assertTrue(_call(ENGINE_UI_JS, "engineShowsGroup", WHISPER, "ctx_size memory_limit"))

    def test_an_engine_hides_a_group_it_doesnt_read(self):
        self.assertFalse(_call(ENGINE_UI_JS, "engineShowsGroup", WHISPER, "ctx_size"))
        self.assertFalse(_call(ENGINE_UI_JS, "engineShowsGroup", WHISPER, "loop_detect_enabled dry_enabled"))

    def test_the_default_engine_shows_every_group(self):
        self.assertTrue(_call(ENGINE_UI_JS, "engineShowsGroup", DEFAULT, "ctx_size"))
        self.assertTrue(_call(ENGINE_UI_JS, "engineShowsGroup", None, "ctx_size"))


@unittest.skipUnless(NODE, "node is not installed")
class ImageChoiceTests(unittest.TestCase):

    REC = {"engine": "whisper", "default_image": f"{IMG}:main-cuda",
           "images": [{"name": f"{IMG}:main-cuda", "present": True}, {"name": f"{IMG}:main", "present": False}],
           "pulled": [{"name": f"{IMG}:main-cuda", "present": True},
                      {"name": "me/whisper:custom", "present": True},
                      {"name": "me/whisper:gone", "present": False}]}

    def test_the_default_first_then_the_other_local_ones(self):
        # The engine's own other image is not a choice: the default follows
        # the node and CPU only (whisper.cpp's GPU or CPU image).
        names = [c["name"] for c in _call(ENGINE_UI_JS, "engineImageChoices", f"{IMG}:main-cuda", self.REC)]
        self.assertEqual(names, [f"{IMG}:main-cuda", "me/whisper:custom"])

    def test_the_default_says_so(self):
        labels = {c["name"]: c["label"] for c in _call(ENGINE_UI_JS, "engineImageChoices", f"{IMG}:main-cuda", self.REC)}
        self.assertEqual(labels[f"{IMG}:main-cuda"], f"{IMG}:main-cuda  (default)")
        self.assertEqual(labels["me/whisper:custom"], "me/whisper:custom")

    def test_the_cpu_image_as_the_default(self):
        choices = _call(ENGINE_UI_JS, "engineImageChoices", f"{IMG}:main", self.REC)
        self.assertEqual([c["name"] for c in choices], [f"{IMG}:main", "me/whisper:custom"])
        self.assertEqual(choices[0]["label"], f"{IMG}:main  (default, not on this node)")

    def test_without_the_nodes_list_only_the_default(self):
        self.assertEqual(_call(ENGINE_UI_JS, "engineImageChoices", "x:1", None), [{"name": "x:1", "label": "x:1  (default)"}])

    def test_strata_keeps_its_list(self):
        # Its built image and its pulled ones, as before; its own image list is its default.
        rec = {"engine": "strata", "name": "strata:latest", "present": True,
               "images": [{"name": "strata:latest", "present": True}],
               "pulled": [{"name": "ghcr.io/x/strata:a", "present": True}, {"name": "ghcr.io/x/strata:b", "present": False}]}
        names = [c["name"] for c in _call(ENGINE_UI_JS, "engineImageChoices", "strata:latest", rec)]
        self.assertEqual(names, ["strata:latest", "ghcr.io/x/strata:a"])


@unittest.skipUnless(NODE, "node is not installed")
class ImageCardTests(unittest.TestCase):

    def test_the_nodes_images_first_then_the_other_pulled_ones(self):
        rec = {"engine": "whisper", "default_image": f"{IMG}:main-cuda",
               "images": [{"name": f"{IMG}:main-cuda", "present": False}, {"name": f"{IMG}:main", "present": True}],
               "pulled": [{"name": f"{IMG}:main", "present": True, "last_pulled_at": 5},
                          {"name": "me/whisper:custom", "present": True}]}
        rows = _call(ENGINE_UI_JS, "engineImageRows", rec)
        self.assertEqual([(r["name"], r["is_default"]) for r in rows],
                         [(f"{IMG}:main-cuda", True), (f"{IMG}:main", False), ("me/whisper:custom", False)])
        self.assertFalse(rows[0]["present"])

    def test_an_older_peer_without_the_nodes_images(self):
        rows = _call(ENGINE_UI_JS, "engineImageRows", {"default_image": "a:1", "pulled": [{"name": "a:1", "present": True}]})
        self.assertEqual([(r["name"], r["is_default"]) for r in rows], [("a:1", True)])


@unittest.skipUnless(NODE, "node is not installed")
class RecommendedRowTests(unittest.TestCase):

    MODELS = [
        {"id": "ggml-base.bin", "label": "base", "size_bytes": 147951465, "downloaded": True, "download": None},
        {"id": "ggml-small.bin", "label": "small", "size_bytes": 487601967, "downloaded": False,
         "download": {"id": "d1", "status": "downloading"}},
        {"id": "ggml-tiny.bin", "label": "tiny", "size_bytes": 77691713, "downloaded": False,
         "download": {"id": "d2", "status": "failed"}},
        {"id": "ggml-medium.bin", "label": "medium", "size_bytes": 1533763059},
    ]

    def test_each_model_with_its_size_and_what_can_be_done(self):
        rows = _call(ENGINE_UI_JS, "recommendedModelRows", self.MODELS)
        self.assertEqual([(r["id"], r["state"]) for r in rows],
                         [("ggml-base.bin", "downloaded"), ("ggml-small.bin", "downloading"),
                          ("ggml-tiny.bin", "failed"), ("ggml-medium.bin", "download")])
        # As the library shows the file once it is downloaded.
        self.assertEqual([r["size"] for r in rows], ["141 MB", "465 MB", "74 MB", "1.4 GB"])
        self.assertEqual(rows[0]["label"], "base")


@unittest.skipUnless(NODE, "node is not installed")
class WhisperFormTests(unittest.TestCase):

    FORM = {"gpu_devices": " 1 ", "memory_limit": "", "idle_timeout_min": "30", "max_queue_depth": "50",
            "share_queue": False, "share_queue_group": "", "share_queue_fallback": False,
            "auto_restart_on_crash": True, "exclude_from_max_models": False,
            "whisper_cpu_only": False, "whisper_threads": "", "whisper_language": "auto", "image": f"{IMG}:main-cuda"}

    def body(self, auto=f"{IMG}:main-cuda", **form):
        return _call(WHISPER_UI_JS, "whisperLaunchBody", {**self.FORM, **form}, auto)

    def test_the_launch_body(self):
        self.assertEqual(self.body(whisper_threads="8", whisper_language="de", memory_limit="4g"), {
            "engine": "whisper", "gpu_devices": "1", "memory_limit": "4g", "idle_timeout_min": 30,
            "max_concurrent": 1, "max_queue_depth": 50, "share_queue": False, "share_queue_group": "",
            "share_queue_fallback": False, "auto_restart_on_crash": True, "exclude_from_max_models": False,
            "whisper_cpu_only": False, "whisper_threads": 8, "whisper_language": "de"})

    def test_blank_threads_are_half_the_nodes_cores(self):
        self.assertEqual(self.body()["whisper_threads"], 0)

    def test_bad_threads_are_refused(self):
        for bad in ("-1", "2.5", "many"):
            with self.subTest(bad=bad), self.assertRaisesRegex(AssertionError, "Threads"):
                self.body(whisper_threads=bad)

    def test_the_automatic_image_is_not_sent(self):
        # So the node picks its own (CUDA, Vulkan, CPU) wherever the preset runs.
        self.assertNotIn("image", self.body())
        self.assertNotIn("image", self.body(auto=f"{IMG}:main", image=f"{IMG}:main", whisper_cpu_only=True))

    def test_a_picked_image_is_sent(self):
        self.assertEqual(self.body(image="me/whisper:custom")["image"], "me/whisper:custom")
        self.assertEqual(self.body(image=f"{IMG}:main")["image"], f"{IMG}:main")

    def test_the_automatic_image(self):
        info = {"name": "whisper", "image": f"{IMG}:main-cuda"}
        self.assertEqual(_call(WHISPER_UI_JS, "whisperDefaultImage", info, WHISPER, False), f"{IMG}:main-cuda")
        self.assertEqual(_call(WHISPER_UI_JS, "whisperDefaultImage", info, WHISPER, True), f"{IMG}:main")
        self.assertEqual(_call(WHISPER_UI_JS, "whisperDefaultImage", None, WHISPER, False), "")

    def test_languages_by_name_after_auto_detect(self):
        choices = _call(WHISPER_UI_JS, "whisperLanguageChoices", ["fr", "de", "en", "yue", "jw"])
        self.assertEqual(choices[0], {"value": "auto", "label": "Auto-detect"})
        labels = [c["label"] for c in choices[1:]]
        self.assertEqual(labels[:3], ["Cantonese (yue)", "English (en)", "French (fr)"])
        self.assertIn("German (de)", labels)
        self.assertEqual(labels, sorted(labels, key=str.lower))
        # whisper's own code for Javanese, not an ISO one: shown as it is.
        self.assertIn("jw", [c["value"] for c in choices])


class MarkupTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.html = _read(TEMPLATE)

    def section(self, section_id):
        return _element(self.html, f'id="{section_id}"')

    def test_whisper_fields_sit_in_their_sections(self):
        for field, section in (('id="f-whisper-language"', "model-settings-section"),
                               ('id="f-whisper-threads"', "model-settings-section"),
                               ('id="f-whisper-cpu-only"', "gpu-settings-section")):
            with self.subTest(field=field):
                self.assertIn(field, self.section(section))
                group = _enclosing(self.html, field, "data-engine-only")
                self.assertIsNotNone(group, f"{field} is not in a whisper-only group")
                self.assertIn('data-engine-only="whisper"', group)
                self.assertIn("hidden", group)
        self.assertRegex(self.html, r'<select id="f-whisper-language"')
        self.assertRegex(self.html, r'<input id="f-whisper-threads" type="number" min="0"')
        self.assertRegex(self.html, r'<input id="f-whisper-cpu-only" type="checkbox"')

    def test_cpu_only_sits_in_a_toggle_row_like_the_forms_other_switches(self):
        # In the field grid a lone switch sits out of line with the inputs
        # beside it; the form's other switches sit in a toggle row.
        self.assertIsNotNone(_enclosing(self.html, 'id="f-whisper-cpu-only"', "launch-toggle-table"))
        self.assertIsNone(_enclosing(self.html, 'id="f-whisper-cpu-only"', "launch-section-grid"))

    # The shared fields whisper.cpp doesn't read, and the key each is shown for.
    TAGGED = {'id="f-ctx-size"': "ctx_size", 'id="f-thinking-override"': "thinking_override",
              'id="f-thinking-budget-override"': "thinking_budget_tokens_override",
              'id="f-max-tokens-override"': "max_tokens_override", 'id="f-token-limit-mode"': "token_limit_mode",
              'id="f-proxy-sampling-override-enabled"': "proxy_sampling_override_enabled",
              'id="f-loop-detect-enabled"': "loop_detect_enabled",
              'id="f-pdf-input-enabled"': "pdf_input_enabled"}

    def test_shared_fields_whisper_doesnt_read_are_tagged(self):
        for field, key in self.TAGGED.items():
            with self.subTest(field=field):
                group = _enclosing(self.html, field, "data-reads")
                self.assertIsNotNone(group, f"{field} is in no group tagged data-reads")
                self.assertIn(key, re.search(r'data-reads="([^"]*)"', group).group(1).split())

    def test_a_tagged_group_holds_no_required_field(self):
        # Hidden, a required field stops the browser from sending the form
        # ("not focusable"); the engines that read it check it themselves.
        for m in re.finditer(r'<(div)\b[^>]*data-reads="[^"]*"[^>]*>', self.html):
            group = self.html[m.start():_end(self.html, m.start())]
            self.assertNotRegex(group, r"<(input|select|textarea)\b[^>]*\brequired\b", m.group(0))

    def test_strata_still_reads_every_tagged_group(self):
        from core.engines import page_engines
        (strata,) = [e for e in page_engines() if e["name"] == "strata"]
        for keys in re.findall(r'data-reads="([^"]*)"', self.html):
            self.assertTrue(set(keys.split()) & set(strata["launch_fields"]), keys)

    def test_whisper_reads_none_of_them(self):
        from core.engines import page_engines
        (whisper,) = [e for e in page_engines() if e["name"] == "whisper"]
        for keys in re.findall(r'data-reads="([^"]*)"', self.html):
            self.assertFalse(set(keys.split()) & set(whisper["launch_fields"]), keys)

    def test_the_engine_picker_says_what_whisper_runs(self):
        tip = re.search(r'aria-label="Inference Engine help" data-tip="([^"]*)"', self.html).group(1)
        self.assertIn("whisper.cpp", tip)

    def test_recommended_models_are_reachable_from_the_engine_picker(self):
        row = _element(self.html, 'class="engine-select-row"')
        self.assertRegex(row, r'<button[^>]*id="btn-engine-models-open"[^>]*hidden')
        modal = _element(self.html, 'id="engine-models-modal"')
        for marker in ('id="engine-models-title"', 'id="engine-models-list"', 'id="btn-close-engine-models"'):
            self.assertIn(marker, modal)

    def test_whisper_ui_loads_after_engines_and_before_instances(self):
        at = self.html.find("filename='js/whisper_ui.js'")
        self.assertGreater(at, 0, "whisper_ui.js is not loaded")
        self.assertLess(self.html.index("filename='js/engines.js'"), at)
        self.assertLess(at, self.html.index("filename='js/instances.js'"))

    def test_whisper_plugs_into_the_form(self):
        src = _read(WHISPER_UI_JS) if os.path.exists(WHISPER_UI_JS) else ""
        self.assertIn("registerEngineUi('whisper',", src)
        for hook in ("onSelect", "readLaunchForm", "applyPreset", "defaultImage", "gpuHint", "onGpuState"):
            self.assertRegex(src, rf"\b{hook}\b", hook)

    def test_the_upload_limit_is_a_setting_for_all_nodes(self):
        rows = re.search(r'<h4>All nodes</h4>\s*<div class="set-rows rt-rows" data-rt-keys="([^"]*)"', self.html)
        self.assertIn("audio_upload_max_mb", rows.group(1).split(","))
        src = _read(RUNTIME_SETTINGS_JS)
        for table in ("UNITS", "LABEL", "HELP"):
            body = re.search(rf"const {table} = \{{(.*?)\n  \}};", src, re.S).group(1)
            self.assertIn("audio_upload_max_mb:", body, table)


if __name__ == "__main__":
    unittest.main()
