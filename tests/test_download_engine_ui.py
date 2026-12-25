# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The Downloads dialog doesn't ask which files to fetch (#206, step 4).

A whole-repo download made for an engine fetches only the files that engine
runs; the API takes the engine (tests/test_repo_download_filter.py). The
dialog has no choice for it: an engine like vLLM will pick its files on its
own when it's added, and a download for no engine fetches every file."""

import os
import re
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from core.engines import ENGINES
from core.engines.base import Engine

JS_DIR = os.path.join(REPO_ROOT, "static", "js")


class Weights(Engine):
    name = "weights"
    label = "Weights"

    def repo_download_files(self, names):
        return [n for n in names if n.endswith((".json", ".safetensors"))]


def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


class NoFileChoice(unittest.TestCase):

    def test_the_dialog_has_no_file_choice(self):
        html = _read("templates", "index.html")
        start = html.index('<form id="download-form"')
        form = html[start:html.index("</form>", start)]
        self.assertFalse('id="d-engine' in form, "the download form still has the file choice")
        self.assertFalse("Files to fetch" in form, "the download form still says Files to fetch")
        self.assertFalse(re.search(r"#d-engine-row", _read("static", "css", "style.css")),
                         "style.css still styles the removed file choice")

    def test_a_download_from_the_dialog_sends_no_engine(self):
        js = _read("static", "js", "downloads.js")
        self.assertFalse(re.search(r"body\.engine\s*=", js), "downloads.js still sends an engine")
        self.assertFalse("d-engine" in js, "downloads.js still fills the file choice")

    def test_the_page_helpers_have_no_file_choice(self):
        self.assertFalse("downloadEngineOptions" in _read("static", "js", "engine_ui.js"),
                         "engine_ui.js still has the dialog's choice helper")

    def test_engine_descriptions_say_nothing_about_repo_files(self):
        # The flag only fed the dialog's choice.
        for eng in (Weights(), ENGINES["llamacpp"], ENGINES["strata"]):
            self.assertFalse("picks_repo_files" in eng.static_description(),
                             f"{eng.name}'s description still has picks_repo_files")

    def test_an_engine_still_picks_its_files_behind_the_scenes(self):
        self.assertEqual(Weights().repo_download_files(["a.json", "b.safetensors", "original/c.pth"]),
                         ["a.json", "b.safetensors"])
        for name in ("llamacpp", "strata"):
            self.assertIsNone(ENGINES[name].repo_download_files(["a.gguf"]), name)


if __name__ == "__main__":
    unittest.main()
