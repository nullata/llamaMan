# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Speech to text with whisper.cpp (#227) is documented in every language."""

import os
import re
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGUAGES = ("en", "bg", "de", "es", "fr", "ja", "pt-BR", "ru", "zh-CN")


def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def _readme(lang):
    return _read("README.md") if lang == "en" else _read("docs", lang, "README.md")


def _page(lang, page):
    return _readme(lang) if page == "README.md" else _read("docs", lang, page)


def _slug(heading):
    """The anchor GitHub gives a heading."""
    s = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return s.replace(" ", "-")


class WhisperDocs(unittest.TestCase):

    def check(self, page, *needles, langs=LANGUAGES):
        for lang in langs:
            text = _page(lang, page)
            for needle in needles:
                with self.subTest(lang=lang, page=page, needle=needle):
                    self.assertTrue(needle in text, f"{needle!r} missing from {lang}/{page}")

    def test_the_page_gets_a_model_and_launches_it(self):
        self.check("WHISPER.md", "ggerganov/whisper.cpp", "ggml-", "**Inference Engine**", "**Models**",
                   "**Language**", "**Threads**", "**CPU only**", "**Max Concurrent**")

    def test_the_page_names_the_images(self):
        self.check("WHISPER.md", "ghcr.io/ggml-org/whisper.cpp:main", ":main-cuda", ":main-vulkan",
                   ":main-intel", "--no-gpu", "**Settings → Docker Images**")

    def test_the_page_documents_the_api(self):
        self.check("WHISPER.md", "/v1/audio/transcriptions", "/v1/audio/translations",
                   "multipart/form-data", "`response_format`", "`verbose_json`", "`srt`", "`vtt`",
                   "`413`", "`422`", "**Largest audio upload**", "**Settings → Node & limits**",
                   "/v1/models", "/api/tags")

    def test_the_page_documents_the_log(self):
        self.check("WHISPER.md", "sha256", '<a id="request-log"></a>', langs=LANGUAGES[1:])
        self.check("WHISPER.md", "sha256", "## Request log", langs=("en",))

    def test_the_page_says_the_audio_stays_off_the_disk(self):
        self.check("WHISPER.md", "`tmpfs`", "`/tmp`")

    def test_every_translation_keeps_the_english_anchors(self):
        en = _read("docs", "en", "WHISPER.md")
        anchors = [_slug(h) for h in re.findall(r"^## (.+)$", en, re.M)]
        self.assertGreaterEqual(len(anchors), 4, anchors)
        for lang in LANGUAGES[1:]:
            text = _read("docs", lang, "WHISPER.md")
            for a in anchors:
                with self.subTest(lang=lang, anchor=a):
                    self.assertIn(f'<a id="{a}"></a>', text)

    def test_links_to_the_page_land_on_a_heading(self):
        en = _read("docs", "en", "WHISPER.md")
        anchors = {_slug(h) for h in re.findall(r"^#{1,3} (.+)$", en, re.M)}
        for lang in LANGUAGES:
            for page in ("README.md", "API.md", "MODELS.md", "LAUNCH-SETTINGS.md",
                         "TROUBLESHOOTING.md", "CONFIGURATION.md"):
                for a in re.findall(r"WHISPER\.md#([\w-]+)", _page(lang, page)):
                    with self.subTest(lang=lang, page=page, anchor=a):
                        self.assertIn(a, anchors)

    def test_the_readme_names_the_engine_and_links_the_page(self):
        self.check("README.md", "whisper.cpp", "https://github.com/ggml-org/whisper.cpp")
        self.check("README.md", "docs/en/WHISPER.md", langs=("en",))
        self.check("README.md", '(WHISPER.md)', langs=LANGUAGES[1:])

    def test_the_api_reference_names_the_routes_and_options(self):
        self.check("API.md", "/v1/audio/transcriptions", "/v1/audio/translations", "`whisper`",
                   "whisper_cpu_only", "whisper_threads", "whisper_language",
                   "/api/engines/whisper/download", "WHISPER.md")

    def test_the_other_pages_point_to_it(self):
        self.check("MODELS.md", "whisper.cpp", "WHISPER.md")
        self.check("LAUNCH-SETTINGS.md", "whisper.cpp", "WHISPER.md")
        self.check("CONFIGURATION.md", "WHISPER.md")
        self.check("TROUBLESHOOTING.md", "`413`", "**CPU only**", "WHISPER.md")

    def test_dockerhub_names_the_engine(self):
        text = _read("docs", "en", "DOCKERHUB.md")
        for needle in ("whisper.cpp", "https://github.com/ggml-org/whisper.cpp",
                       "https://github.com/nullata/llamaman/blob/main/docs/en/WHISPER.md"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
