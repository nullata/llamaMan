# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The Anthropic Messages API (#201) is documented in every language."""

import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGUAGES = ("en", "bg", "de", "es", "fr", "ja", "pt-BR", "ru", "zh-CN")


def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def _readme(lang):
    return _read("README.md") if lang == "en" else _read("docs", lang, "README.md")


class AnthropicDocs(unittest.TestCase):

    def check(self, page, *needles):
        for lang in LANGUAGES:
            text = _readme(lang) if page == "README.md" else _read("docs", lang, page)
            for needle in needles:
                with self.subTest(lang=lang, page=page, needle=needle):
                    self.assertTrue(needle in text, f"{needle!r} missing from {lang}/{page}")

    def test_api_documents_the_routes_the_key_header_and_the_error_shape(self):
        self.check("API.md", "/v1/messages", "/v1/messages/count_tokens", "/v1/models/<id>",
                   "x-api-key", '"type": "error"', "not_found_error",
                   '<a id="ollama--openai-compat"></a>')

    def test_eviction_toggle_names_the_anthropic_api(self):
        self.check("MODELS.md", "Anthropic")
        self.check("TROUBLESHOOTING.md", "Anthropic")

    def test_loop_detection_names_the_anthropic_terminator(self):
        self.check("LAUNCH-SETTINGS.md", "/v1/messages", "message_stop")

    def test_overview_pages_name_the_anthropic_api(self):
        self.check("ARCHITECTURE.md", "Anthropic")
        self.check("README.md", "Anthropic", "/v1/messages")

    def test_dockerhub_names_the_anthropic_api(self):
        self.assertTrue("Anthropic" in _read("docs", "en", "DOCKERHUB.md"), "missing from DOCKERHUB.md")

    def test_settings_toggle_names_the_anthropic_api(self):
        self.assertTrue("Allow the OpenAI and Anthropic APIs to evict admin-launched models"
                        in _read("templates", "index.html"), "missing from templates/index.html")


if __name__ == "__main__":
    unittest.main()
