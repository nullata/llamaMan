# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The per-field sampling overrides (#232) are documented in every language:
the Launch settings page lists the seven fields in the form's order, with
Min P and Frequency Penalty, and says that only the fields switched on are
replaced, what a preset from before has on, the API's list and what
/v1/messages takes."""

import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGUAGES = ("en", "bg", "de", "es", "fr", "ja", "pt-BR", "ru", "zh-CN")
ROWS = ("| Temperature | `0.8` |", "| Top K | `40` |", "| Top P | `0.95` |", "| Min P | `0.05` |",
        "| Presence Penalty | `0.0` |", "| Frequency Penalty | `0.0` |", "| Repeat Penalty | `0.0` |")


def _section(lang):
    with open(os.path.join(REPO_ROOT, "docs", lang, "LAUNCH-SETTINGS.md"), encoding="utf-8") as f:
        text = f.read()
    start = text.index("Proxy-Side Sampling Overrides")
    return text[start:text.index("Speculative Decoding", start)]


class SamplingFieldsDocs(unittest.TestCase):

    def test_the_seven_fields_in_the_forms_order(self):
        for lang in LANGUAGES:
            with self.subTest(lang=lang):
                section = _section(lang)
                at = [section.find(row) for row in ROWS]
                self.assertNotIn(-1, at, [r for r, i in zip(ROWS, at) if i < 0])
                self.assertEqual(at, sorted(at))

    def test_the_list_and_what_is_on_by_default(self):
        for lang in LANGUAGES:
            with self.subTest(lang=lang):
                section = _section(lang)
                for needle in ("`proxy_sampling_fields`", '`["temperature", "min_p"]`', "`/v1/messages`"):
                    self.assertIn(needle, section)


if __name__ == "__main__":
    unittest.main()
