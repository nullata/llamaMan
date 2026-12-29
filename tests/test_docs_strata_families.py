# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The Strata families added for #229 are documented in every language."""

import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGUAGES = ("en", "bg", "de", "es", "fr", "ja", "pt-BR", "ru", "zh-CN")


def _page(lang):
    with open(os.path.join(REPO_ROOT, "docs", lang, "STRATA.md"), encoding="utf-8") as f:
        return f.read()


class StrataFamilyDocs(unittest.TestCase):

    def check(self, *needles):
        for lang in LANGUAGES:
            text = _page(lang)
            for needle in needles:
                with self.subTest(lang=lang, needle=needle):
                    self.assertTrue(needle in text, f"{needle!r} missing from {lang}/STRATA.md")

    def test_muse_glimmer(self):
        self.check("Muse-Glimmer", "`GLIMMER_FAMILIES`", "`MODELS_DIR/strata/glimmer/`", "`strata/glimmer-<build>`",
                   "`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`", "`unsloth/Muse-Glimmer-1.5-30B-GGUF`",
                   "`strata_mtp`", "`strata_parallel`", "1M", "xhigh")
        self.check("(#muse-glimmer-15-30b)")

    def test_hy41_flash(self):
        self.check("Hy4.1-Flash", "`AngelSlim/Hy4.1-flash-GGUF`", "`Xylolabs/Hy4.1-flash-GGUF`",
                   "`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`", "`strata-engine/Hy4.1-Flash-Strata`",
                   "`legacy_models`", "`Hy4.1-flash-Engram-BF16.gguf`")

    def test_nemochonk(self):
        self.check("NemoChonk-Nano-95B-A7B", "`NEMOCHONK_FAMILIES`", "`strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`",
                   "`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`",
                   "`Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata`",
                   "`MODELS_DIR/strata/nemochonk/`", "`tokenizer/`", "`strata/nemochonk-<build>`", "DMTP5", "xhigh")
        self.check("(#nemochonk-nano-95b-a7b)")

    def test_deepseek(self):
        self.check("DeepSeek-V4.1-Flash-1214", "`DSV41_FAMILIES`", "`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`",
                   "`deepseek-ai/DeepSeek-V4.1-Flash-1214`", "IQ4_NL", "MXFP8", "`MODELS_DIR/strata/deepseek41/`",
                   "`strata/deepseek41-<build>`", "DSpark-3", "`strata_parallel`", "xhigh")
        self.check("(#deepseek-v41-flash-1214)")

    def test_qwen4_gguf_builds_from_other_repos(self):
        self.check("`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`", "`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF`",
                   "`Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`", "`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`",
                   "`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`", "`<file>-00002-of-00002.gguf`")


if __name__ == "__main__":
    unittest.main()
