from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "eval" / "prefix_eval.py"


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location("prefix_eval", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load eval/prefix_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    """Whitespace tokenizer with a chat template, enough for the helpers."""

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> dict[str, list[str]]:
        return {"input_ids": text.split()}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        parts = [f"<{message['role']}>{message['content']}" for message in messages]
        return "\n".join(parts) + ("\n<assistant>" if add_generation_prompt else "")


def requests_with_ttft(ttfts: list[float], tokens: int = 8) -> dict[str, Any]:
    return {
        "requests": [
            {
                "ttft_s": ttft,
                "total_s": ttft + 0.05,
                "output_tokens": tokens,
                "token_ids": [1] * tokens,
            }
            for ttft in ttfts
        ]
    }


class PrefixEvalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_module()

    def test_build_shared_document_reaches_target(self) -> None:
        tokenizer = FakeTokenizer()
        document = self.module.build_shared_document(tokenizer, 200)
        self.assertGreaterEqual(len(tokenizer(document)["input_ids"]), 200)
        for _, value in self.module.FACTS:
            self.assertIn(value, document)

    def test_build_prompt_keeps_document_and_question(self) -> None:
        tokenizer = FakeTokenizer()
        prompt = self.module.build_prompt(
            tokenizer,
            "shared doc",
            "what is the region?",
        )
        self.assertIn("shared doc", prompt)
        self.assertIn("what is the region?", prompt)
        self.assertTrue(prompt.endswith("<assistant>"))

    def test_compare_reports_speedup_and_exact_matches(self) -> None:
        baseline = requests_with_ttft([0.5, 0.5, 0.5, 0.5])
        cached = requests_with_ttft([0.5, 0.05, 0.05, 0.05])
        result = self.module.compare(baseline, cached)
        self.assertEqual(result["exact_token_matches"], 4)
        self.assertEqual(result["request_count"], 4)
        self.assertTrue(result["output_tokens_identical"])
        self.assertEqual(
            result["median_ttft_after_first_s"],
            {
                "no_prefix_cache": 0.5,
                "prefix_cache": 0.05,
            },
        )
        self.assertEqual(result["ttft_speedup"], 10.0)

    def test_compare_flags_divergent_outputs(self) -> None:
        baseline = requests_with_ttft([0.5, 0.4])
        cached = requests_with_ttft([0.5, 0.1], tokens=7)
        result = self.module.compare(baseline, cached)
        self.assertEqual(result["exact_token_matches"], 0)
        self.assertFalse(result["output_tokens_identical"])

    def test_summary_handles_missing_values(self) -> None:
        summary = self.module._summary([None, None])
        self.assertIsNone(summary["median"])
        self.assertIsNone(summary["p95"])
        self.assertEqual(
            self.module._percentile([1.0, 2.0, 3.0, 4.0], 0.5),
            2.5,
        )

    def test_force_first_config_sets_environment(self) -> None:
        key = "VLLM_TRITON_FORCE_FIRST_CONFIG"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(key, None)
            enabled = self.module.configure_vllm_environment(
                triton_force_first_config=True
            )
            self.assertTrue(enabled)
            self.assertEqual(os.environ[key], "1")


if __name__ == "__main__":
    unittest.main()
