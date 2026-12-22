from __future__ import annotations

import unittest

from eval.vllm_concurrency_eval import (
    build_prompts,
    summarize_ns,
    summarize_requests,
)


class VLLMConcurrencyEvalTest(unittest.TestCase):
    def test_prompts_are_fixed_and_unique(self) -> None:
        prompts = build_prompts(3, context_repeats=2)

        self.assertEqual(len(prompts), 3)
        self.assertEqual(len(set(prompts)), 3)
        self.assertIn("Request 0", prompts[0])
        self.assertGreater(len(prompts[0]), len("Request 0"))

    def test_summary_reports_throughput_and_percentiles(self) -> None:
        summary = summarize_requests(
            [
                {
                    "status": "ok",
                    "output_tokens": 2,
                    "ttft_s": 0.1,
                    "total_s": 0.3,
                },
                {
                    "status": "ok",
                    "output_tokens": 2,
                    "ttft_s": 0.2,
                    "total_s": 0.5,
                },
            ],
            wall_s=1.0,
        )

        self.assertEqual(summary["success_count"], 2)
        self.assertEqual(summary["output_tokens"], 4)
        self.assertEqual(summary["output_tokens_per_second"], 4.0)
        self.assertEqual(summary["ttft"]["p50_ms"], 150.0)

    def test_step_summary_handles_empty_input(self) -> None:
        self.assertEqual(
            summarize_ns([]),
            {"count": 0, "p50_ms": None, "p95_ms": None},
        )


if __name__ == "__main__":
    unittest.main()
