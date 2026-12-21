from __future__ import annotations

import unittest

from inferproof.comparison import (
    compare_run_documents,
    load_run_document,
)


class CommittedBenchmarkTest(unittest.TestCase):
    def test_mlx_baseline_results_remain_consistent(self) -> None:
        reference = load_run_document(
            "benchmarks/results/2026-12-21-mlx-qwen3-0.6b-4bit-reference.json"
        )
        candidate = load_run_document(
            "benchmarks/results/2026-12-21-mlx-qwen3-0.6b-4bit-candidate.json"
        )

        report = compare_run_documents(reference, candidate)

        self.assertTrue(report["accepted"])
        self.assertEqual(report["correctness"]["exact_matches"], 3)
        self.assertTrue(report["execution"]["same"])
        self.assertEqual(reference["warmup_runs"], 1)
        self.assertEqual(candidate["warmup_runs"], 1)
        self.assertEqual(
            reference["backend"]["config"]["model_id"],
            "mlx-community/Qwen3-0.6B-4bit",
        )


if __name__ == "__main__":
    unittest.main()
