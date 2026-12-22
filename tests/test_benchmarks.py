from __future__ import annotations

import json
import unittest
from pathlib import Path

from inferproof.aggregation import aggregate_run_documents
from inferproof.comparison import (
    compare_run_documents,
    load_run_document,
)
from inferproof.decision import decide_from_files
from inferproof.quality import evaluate_quality_files


class CommittedBenchmarkTest(unittest.TestCase):
    def test_27b_prefix_cache_comparison_is_exact_and_faster(self) -> None:
        result = (
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "results"
            / "2026-12-22-kaggle-t4-27b-prefix"
            / "prefix-cache-qwen3.8-27b-int4.json"
        )
        document = json.loads(result.read_text(encoding="utf-8"))
        comparison = document["comparison"]

        self.assertEqual(comparison["exact_token_matches"], 6)
        self.assertEqual(comparison["request_count"], 6)
        self.assertTrue(comparison["output_tokens_identical"])
        self.assertGreater(comparison["ttft_speedup"], 3.8)
        self.assertEqual(
            document["runs"]["prefix_cache"]["summary"]["cached_tokens"]["median"],
            832,
        )
        self.assertTrue(document["workload"]["triton_force_first_config"])

    def test_mlx_baseline_results_remain_consistent(self) -> None:
        results = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        reference = load_run_document(
            results / "2026-12-21-mlx-qwen3-0.6b-4bit-repeat-1.json"
        )
        self.assertTrue(reference["reset_after_warmup"])

        for run in range(2, 5):
            candidate = load_run_document(
                results / f"2026-12-21-mlx-qwen3-0.6b-4bit-repeat-{run}.json"
            )
            report = compare_run_documents(reference, candidate)
            self.assertTrue(report["accepted"], msg=f"baseline run {run}")
            self.assertEqual(report["correctness"]["exact_matches"], 3)
            self.assertTrue(report["execution"]["same"])
            self.assertEqual(candidate["warmup_runs"], 1)
            self.assertTrue(candidate["reset_after_warmup"])
            self.assertEqual(
                candidate["backend"]["config"]["model_id"],
                "mlx-community/Qwen3-0.6B-4bit",
            )

    def test_mlx_chat_renderer_preserves_exact_tokens(self) -> None:
        results = (
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "results"
            / "2026-12-22-mlx-chat-renderer"
        )
        for run in range(1, 5):
            document = json.loads(
                (results / f"comparison-{run}.json").read_text(encoding="utf-8")
            )
            self.assertEqual(document["decision"], "accepted_exact")
            self.assertEqual(document["correctness"]["exact_matches"], 3)
            self.assertEqual(document["correctness"]["token_agreement"], 1.0)
            self.assertEqual(
                document["correctness"]["compared_token_positions"],
                56,
            )
            self.assertEqual(
                document["execution"]["optimization_diff"][
                    "chat_template_renderer"
                ],
                {"reference": "transformers", "candidate": "optimized"},
            )

    def test_rejected_kv_quantization_evidence_stays_rejected(self) -> None:
        results = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        reference = load_run_document(
            results / "2026-12-21-mlx-qwen3-0.6b-4bit-kv8-reference.json"
        )
        candidate = load_run_document(
            results / "2026-12-21-mlx-qwen3-0.6b-4bit-kv8-candidate.json"
        )

        report = compare_run_documents(reference, candidate)

        self.assertFalse(report["accepted"])
        self.assertEqual(report["correctness"]["exact_matches"], 1)
        self.assertEqual(report["correctness"]["mismatches"], 2)
        self.assertFalse(report["execution"]["identical"])
        self.assertEqual(
            report["execution"]["optimization_diff"]["kv_bits"],
            {"reference": None, "candidate": 8},
        )

    def test_prefix_cache_evidence_stays_correct_across_runs(self) -> None:
        results = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        reference = load_run_document(
            results / "2026-12-21-mlx-prefix-cache-baseline-1.json"
        )

        for run in range(1, 5):
            candidate = load_run_document(
                results
                / f"2026-12-21-mlx-prefix-cache-candidate-{run}.json"
            )
            report = compare_run_documents(reference, candidate)
            self.assertTrue(report["accepted"], msg=f"candidate run {run}")
            self.assertEqual(report["correctness"]["exact_matches"], 3)
            self.assertEqual(
                [
                    request["metadata"]["prefix_cache_hit_tokens"]
                    for request in candidate["requests"]
                ],
                [0, 102, 103],
            )

    def test_committed_repeated_runs_aggregate(self) -> None:
        results = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        documents = [
            load_run_document(
                results / f"2026-12-21-mlx-qwen3-0.6b-4bit-repeat-{run}.json"
            )
            for run in range(1, 5)
        ]

        report = aggregate_run_documents(documents)

        self.assertEqual(report["run_count"], 4)
        self.assertAlmostEqual(
            report["metrics"]["output_tokens_per_second"]["median"],
            285.0377054138475,
        )

    def test_environment_metadata_is_recorded(self) -> None:
        results = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        document = load_run_document(
            results / "2026-12-21-mlx-environment-check.json"
        )

        self.assertEqual(document["environment"]["machine"], "arm64")
        self.assertEqual(
            document["backend"]["config"]["device"]["device_name"],
            "Apple M5 Pro",
        )
        self.assertEqual(
            document["backend"]["config"]["libraries"]["mlx-lm"],
            "0.32.2",
        )

    def test_prefix_cache_unique_prefix_control_has_no_hits(self) -> None:
        results = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        for run in range(1, 3):
            document = load_run_document(
                results
                / f"2026-12-21-mlx-prefix-cache-negative-control-candidate-{run}.json"
            )
            self.assertEqual(
                [
                    request["metadata"]["prefix_cache_hit_tokens"]
                    for request in document["requests"]
                ],
                [0, 0, 0],
            )

    def test_long_prefix_cache_remains_rejected_under_exact_gate(self) -> None:
        results = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        reference = load_run_document(
            results / "2026-12-21-mlx-long-prefix-cache-baseline-1.json"
        )
        candidate = load_run_document(
            results / "2026-12-21-mlx-long-prefix-cache-candidate-1.json"
        )

        report = compare_run_documents(reference, candidate)

        self.assertFalse(report["accepted"])
        self.assertEqual(report["correctness"]["exact_matches"], 2)
        self.assertLess(report["correctness"]["token_agreement"], 1.0)
        self.assertGreater(report["correctness"]["token_agreement"], 0.9)
        self.assertEqual(
            [
                request["metadata"]["prefix_cache_hit_tokens"]
                for request in candidate["requests"]
            ],
            [0, 457, 457],
        )

    def test_long_prefix_quality_reports_pass_both_sides(self) -> None:
        root = Path(__file__).resolve().parents[1]
        results = root / "benchmarks" / "results"
        suite = root / "quality" / "long-prefix-quality.json"

        for side in ("baseline", "candidate"):
            report = evaluate_quality_files(
                results
                / f"2026-12-21-mlx-long-prefix-cache-quality-{side}.json",
                suite,
            )
            self.assertTrue(report["passed"], msg=side)
            self.assertEqual(report["passed_count"], 3)

    def test_long_prefix_decision_is_quality_compatible_not_exact(self) -> None:
        root = Path(__file__).resolve().parents[1]
        results = root / "benchmarks" / "results"

        report = decide_from_files(
            results / "2026-12-21-mlx-long-prefix-cache-quality-baseline.json",
            results / "2026-12-21-mlx-long-prefix-cache-quality-candidate.json",
            root / "quality" / "long-prefix-quality.json",
        )

        self.assertEqual(report["decision"], "quality_compatible")
        self.assertFalse(report["exact_accepted"])
        self.assertTrue(report["quality_compatible"])

    def test_committed_decision_report_matches_quality_suite_digest(self) -> None:
        root = Path(__file__).resolve().parents[1]
        decision = load_run_document(
            root
            / "benchmarks"
            / "results"
            / "2026-12-21-mlx-long-prefix-cache-quality-decision.json"
        )
        rendered = (
            root
            / "benchmarks"
            / "reports"
            / "2026-12-21-mlx-long-prefix-cache-quality-decision.html"
        ).read_text(encoding="utf-8")

        digest = decision["quality"]["suite_digest"]
        self.assertEqual(len(digest), 64)
        self.assertIn(digest[:12], rendered)
        self.assertIn("quality_compatible", rendered)


if __name__ == "__main__":
    unittest.main()
