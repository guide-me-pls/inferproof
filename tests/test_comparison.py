from __future__ import annotations

import copy
import unittest

from inferproof.comparison import (
    ComparisonError,
    compare_run_documents,
)


def _result(
    *,
    token_ids: list[int],
    throughput: float = 100.0,
    ttft_p50: float = 20.0,
) -> dict:
    return {
        "schema_version": "0.1",
        "run_id": "run",
        "workload": {
            "schema_version": "0.1",
            "name": "test",
            "model": "model",
            "seed": 1,
            "requests": [
                {
                    "id": "one",
                    "prompt": "hello",
                    "max_new_tokens": len(token_ids),
                    "metadata": {},
                }
            ],
        },
        "backend": {"name": "mock", "config": {"kind": "synthetic"}},
        "concurrency": 1,
        "clock": "VirtualClock",
        "started_ns": 0,
        "finished_ns": 1_000_000,
        "metrics": {
            "request_count": 1,
            "success_count": 1,
            "error_count": 0,
            "output_tokens": len(token_ids),
            "wall_time_ms": 1.0,
            "output_tokens_per_second": throughput,
            "peak_memory_gb_max": 1.5,
            "latency_ms": {
                "ttft": {"p50": ttft_p50, "p95": ttft_p50},
                "tpot": {"p50": 4.0, "p95": 4.0},
                "end_to_end": {"p50": 20.0, "p95": 20.0},
            },
        },
        "requests": [
            {
                "request_id": "one",
                "started_ns": 0,
                "first_token_ns": 20_000_000,
                "finished_ns": 40_000_000,
                "token_timestamps_ns": [
                    20_000_000,
                    30_000_000,
                    40_000_000,
                ],
                "output_tokens": len(token_ids),
                "status": "ok",
                "error": None,
                "metadata": {"token_ids": token_ids},
            }
        ],
    }


class ComparisonTest(unittest.TestCase):
    def test_exact_tokens_pass_and_report_performance_delta(self) -> None:
        report = compare_run_documents(
            _result(token_ids=[1, 2, 3], throughput=100, ttft_p50=20),
            _result(token_ids=[1, 2, 3], throughput=120, ttft_p50=15),
        )

        self.assertTrue(report["accepted"])
        self.assertEqual(report["correctness"]["exact_matches"], 1)
        self.assertEqual(report["correctness"]["mismatches"], 0)
        self.assertEqual(report["correctness"]["token_agreement"], 1.0)
        throughput = report["performance"]["output_tokens_per_second"]
        self.assertAlmostEqual(throughput["percent_delta"], 20)
        ttft = report["performance"]["ttft_p50_ms"]
        self.assertAlmostEqual(ttft["percent_delta"], -25)
        self.assertEqual(
            report["performance"]["peak_memory_gb_max"]["reference"],
            1.5,
        )

    def test_token_mismatch_reports_first_divergence(self) -> None:
        report = compare_run_documents(
            _result(token_ids=[1, 2, 3]),
            _result(token_ids=[1, 9, 3]),
        )

        self.assertFalse(report["accepted"])
        request = report["correctness"]["requests"][0]
        self.assertEqual(request["status"], "mismatch")
        self.assertEqual(request["first_divergence_index"], 1)
        self.assertEqual(request["reference_token_id"], 2)
        self.assertEqual(request["candidate_token_id"], 9)
        self.assertEqual(report["correctness"]["matching_token_positions"], 2)
        self.assertEqual(report["correctness"]["compared_token_positions"], 3)
        self.assertAlmostEqual(report["correctness"]["token_agreement"], 2 / 3)

    def test_missing_token_ids_are_not_accepted(self) -> None:
        reference = _result(token_ids=[1, 2, 3])
        candidate = copy.deepcopy(reference)
        del candidate["requests"][0]["metadata"]["token_ids"]

        report = compare_run_documents(reference, candidate)

        self.assertFalse(report["accepted"])
        self.assertEqual(report["correctness"]["unverifiable"], 1)

    def test_workload_mismatch_is_not_accepted(self) -> None:
        reference = _result(token_ids=[1, 2, 3])
        candidate = copy.deepcopy(reference)
        candidate["workload"]["seed"] = 2

        report = compare_run_documents(reference, candidate)

        self.assertFalse(report["accepted"])
        self.assertFalse(report["workload"]["same"])

    def test_execution_config_mismatch_is_not_accepted(self) -> None:
        reference = _result(token_ids=[1, 2, 3])
        candidate = _result(token_ids=[1, 2, 3])
        candidate["concurrency"] = 2

        report = compare_run_documents(reference, candidate)

        self.assertFalse(report["accepted"])
        self.assertFalse(report["execution"]["same"])

    def test_backend_behavior_mismatch_is_not_accepted(self) -> None:
        reference = _result(token_ids=[1, 2, 3])
        candidate = _result(token_ids=[1, 2, 3])
        reference["backend"]["config"]["temp"] = 0.0
        candidate["backend"]["config"]["temp"] = 0.7

        report = compare_run_documents(reference, candidate)

        self.assertFalse(report["accepted"])
        self.assertFalse(report["execution"]["same"])

    def test_optimization_config_diff_is_allowed_and_reported(self) -> None:
        reference = _result(token_ids=[1, 2, 3])
        candidate = _result(token_ids=[1, 2, 3])
        reference["backend"]["config"]["kv_bits"] = None
        candidate["backend"]["config"]["kv_bits"] = 8
        reference["backend"]["config"]["chat_template_renderer"] = "transformers"
        candidate["backend"]["config"]["chat_template_renderer"] = "optimized"

        report = compare_run_documents(reference, candidate)

        self.assertTrue(report["accepted"])
        self.assertFalse(report["execution"]["identical"])
        self.assertEqual(
            report["execution"]["optimization_diff"]["kv_bits"],
            {"reference": None, "candidate": 8},
        )
        self.assertEqual(
            report["execution"]["optimization_diff"]["chat_template_renderer"],
            {"reference": "transformers", "candidate": "optimized"},
        )

    def test_duplicate_request_ids_are_rejected(self) -> None:
        reference = _result(token_ids=[1, 2, 3])
        reference["requests"].append(copy.deepcopy(reference["requests"][0]))

        with self.assertRaisesRegex(ComparisonError, "duplicate request"):
            compare_run_documents(reference, _result(token_ids=[1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
