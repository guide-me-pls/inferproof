from __future__ import annotations

import unittest

from eval.vllm_scheduler_probe import PROBE_MARKER, PROBE_SNIPPET
from eval.vllm_serve_bench import build_workload, compare_documents


class VLLMServeBenchTest(unittest.TestCase):
    def test_workload_is_fixed_and_deterministic(self) -> None:
        first = build_workload("model-a", name="fixed", requests_per_pass=16)
        second = build_workload("model-a", name="fixed", requests_per_pass=16)

        self.assertEqual(first, second)
        self.assertEqual(len(first["requests"]), 16)
        self.assertTrue(first["shared_prefix"])
        self.assertTrue(
            all(item["max_new_tokens"] == 32 for item in first["requests"])
        )

    def test_compare_documents_checks_exact_token_ids(self) -> None:
        def doc(ids: list[int], tok_s: float) -> dict:
            return {
                "run_id": "r",
                "concurrency": 2,
                "metrics": {
                    "success_count": 1,
                    "request_count": 1,
                    "output_tokens": len(ids),
                    "wall_time_ms": 100.0,
                    "output_tokens_per_second": tok_s,
                    "peak_memory_gb_max": 1.0,
                    "latency_ms": {
                        "ttft": {"p50": 20.0, "p95": 20.0},
                        "tpot": {"p50": 5.0, "p95": 5.0},
                        "end_to_end": {"p50": 40.0, "p95": 40.0},
                    },
                },
                "requests": [
                    {
                        "request_id": "a",
                        "status": "ok",
                        "token_timestamps_ns": [10, 20, 30],
                        "metadata": {"token_ids": ids},
                        "metrics": {"tpot_ms": 5.0},
                    }
                ],
            }

        report = compare_documents(doc([1, 2], 10.0), doc([1, 2], 12.0))
        self.assertTrue(report["all_tokens_identical"])
        self.assertAlmostEqual(
            report["delta_percent"]["output_tokens_per_second"], 20.0
        )

        mismatch = compare_documents(doc([1, 2], 10.0), doc([1, 3], 12.0))
        self.assertFalse(mismatch["all_tokens_identical"])

    def test_probe_snippet_is_opt_in_for_metrics(self) -> None:
        self.assertIn(PROBE_MARKER, PROBE_SNIPPET)
        self.assertIn("INFERPROOF_SCHED_PROBE", PROBE_SNIPPET)


if __name__ == "__main__":
    unittest.main()
