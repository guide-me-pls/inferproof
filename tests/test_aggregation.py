from __future__ import annotations

import copy
import unittest

from inferproof.aggregation import AggregationError, aggregate_run_documents


def _result(
    run_id: str,
    *,
    throughput: float,
    ttft_p50: float,
    token_ids: list[int] | None = None,
) -> dict:
    tokens = token_ids or [1, 2, 3]
    return {
        "schema_version": "0.1",
        "run_id": run_id,
        "workload": {
            "schema_version": "0.1",
            "name": "test",
            "model": "model",
            "seed": 1,
            "requests": [
                {
                    "id": "one",
                    "prompt": "hello",
                    "max_new_tokens": len(tokens),
                    "metadata": {},
                }
            ],
        },
        "backend": {"name": "mock", "config": {"kind": "synthetic"}},
        "concurrency": 1,
        "warmup_runs": 0,
        "reset_after_warmup": False,
        "clock": "VirtualClock",
        "started_ns": 0,
        "finished_ns": 1_000_000,
        "metrics": {
            "request_count": 1,
            "success_count": 1,
            "error_count": 0,
            "output_tokens": len(tokens),
            "wall_time_ms": 10.0,
            "output_tokens_per_second": throughput,
            "peak_memory_gb_max": 1.0,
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
                "output_tokens": len(tokens),
                "status": "ok",
                "error": None,
                "metadata": {"token_ids": tokens},
            }
        ],
    }


class AggregationTest(unittest.TestCase):
    def test_summarizes_matching_repeated_runs(self) -> None:
        report = aggregate_run_documents(
            [
                _result("run-1", throughput=100, ttft_p50=20),
                _result("run-2", throughput=110, ttft_p50=18),
                _result("run-3", throughput=120, ttft_p50=16),
            ]
        )

        self.assertEqual(report["run_count"], 3)
        throughput = report["metrics"]["output_tokens_per_second"]
        self.assertEqual(throughput["median"], 110)
        self.assertEqual(throughput["min"], 100)
        self.assertEqual(throughput["max"], 120)
        self.assertEqual(
            report["metrics"]["ttft_p50_ms"]["median"],
            18,
        )

    def test_rejects_token_mismatch(self) -> None:
        with self.assertRaisesRegex(AggregationError, "does not match"):
            aggregate_run_documents(
                [
                    _result("run-1", throughput=100, ttft_p50=20),
                    _result(
                        "run-2",
                        throughput=110,
                        ttft_p50=18,
                        token_ids=[1, 9, 3],
                    ),
                ]
            )

    def test_rejects_backend_config_mismatch(self) -> None:
        first = _result("run-1", throughput=100, ttft_p50=20)
        second = copy.deepcopy(first)
        second["run_id"] = "run-2"
        second["backend"]["config"]["kind"] = "different"

        with self.assertRaisesRegex(AggregationError, "different backend"):
            aggregate_run_documents([first, second])

    def test_rejects_duplicate_run_ids(self) -> None:
        first = _result("same", throughput=100, ttft_p50=20)
        second = _result("same", throughput=110, ttft_p50=18)

        with self.assertRaisesRegex(AggregationError, "unique run ids"):
            aggregate_run_documents([first, second])


if __name__ == "__main__":
    unittest.main()
