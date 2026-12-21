from __future__ import annotations

import copy
import unittest

from inferproof.decision import decide_run_documents


def _result(text: str, token_ids: list[int]) -> dict:
    return {
        "schema_version": "0.1",
        "run_id": "-".join(str(item) for item in token_ids),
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
        "backend": {"name": "mock", "config": {}},
        "concurrency": 1,
        "warmup_runs": 0,
        "reset_after_warmup": False,
        "clock": "VirtualClock",
        "started_ns": 0,
        "finished_ns": 1_000_000,
        "metrics": {
            "output_tokens": len(token_ids),
            "wall_time_ms": 1.0,
            "output_tokens_per_second": 100.0,
            "latency_ms": {
                "ttft": {"p50": 1.0, "p95": 1.0},
                "tpot": {"p50": 1.0, "p95": 1.0},
                "end_to_end": {"p50": 1.0, "p95": 1.0},
            },
        },
        "requests": [
            {
                "request_id": "one",
                "status": "ok",
                "metadata": {"token_ids": token_ids, "text": text},
            }
        ],
    }


def _suite() -> dict:
    return {
        "schema_version": "0.1",
        "name": "quality",
        "requests": [
            {
                "request_id": "one",
                "must_contain_all": ["answer"],
            }
        ],
    }


class DecisionTest(unittest.TestCase):
    def test_exact_match_is_accepted_exact(self) -> None:
        report = decide_run_documents(
            _result("answer", [1, 2]),
            _result("answer", [1, 2]),
            _suite(),
        )

        self.assertEqual(report["decision"], "accepted_exact")
        self.assertTrue(report["exact_accepted"])

    def test_changed_tokens_with_quality_is_quality_compatible(self) -> None:
        report = decide_run_documents(
            _result("answer", [1, 2]),
            _result("answer", [1, 9]),
            _suite(),
        )

        self.assertEqual(report["decision"], "quality_compatible")
        self.assertFalse(report["exact_accepted"])
        self.assertTrue(report["quality_compatible"])

    def test_changed_tokens_without_quality_is_rejected(self) -> None:
        report = decide_run_documents(
            _result("answer", [1, 2]),
            _result("answer", [1, 9]),
        )

        self.assertEqual(report["decision"], "rejected")
        self.assertFalse(report["quality_compatible"])

    def test_failed_quality_is_rejected(self) -> None:
        report = decide_run_documents(
            _result("answer", [1, 2]),
            _result("unexpected", [1, 9]),
            copy.deepcopy(_suite()),
        )

        self.assertEqual(report["decision"], "rejected")
        self.assertFalse(report["quality_compatible"])


if __name__ == "__main__":
    unittest.main()
