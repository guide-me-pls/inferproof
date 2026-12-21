from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from inferproof.quality import (
    QualityError,
    evaluate_quality,
    load_quality_suite,
)


def _result(text: str) -> dict:
    return {
        "schema_version": "0.1",
        "run_id": "run",
        "requests": [
            {
                "request_id": "one",
                "metadata": {"text": text},
            }
        ],
    }


def _suite(**case) -> dict:
    return {
        "schema_version": "0.1",
        "name": "test-quality",
        "requests": [{"request_id": "one", **case}],
    }


class QualityEvaluationTest(unittest.TestCase):
    def test_accepts_case_insensitive_required_text(self) -> None:
        report = evaluate_quality(
            _result("The KV cache reuses a long prefix."),
            _suite(
                must_contain_all=["kv cache"],
                must_contain_any=["prefix", "suffix"],
                must_not_contain=["error"],
                min_chars=20,
                regex=r"reuses.+prefix",
            ),
        )

        self.assertTrue(report["passed"])
        self.assertEqual(report["passed_count"], 1)

    def test_reports_missing_and_forbidden_text(self) -> None:
        report = evaluate_quality(
            _result("unexpected failure"),
            _suite(
                must_contain_all=["kv cache"],
                must_contain_any=["prefix", "suffix"],
                must_not_contain=["failure"],
            ),
        )

        self.assertFalse(report["passed"])
        failures = report["cases"][0]["failures"]
        self.assertEqual(len(failures), 3)

    def test_rejects_missing_output_text(self) -> None:
        with self.assertRaisesRegex(QualityError, "metadata.text"):
            evaluate_quality(
                {"requests": [{"request_id": "one", "metadata": {}}]},
                _suite(min_chars=1),
            )

    def test_rejects_missing_result_request(self) -> None:
        with self.assertRaisesRegex(QualityError, "missing request"):
            evaluate_quality(
                _result("text"),
                {
                    "schema_version": "0.1",
                    "requests": [{"request_id": "other", "min_chars": 1}],
                },
            )

    def test_loads_stable_suite_digest(self) -> None:
        suite = _suite(min_chars=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            path.write_text(json.dumps(suite), encoding="utf-8")
            loaded = load_quality_suite(path)

        self.assertEqual(len(loaded["_suite_digest"]), 64)
        self.assertEqual(
            evaluate_quality(_result("text"), loaded)["suite_digest"],
            loaded["_suite_digest"],
        )


if __name__ == "__main__":
    unittest.main()
