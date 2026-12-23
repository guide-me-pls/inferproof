from __future__ import annotations

import json
import unittest
from pathlib import Path

from inferproof.quality import evaluate_quality, load_quality_suite
from inferproof.workload import workload_from_dict

ROOT = Path(__file__).resolve().parents[1]


class CapabilityGateAssetTest(unittest.TestCase):
    def test_workload_and_suite_ids_match_and_regexes_compile(self) -> None:
        workload_doc = json.loads(
            (ROOT / "workloads/capability-gate.json").read_text(encoding="utf-8")
        )
        workload = workload_from_dict(workload_doc)
        suite = load_quality_suite(ROOT / "quality/capability-gate.json")
        self.assertEqual(len(workload.requests), 22)
        # Simulate passing answers for a subset to verify evaluate_quality wiring
        fake_result = {
            "requests": [
                {"request_id": req.request_id, "metadata": {"text": "placeholder"}}
                for req in workload.requests
            ]
        }
        report = evaluate_quality(fake_result, suite)
        self.assertEqual(report["case_count"], 22)
        self.assertEqual(report["passed_count"], 0)

    def test_suite_rejects_mismatched_ids(self) -> None:
        from inferproof.quality import QualityError

        suite = load_quality_suite(ROOT / "quality/capability-gate.json")
        bad = {
            "requests": [{"request_id": "missing", "metadata": {"text": "x"}}]
        }
        with self.assertRaises(QualityError):
            evaluate_quality(bad, suite)


if __name__ == "__main__":
    unittest.main()
