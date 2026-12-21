from __future__ import annotations

import unittest

from inferproof.report import render_report


class ReportTest(unittest.TestCase):
    def test_renders_quality_compatible_report(self) -> None:
        report = {
            "decision": "quality_compatible",
            "workload": {"name": "demo", "model": "model"},
            "backends": {"reference": "mlx", "candidate": "mlx"},
            "correctness": {
                "exact_matches": 2,
                "request_count": 3,
                "token_agreement": 0.9375,
            },
            "execution": {
                "same": True,
                "identical": False,
                "optimization_diff": {"prefix_cache": {"reference": False, "candidate": True}},
            },
            "quality": {
                "suite": "quality",
                "suite_digest": "a" * 64,
                "compatible": True,
                "reference": {"passed": True, "passed_count": 3, "case_count": 3},
                "candidate": {"passed": True, "passed_count": 3, "case_count": 3},
            },
            "performance": {
                "output_tokens_per_second": {
                    "reference": 100.0,
                    "candidate": 120.0,
                    "percent_delta": 20.0,
                    "direction": "higher_is_better",
                },
                "ttft_p50_ms": {
                    "reference": 20.0,
                    "candidate": 10.0,
                    "percent_delta": -50.0,
                    "direction": "lower_is_better",
                },
            },
        }

        rendered = render_report(report)

        self.assertIn("quality_compatible", rendered)
        self.assertIn("93.8%", rendered)
        self.assertIn("120.0", rendered)
        self.assertIn("+20.00%", rendered)
        self.assertIn("prefix_cache", rendered)

    def test_escapes_untrusted_text(self) -> None:
        rendered = render_report(
            {
                "decision": "rejected",
                "workload": {"name": "<script>alert(1)</script>"},
                "backends": {},
                "correctness": {},
                "execution": {},
            }
        )

        self.assertNotIn("<script>alert(1)</script>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)


if __name__ == "__main__":
    unittest.main()
