from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval.summarize_serve_eval import summarize_directory


class A10ServeSummaryTest(unittest.TestCase):
    def test_summarizes_manifests_into_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, passed in (("m1", 34), ("m2", 33)):
                manifest = {
                    "label": label,
                    "server_ready_s": 42.0,
                    "capability": {
                        "total_passed": passed,
                        "total_count": 36,
                        "categories": {
                            "arithmetic": {"passed": 12, "total": 12},
                            "reasoning": {"passed": 11, "total": 12},
                            "json": {"passed": 6, "total": 6},
                            "code": {"passed": 5, "total": 6},
                        },
                    },
                    "determinism_c1_vs_batch": {
                        "exact_token_matches": 15,
                        "items": 16,
                    },
                    "concurrency_sweep": [
                        {
                            "concurrency": 1,
                            "output_tokens_per_second": 42.5,
                            "ttft_p50_ms": 100.0,
                            "ttft_p95_ms": 120.0,
                            "tpot_p50_ms": 20.0,
                            "engine_delta": {"vllm:kv_cache_usage_perc": 0.12},
                        }
                    ],
                    "prefix_ab": {
                        "per_question": [
                            {
                                "cold_ttft_ms": 200.0,
                                "warm_ttft_mean_ms": 150.0,
                                "later_passes_exact_to_first": 7,
                                "later_passes_count": 8,
                            }
                        ]
                    },
                    "kv_stress": {
                        "concurrency": 48,
                        "requests": 192,
                        "summary": {
                            "output_tokens_per_second": 200.0,
                            "ttft_p50_ms": 500.0,
                        },
                        "engine_metrics_delta": {
                            "vllm:num_preemptions_total": 3.0,
                            "vllm:kv_cache_usage_perc": 0.98,
                        },
                    },
                }
                sub = root / label
                sub.mkdir()
                (sub / f"manifest-{label}.json").write_text(json.dumps(manifest))
                cap = {
                    "label": label,
                    "total_passed": passed,
                    "details": [
                        {
                            "category": "arithmetic",
                            "index": 0,
                            "prompt": "p",
                            "passed": True,
                            "output": "4",
                            "token_ids": [1],
                        }
                    ],
                }
                (sub / f"capability-{label}.json").write_text(json.dumps(cap))

            out = root / "summary.md"
            text = summarize_directory(root, out)
            self.assertTrue(out.exists())
            self.assertIn("| `m1` | 42.0 | 34/36", text)
            self.assertIn("| `m1` | 200.0 | 150.0 | -25.0% | 7/8 |", text)
            self.assertIn("passed_delta=-1", text)


if __name__ == "__main__":
    unittest.main()
