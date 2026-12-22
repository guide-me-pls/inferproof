from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from inferproof.cli import _build_parser
from inferproof.lifecycle import (
    LifecycleError,
    audit_stage_budget,
    load_stage_catalog,
    load_stage_timing,
)


class LifecycleAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stages = load_stage_catalog()

    def test_catalog_covers_the_full_request_path(self) -> None:
        self.assertEqual(len(self.stages), 32)
        layers = {stage.layer for stage in self.stages}
        self.assertGreaterEqual(len(layers), 10)
        self.assertEqual(
            len({stage.id for stage in self.stages}),
            len(self.stages),
        )
        self.assertIn(
            "prefix_cache_lookup",
            {stage.id for stage in self.stages},
        )
        self.assertIn(
            "decode_qkv_attention",
            {stage.id for stage in self.stages},
        )

    def test_audit_identifies_host_limited_critical_path(self) -> None:
        report = audit_stage_budget(
            {
                "tokenize": 35_000_000,
                "scheduler_queue": 30_000_000,
                "batch_build": 15_000_000,
                "decode_qkv_attention": 20_000_000,
            },
            gpu_busy_ns=20_000_000,
            stages=self.stages,
        )

        self.assertEqual(report["diagnosis"], "host_queue_or_io_limited")
        self.assertAlmostEqual(report["gpu_busy_ratio"], 0.20)
        self.assertEqual(report["top_stages"][0]["id"], "tokenize")
        self.assertEqual(report["pareto_stage_count_for_80_percent"], 3)
        self.assertIn("host", report["next_actions"][0].lower())

    def test_audit_identifies_accelerator_budget(self) -> None:
        report = audit_stage_budget(
            {
                "tokenize": 2_000_000,
                "prefill_attention": 45_000_000,
                "decode_qkv_attention": 30_000_000,
                "decode_mlp_moe_gdn": 23_000_000,
            },
            gpu_busy_ns=96_000_000,
            stages=self.stages,
        )

        self.assertEqual(report["diagnosis"], "accelerator_budgeted")
        self.assertAlmostEqual(report["gpu_busy_ratio"], 0.96)
        self.assertEqual(
            report["top_stages"][0]["id"],
            "prefill_attention",
        )
        self.assertIn("roofline", report["next_actions"][0].lower())

    def test_audit_can_run_without_gpu_busy_measurement(self) -> None:
        report = audit_stage_budget(
            {"tokenize": 10, "prefill_attention": 20},
            stages=self.stages,
        )
        self.assertEqual(report["diagnosis"], "stage_budget_only")
        self.assertIsNone(report["gpu_busy_ratio"])

    def test_audit_rejects_unknown_or_impossible_budget(self) -> None:
        with self.assertRaisesRegex(LifecycleError, "unknown"):
            audit_stage_budget({"not_a_stage": 1}, stages=self.stages)
        with self.assertRaisesRegex(LifecycleError, "cannot exceed"):
            audit_stage_budget(
                {"tokenize": 10},
                gpu_busy_ns=11,
                stages=self.stages,
            )

    def test_load_stage_timing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timing.json"
            path.write_text(
                json.dumps(
                    {
                        "request_id": "req-1",
                        "gpu_busy_ns": 20,
                        "stage_ns": {"tokenize": 10, "prefill_attention": 20},
                    }
                ),
                encoding="utf-8",
            )
            timing = load_stage_timing(path)

        self.assertEqual(timing["request_id"], "req-1")
        self.assertEqual(timing["gpu_busy_ns"], 20)
        self.assertEqual(timing["stage_ns"]["tokenize"], 10)

    def test_cli_parses_lifecycle_audit(self) -> None:
        args = _build_parser().parse_args(
            [
                "lifecycle-audit",
                "--timings",
                "timings.json",
                "--gpu-busy-ns",
                "20",
                "--out",
                "audit.json",
            ]
        )
        self.assertEqual(args.command, "lifecycle-audit")
        self.assertEqual(args.gpu_busy_ns, 20)
        self.assertEqual(args.gpu_busy_target, 0.90)


if __name__ == "__main__":
    unittest.main()
