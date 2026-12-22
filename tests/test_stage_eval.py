from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from inferproof.cli import _build_parser
from inferproof.stage_eval import (
    StageEvalError,
    build_stage_noise_calibration,
    compare_stage_evals,
    load_stage_eval,
    load_stage_noise,
    promote_stage_eval,
    validate_stage_eval,
    write_stage_comparison,
)


def stage_eval(
    *,
    durations: tuple[int, int, int] = (100, 110, 120),
    artifact: str = "a" * 64,
    workload_digest: str = "b" * 64,
    revision: str = "rev-1",
) -> dict:
    return {
        "schema_version": "0.1",
        "kind": "stage_eval",
        "stage_id": "chat_template",
        "run_id": f"run-{revision}",
        "code": {
            "revision": revision,
            "paths": ["eval/kaggle_eval.py::_format_prompt"],
        },
        "workload": {
            "id": "template-fixed-v1",
            "digest": workload_digest,
        },
        "config": {"template": "qwen"},
        "correctness": {
            "passed": True,
            "artifact_sha256": artifact,
        },
        "environment": {
            "python": "3.12",
            "machine": "arm64",
        },
        "diagnostics": {"probe": "fixture"},
        "samples": [
            {
                "sample_id": f"task-{index}",
                "duration_ns": duration,
                "units": 1,
            }
            for index, duration in enumerate(durations)
        ],
    }


def calibration_for(document: dict) -> dict:
    return build_stage_noise_calibration(
        [
            {**document, "run_id": f"calibration-{index}"}
            for index in range(3)
        ]
    )


class StageEvalTest(unittest.TestCase):
    def test_stage_eval_validation(self) -> None:
        document = validate_stage_eval(stage_eval())
        self.assertEqual(document["stage_id"], "chat_template")
        self.assertEqual(len(document["samples"]), 3)
        self.assertEqual(document["diagnostics"]["probe"], "fixture")

    def test_self_comparison_improves_with_identical_artifact(self) -> None:
        reference = stage_eval()
        report = compare_stage_evals(
            reference,
            stage_eval(durations=(90, 95, 100), revision="rev-2"),
            calibration=calibration_for(reference),
        )

        self.assertEqual(report["decision"], "improved")
        self.assertTrue(report["accepted"])
        self.assertTrue(report["correctness"]["passed"])
        self.assertAlmostEqual(
            report["performance"]["p50_delta_percent"],
            -13.636363636363635,
        )
        self.assertGreater(report["performance"]["p50_speedup"], 1.0)

    def test_stage_comparison_rejects_artifact_change(self) -> None:
        report = compare_stage_evals(
            stage_eval(),
            stage_eval(
                durations=(90, 95, 100),
                artifact="c" * 64,
                revision="rev-2",
            ),
        )

        self.assertEqual(report["decision"], "rejected")
        self.assertFalse(report["accepted"])
        self.assertFalse(report["correctness"]["artifact_same"])

    def test_stage_comparison_rejects_workload_or_code_path_change(self) -> None:
        changed_workload = stage_eval(
            durations=(90, 95, 100),
            workload_digest="d" * 64,
            revision="rev-2",
        )
        report = compare_stage_evals(stage_eval(), changed_workload)
        self.assertEqual(report["decision"], "rejected")
        self.assertFalse(report["invariants"]["workload_same"])

        changed_path = stage_eval(durations=(90, 95, 100), revision="rev-2")
        changed_path["code"]["paths"] = ["eval/prefix_eval.py::build_prompt"]
        report = compare_stage_evals(stage_eval(), changed_path)
        self.assertEqual(report["decision"], "rejected")
        self.assertFalse(report["invariants"]["code_paths_same"])

    def test_stage_comparison_flags_mixed_tail(self) -> None:
        report = compare_stage_evals(
            stage_eval(),
            stage_eval(durations=(90, 95, 180), revision="rev-2"),
        )
        self.assertEqual(report["decision"], "mixed")
        self.assertFalse(report["accepted"])

    def test_calibration_prevents_noise_from_becoming_an_improvement(self) -> None:
        reference = stage_eval()
        noisy_calibration = build_stage_noise_calibration(
            [
                stage_eval(durations=(100, 110, 120)),
                stage_eval(durations=(90, 100, 110)),
                stage_eval(durations=(110, 120, 130)),
            ]
        )
        report = compare_stage_evals(
            reference,
            stage_eval(durations=(90, 95, 100), revision="rev-2"),
            calibration=noisy_calibration,
        )

        self.assertGreater(
            noisy_calibration["recommended_min_improvement_percent"],
            13.0,
        )
        self.assertEqual(report["decision"], "unchanged")
        self.assertFalse(report["accepted"])

    def test_stage_promotion_requires_accepted_improvement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = stage_eval(
                durations=(90, 95, 100),
                revision="rev-2",
            )
            candidate_path = root / "candidate.json"
            candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
            report = compare_stage_evals(
                stage_eval(),
                candidate,
                calibration=calibration_for(stage_eval()),
            )
            baseline = promote_stage_eval(
                report,
                candidate_path,
                root / "baseline.json",
            )
            loaded = load_stage_eval(baseline)

        self.assertEqual(loaded["code"]["revision"], "rev-2")
        self.assertEqual(loaded["stage_id"], "chat_template")

        with self.assertRaisesRegex(StageEvalError, "accepted improved"):
            promote_stage_eval(
                {**report, "decision": "unchanged", "accepted": False},
                candidate_path,
                root / "baseline.json",
            )

    def test_stage_commands_parse(self) -> None:
        parser = _build_parser()
        compare_args = parser.parse_args(
            [
                "stage-compare",
                "--reference",
                "baseline.json",
                "--candidate",
                "candidate.json",
                "--calibration",
                "calibration.json",
                "--out",
                "comparison.json",
            ]
        )
        self.assertEqual(compare_args.command, "stage-compare")
        self.assertEqual(compare_args.min_improvement_pct, 2.0)

        calibrate_args = parser.parse_args(
            [
                "stage-calibrate",
                "--runs",
                "run-1.json",
                "run-2.json",
                "run-3.json",
                "--out",
                "calibration.json",
            ]
        )
        self.assertEqual(calibrate_args.command, "stage-calibrate")

        promote_args = parser.parse_args(
            [
                "stage-promote",
                "--comparison",
                "comparison.json",
                "--candidate",
                "candidate.json",
                "--baseline",
                "baseline.json",
            ]
        )
        self.assertEqual(promote_args.command, "stage-promote")

    def test_stage_comparison_writer(self) -> None:
        report = compare_stage_evals(stage_eval(), stage_eval())
        with tempfile.TemporaryDirectory() as directory:
            path = write_stage_comparison(
                report,
                Path(directory) / "comparison.json",
            )
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["kind"], "stage_comparison")

    def test_committed_noise_negative_controls_stay_rejected(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for stage_id in ("chat_template", "tokenize"):
            baseline = load_stage_eval(
                root / "benchmarks" / "stage-baselines" / f"{stage_id}.json"
            )
            noise = load_stage_noise(
                root / "benchmarks" / "stage-noise" / f"{stage_id}.json"
            )
            comparison = json.loads(
                (
                    root
                    / "benchmarks"
                    / "stage-comparisons"
                    / f"{stage_id}-negative-control.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(noise["stage_id"], baseline["stage_id"])
            self.assertGreaterEqual(noise["run_count"], 4)
            self.assertEqual(comparison["decision"], "unchanged")
            self.assertFalse(comparison["accepted"])
            self.assertTrue(comparison["correctness"]["passed"])

    def test_committed_chat_template_native_win_stays_accepted(self) -> None:
        root = Path(__file__).resolve().parents[1]
        comparison = json.loads(
            (
                root
                / "benchmarks"
                / "stage-comparisons"
                / "chat-template-native.json"
            ).read_text(encoding="utf-8")
        )
        baseline = load_stage_eval(
            root / "benchmarks" / "stage-baselines" / "chat_template.json"
        )

        self.assertEqual(comparison["decision"], "improved")
        self.assertTrue(comparison["accepted"])
        self.assertTrue(comparison["correctness"]["artifact_same"])
        self.assertGreater(comparison["performance"]["p50_speedup"], 6.9)
        self.assertEqual(baseline["config"]["renderer"], "optimized")

    def test_committed_tokenize_negative_controls_stay_rejected(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cases = {
            "tokenize-batch-rejected.json": "regressed",
            "tokenize-backend-within-noise.json": "unchanged",
        }
        for filename, decision in cases.items():
            comparison = json.loads(
                (
                    root
                    / "benchmarks"
                    / "stage-comparisons"
                    / filename
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(comparison["stage_id"], "tokenize")
            self.assertEqual(comparison["decision"], decision)
            self.assertFalse(comparison["accepted"])
            self.assertTrue(comparison["correctness"]["passed"])

    def test_committed_tokenize_cache_win_stays_exact(self) -> None:
        root = Path(__file__).resolve().parents[1]
        comparison = json.loads(
            (
                root
                / "benchmarks"
                / "stage-comparisons"
                / "tokenize-cache-exact.json"
            ).read_text(encoding="utf-8")
        )
        baseline = load_stage_eval(
            root / "benchmarks" / "stage-baselines" / "tokenize_cache.json"
        )

        self.assertEqual(comparison["decision"], "improved")
        self.assertTrue(comparison["accepted"])
        self.assertTrue(comparison["correctness"]["artifact_same"])
        self.assertGreater(comparison["performance"]["p50_speedup"], 100)
        self.assertTrue(baseline["config"]["exact_cache_enabled"])
        self.assertEqual(baseline["diagnostics"]["tokenize_cache"]["hits"], 66)
        self.assertEqual(baseline["diagnostics"]["tokenize_cache"]["entries"], 6)

    def test_chat_template_instrumentation_migration_is_not_a_win(self) -> None:
        root = Path(__file__).resolve().parents[1]
        baseline = load_stage_eval(
            root / "benchmarks" / "stage-baselines" / "chat_template.json"
        )
        history = load_stage_eval(
            root
            / "benchmarks"
            / "stage-baselines"
            / "history"
            / "chat_template-v1.json"
        )
        comparison = json.loads(
            (
                root
                / "benchmarks"
                / "stage-comparisons"
                / "chat-template-instrumentation-negative-control.json"
            ).read_text(encoding="utf-8")
        )

        self.assertIn(
            "src/inferproof/chat_template.py::format_user_prompt",
            baseline["code"]["paths"],
        )
        self.assertNotIn(
            "src/inferproof/chat_template.py::format_user_prompt",
            history["code"]["paths"],
        )
        self.assertEqual(comparison["decision"], "unchanged")
        self.assertFalse(comparison["accepted"])
        self.assertTrue(comparison["correctness"]["artifact_same"])

    def test_committed_prefix_index_win_stays_exact(self) -> None:
        root = Path(__file__).resolve().parents[1]
        comparison = json.loads(
            (
                root
                / "benchmarks"
                / "stage-comparisons"
                / "prefix-cache-fast-block-vs-trie.json"
            ).read_text(encoding="utf-8")
        )
        baseline = load_stage_eval(
            root / "benchmarks" / "stage-baselines" / "prefix_cache_lookup.json"
        )

        self.assertEqual(comparison["decision"], "improved")
        self.assertTrue(comparison["accepted"])
        self.assertTrue(comparison["correctness"]["artifact_same"])
        self.assertGreater(comparison["performance"]["p50_speedup"], 1.1)
        self.assertEqual(
            baseline["config"]["prefix_index_impl"],
            "fast-block",
        )
        self.assertEqual(
            baseline["correctness"]["artifact_sha256"],
            "337f5f2fba9bea3bc63b208e0aa704ea298bbd6373c1d4c604b35886f916e226",
        )

    def test_committed_blake2b_block_control_stays_rejected(self) -> None:
        root = Path(__file__).resolve().parents[1]
        comparison = json.loads(
            (
                root
                / "benchmarks"
                / "stage-comparisons"
                / "prefix-cache-blake2b-vs-trie.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(comparison["decision"], "regressed")
        self.assertFalse(comparison["accepted"])
        self.assertTrue(comparison["correctness"]["artifact_same"])

    def test_committed_batch_build_win_stays_exact(self) -> None:
        root = Path(__file__).resolve().parents[1]
        comparison = json.loads(
            (
                root
                / "benchmarks"
                / "stage-comparisons"
                / "batch-build-persistent.json"
            ).read_text(encoding="utf-8")
        )
        baseline = load_stage_eval(
            root / "benchmarks" / "stage-baselines" / "batch_build.json"
        )

        self.assertEqual(comparison["decision"], "improved")
        self.assertTrue(comparison["accepted"])
        self.assertTrue(comparison["correctness"]["artifact_same"])
        self.assertGreater(comparison["performance"]["p50_speedup"], 3.9)
        self.assertEqual(baseline["config"]["batch_impl"], "persistent")
        self.assertEqual(
            baseline["correctness"]["artifact_sha256"],
            "7ccae8de8edad0f35572921781c447bd362b17743d15e7f7338f1ed71e3361ea",
        )

    def test_committed_batch_build_negative_control_stays_unchanged(self) -> None:
        root = Path(__file__).resolve().parents[1]
        comparison = json.loads(
            (
                root
                / "benchmarks"
                / "stage-comparisons"
                / "batch-build-negative-control.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(comparison["decision"], "unchanged")
        self.assertFalse(comparison["accepted"])
        self.assertTrue(comparison["correctness"]["artifact_same"])


if __name__ == "__main__":
    unittest.main()
