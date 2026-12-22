from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.kaggle_eval import (
    _build_parser,
    _generation_output,
    _result_filename,
    check_quality,
    configure_vllm_environment,
    load_model_matrix,
    load_tasks,
    select_model,
)


class EvalMatrixTest(unittest.TestCase):
    def test_loads_recommended_models_and_tasks(self) -> None:
        matrix = load_model_matrix()
        tasks = load_tasks()

        self.assertGreaterEqual(len(matrix["models"]), 4)
        self.assertGreaterEqual(len(tasks), 5)
        self.assertEqual(
            len({task["id"] for task in tasks}),
            len(tasks),
        )
        self.assertEqual(select_model(matrix, "qwen3-4b-instruct-2507")["engine"], "vllm")
        int4 = select_model(matrix, "qwen3.8-27b-int4")
        self.assertEqual(int4["hf_id"], "RedHatAI/Qwen3.8-27B-INT4")
        self.assertEqual(int4["engine"], "vllm")
        self.assertEqual(int4["min_vram_gb"], 12)

    def test_quality_rules_are_case_insensitive(self) -> None:
        task = {
            "must_contain_any": ["Shenzhen"],
            "must_not_contain": ["error"],
        }
        self.assertTrue(check_quality("Alice lives in SHENZHEN", task)["passed"])
        self.assertFalse(check_quality("Berlin", task)["passed"])

    def test_quality_reports_forbidden_text(self) -> None:
        result = check_quality(
            "This produced an error",
            {"must_contain_any": ["error"], "must_not_contain": ["error"]},
        )
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["failures"]), 1)

    def test_generation_output_surfaces_worker_error(self) -> None:
        error = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "generation failed") as raised:
            _generation_output({"error": error})
        self.assertIs(raised.exception.__cause__, error)

    def test_generation_output_rejects_missing_result(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "produced no output"):
            _generation_output({})

    def test_result_filename_does_not_create_nested_model_path(self) -> None:
        self.assertEqual(
            _result_filename("RedHatAI/Qwen3.8-27B-INT4", "vllm"),
            "RedHatAI-Qwen3.8-27B-INT4-vllm.json",
        )

    def test_vllm_force_first_config_sets_environment(self) -> None:
        key = "VLLM_TRITON_FORCE_FIRST_CONFIG"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(key, None)
            self.assertFalse(
                configure_vllm_environment(triton_force_first_config=False)
            )
            self.assertNotIn(key, os.environ)
            self.assertTrue(
                configure_vllm_environment(triton_force_first_config=True)
            )
            self.assertEqual(os.environ[key], "1")

    def test_vllm_force_first_config_cli_flag(self) -> None:
        args = _build_parser().parse_args(
            [
                "--model",
                "qwen3.8-27b-int4",
                "--triton-force-first-config",
            ]
        )
        self.assertTrue(args.triton_force_first_config)

    def test_27b_force_first_evidence_preserves_tokens(self) -> None:
        root = Path(__file__).resolve().parents[1]
        results = root / "benchmarks" / "results" / "2026-12-22-kaggle-t4-27b"
        force_first = json.loads(
            (results / "qwen3.8-27b-int4-force-first.json").read_text(
                encoding="utf-8"
            )
        )
        warm_baseline = json.loads(
            (
                results
                / "qwen3.8-27b-int4-default-autotune-warm-cache.json"
            ).read_text(encoding="utf-8")
        )
        cli_check = json.loads(
            (results / "qwen3.8-27b-int4-cli-check.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(force_first["summary"]["quality_passed"], 5)
        self.assertEqual(warm_baseline["summary"]["quality_passed"], 5)
        self.assertEqual(cli_check["summary"]["quality_passed"], 5)
        self.assertTrue(
            cli_check["config"]["triton_force_first_config"]
        )
        self.assertEqual(
            [task["token_ids"] for task in force_first["tasks"]],
            [task["token_ids"] for task in warm_baseline["tasks"]],
        )
        self.assertEqual(
            [task["token_ids"] for task in force_first["tasks"]],
            [task["token_ids"] for task in cli_check["tasks"]],
        )
        self.assertEqual(
            len(force_first["tasks"]),
            len(warm_baseline["tasks"]),
        )


if __name__ == "__main__":
    unittest.main()
