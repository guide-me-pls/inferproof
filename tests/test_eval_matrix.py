from __future__ import annotations

import unittest

from eval.kaggle_eval import (
    _generation_output,
    _result_filename,
    check_quality,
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
        self.assertEqual(int4["min_vram_gb"], 24)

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


if __name__ == "__main__":
    unittest.main()
