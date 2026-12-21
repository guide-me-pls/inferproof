from __future__ import annotations

import unittest

from eval.kaggle_eval import (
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


if __name__ == "__main__":
    unittest.main()
