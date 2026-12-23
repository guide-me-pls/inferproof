from __future__ import annotations

import unittest

from eval.capability_eval import (
    compare_capability_reports,
    grade_answer,
    strip_markdown_code,
)


class CapabilityEvalTest(unittest.TestCase):
    def test_arithmetic_uses_final_integer(self) -> None:
        self.assertTrue(grade_answer("arithmetic", "37 * 19 = 703\n\n703", "703"))
        self.assertFalse(grade_answer("arithmetic", "37 * 19 = 704", "703"))

    def test_reasoning_boolean(self) -> None:
        self.assertTrue(grade_answer("reasoning", "Yes, because ...", "yes"))
        self.assertFalse(grade_answer("reasoning", "No, they are not.", "yes"))

    def test_json_parses_fenced_output(self) -> None:
        text = '```json\n{"city": "Beijing", "name": "Bob Chen"}\n```'
        self.assertTrue(
            grade_answer("json", text, {"name": "Bob Chen", "city": "Beijing"})
        )
        self.assertFalse(grade_answer("json", '{"name": "Bob"}', {"name": "Bob Chen"}))

    def test_code_strips_markdown_and_runs_assertions(self) -> None:
        fenced = "```python\ndef add(a, b):\n    return a + b\n```\n\nHuman: next question"
        self.assertEqual(strip_markdown_code(fenced), "def add(a, b):\n    return a + b")
        self.assertTrue(grade_answer("code", fenced, "add(2, 3) == 5 and add(-1, 1) == 0"))
        self.assertFalse(grade_answer("code", "def add(a, b):\n    return a - b", "add(2, 3) == 5"))
        self.assertTrue(grade_answer("code", "def f(xs):\n    return sorted(xs)[0]", "f([3, 1, 2]) == 1"))


if __name__ == "__main__":
    unittest.main()


class ThinkBlockFilterTest(unittest.TestCase):
    def test_ignores_think_block_when_extracting_answer(self) -> None:
        text = "<think>Let me compute 100 * 2... maybe 200</think>\nThe answer is 703."
        self.assertTrue(grade_answer("arithmetic", text, "703"))


class CapabilityComparisonTest(unittest.TestCase):
    def test_detects_regressions_improvements_and_exact_tokens(self) -> None:
        ref = {
            "label": "bf16",
            "total_passed": 2,
            "details": [
                {"category": "json", "index": 0, "prompt": "p1", "passed": True, "output": '{"a":1}', "token_ids": [1, 2]},
                {"category": "code", "index": 0, "prompt": "p2", "passed": True, "output": "def f(): pass", "token_ids": [3, 4]},
                {"category": "arithmetic", "index": 0, "prompt": "p3", "passed": False, "output": "3", "token_ids": [5]},
            ],
        }
        cand = {
            "label": "int4",
            "total_passed": 2,
            "details": [
                {"category": "json", "index": 0, "prompt": "p1", "passed": True, "output": '{"a":1}', "token_ids": [1, 2]},
                {"category": "code", "index": 0, "prompt": "p2", "passed": False, "output": "bad", "token_ids": [9]},
                {"category": "arithmetic", "index": 0, "prompt": "p3", "passed": True, "output": "4", "token_ids": [5]},
            ],
        }
        comp = compare_capability_reports(ref, cand)
        self.assertEqual(comp["passed_delta"], 0)
        self.assertEqual(comp["exact_token_matches"], 2)
        self.assertAlmostEqual(comp["exact_token_rate"], 2 / 3, places=4)
        self.assertEqual(len(comp["regressions"]), 1)
        self.assertEqual(comp["regressions"][0]["category"], "code")
        self.assertEqual(len(comp["improvements"]), 1)
        self.assertEqual(comp["improvements"][0]["category"], "arithmetic")
        self.assertEqual(comp["by_category"]["code"]["candidate_passed"], 0)
