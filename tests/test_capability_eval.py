from __future__ import annotations

import unittest

from eval.capability_eval import grade_answer, strip_markdown_code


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
