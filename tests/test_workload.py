from __future__ import annotations

import unittest

from inferproof.workload import WorkloadError, workload_from_dict


class WorkloadValidationTest(unittest.TestCase):
    def test_loads_minimal_workload(self) -> None:
        workload = workload_from_dict(
            {
                "name": "test",
                "model": "Qwen/Qwen3-0.6B",
                "seed": 7,
                "requests": [
                    {
                        "id": "one",
                        "prompt": "hello",
                        "max_new_tokens": 4,
                    }
                ],
            }
        )

        self.assertEqual(workload.name, "test")
        self.assertEqual(workload.seed, 7)
        self.assertEqual(workload.requests[0].request_id, "one")

    def test_renders_shared_prefix_before_request_prompt(self) -> None:
        workload = workload_from_dict(
            {
                "name": "test",
                "model": "model",
                "shared_prefix": "shared context",
                "requests": [
                    {"id": "one", "prompt": "question", "max_new_tokens": 1}
                ],
            }
        )

        self.assertEqual(
            workload.prompt_for(workload.requests[0]),
            "shared context\n\nquestion",
        )

    def test_rejects_duplicate_request_ids(self) -> None:
        with self.assertRaisesRegex(WorkloadError, "duplicate request id"):
            workload_from_dict(
                {
                    "name": "test",
                    "model": "model",
                    "requests": [
                        {"id": "same", "prompt": "a", "max_new_tokens": 1},
                        {"id": "same", "prompt": "b", "max_new_tokens": 1},
                    ],
                }
            )

    def test_rejects_non_positive_output_length(self) -> None:
        with self.assertRaisesRegex(WorkloadError, "at least one token"):
            workload_from_dict(
                {
                    "name": "test",
                    "model": "model",
                    "requests": [
                        {"id": "one", "prompt": "hello", "max_new_tokens": 0}
                    ],
                }
            )


if __name__ == "__main__":
    unittest.main()

