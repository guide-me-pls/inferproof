from __future__ import annotations

import unittest

from inferproof.batch_schedule import (
    BatchConfig,
    PersistentBatchBuilder,
    ReferenceBatchBuilder,
    RequestInput,
)

REQUESTS = [
    RequestInput("late", 2, 1, 9, 3),
    RequestInput("first", 0, 5, 5, 2),
    RequestInput("middle", 1, 5, 7, 1),
    RequestInput("short", 0, 2, 2, 2),
]
CONFIG = BatchConfig(
    max_batch_tokens=8,
    max_num_seqs=3,
    prefill_chunk_tokens=4,
)


class BatchScheduleTest(unittest.TestCase):
    def test_persistent_plan_matches_reference(self) -> None:
        reference = ReferenceBatchBuilder(REQUESTS, CONFIG).run(8)
        persistent = PersistentBatchBuilder(REQUESTS, CONFIG).run(8)

        self.assertEqual(persistent, reference)
        self.assertEqual(len(reference), 8)
        self.assertGreater(
            sum(len(step.request_indices) for step in reference),
            0,
        )

    def test_plan_respects_batch_budget_and_sequence_limit(self) -> None:
        trace = PersistentBatchBuilder(REQUESTS, CONFIG).run(8)

        for step in trace:
            self.assertLessEqual(len(step.request_indices), CONFIG.max_num_seqs)
            self.assertLessEqual(
                sum(step.prefill_tokens) + sum(step.decode_tokens),
                CONFIG.max_batch_tokens,
            )

    def test_arrival_and_completion_are_deterministic(self) -> None:
        trace = PersistentBatchBuilder(REQUESTS, CONFIG).run(8)
        seen = {index for step in trace for index in step.request_indices}

        self.assertNotIn(0, trace[0].request_indices)
        self.assertIn(1, trace[0].request_indices)
        self.assertEqual(seen, {0, 1, 2, 3})

    def test_invalid_settings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "arrival_step"):
            RequestInput("bad", -1, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "max_batch_tokens"):
            BatchConfig(0, 1, 1)
        with self.assertRaisesRegex(ValueError, "steps"):
            ReferenceBatchBuilder(REQUESTS, CONFIG).run(0)


if __name__ == "__main__":
    unittest.main()
