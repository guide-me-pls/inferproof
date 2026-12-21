from __future__ import annotations

import unittest

from inferproof.backends.vllm import BackendError, VLLMBackend
from inferproof.clock import VirtualClock
from inferproof.workload import RequestSpec


class VLLMBackendTest(unittest.TestCase):
    def test_reads_token_ids_and_marks_coalesced_chunks(self) -> None:
        backend = VLLMBackend(timeout_s=5)
        clock = VirtualClock()
        lines = [
            'data: {"choices":[{"token_ids":[101]}]}',
            "",
            'data: {"choices":[{"token_ids":[102,103]}]}',
            "",
            "data: [DONE]",
            "",
        ]

        trace = backend._trace_from_sse_lines(
            lines,
            request=RequestSpec(
                request_id="one", prompt="hello", max_new_tokens=3
            ),
            clock=clock,
            started_ns=clock.now_ns(),
        )

        self.assertEqual(trace.output_tokens, 3)
        self.assertEqual(trace.metadata["token_ids"], [101, 102, 103])
        self.assertEqual(trace.metadata["coalesced_chunks"], 1)
        self.assertTrue(trace.metadata["saw_done"])

    def test_rejects_chunk_count_as_token_count(self) -> None:
        backend = VLLMBackend(timeout_s=5)
        clock = VirtualClock()
        lines = [
            'data: {"choices":[{"text":"not enough evidence"}]}',
            "",
            "data: [DONE]",
            "",
        ]

        with self.assertRaisesRegex(BackendError, "no token ids"):
            backend._trace_from_sse_lines(
                lines,
                request=RequestSpec(
                    request_id="one",
                    prompt="hello",
                    max_new_tokens=3,
                ),
                clock=clock,
                started_ns=clock.now_ns(),
            )


if __name__ == "__main__":
    unittest.main()

