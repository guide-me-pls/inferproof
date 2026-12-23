from __future__ import annotations

import unittest

from inferproof.backends.vllm import BackendError, VLLMBackend
from inferproof.clock import VirtualClock
from inferproof.workload import RequestSpec


class VLLMBackendTest(unittest.TestCase):
    def test_defaults_to_chat_completions_and_disables_thinking(self) -> None:
        backend = VLLMBackend(timeout_s=5)

        payload = backend._request_payload(
            RequestSpec(request_id="one", prompt="hello", max_new_tokens=3)
        )

        self.assertEqual(
            payload["messages"],
            [{"role": "user", "content": "hello"}],
        )
        self.assertEqual(
            payload["chat_template_kwargs"],
            {"enable_thinking": False},
        )
        self.assertNotIn("prompt", payload)

    def test_raw_prompt_mode_uses_completion_payload(self) -> None:
        backend = VLLMBackend(timeout_s=5, chat_template=False)

        payload = backend._request_payload(
            RequestSpec(request_id="one", prompt="hello", max_new_tokens=3)
        )

        self.assertEqual(payload["prompt"], "hello")
        self.assertNotIn("messages", payload)

    def test_reads_token_ids_and_marks_coalesced_chunks(self) -> None:
        backend = VLLMBackend(timeout_s=5)
        clock = VirtualClock()
        lines = [
            'data: {"choices":[{"token_ids":[101],"text":"A"}]}',
            "",
            'data: {"choices":[{"token_ids":[102,103],"delta":{"content":"BC"}}]}',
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
        self.assertEqual(trace.metadata["text"], "ABC")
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



class ConnectionPoolTest(unittest.TestCase):
    def test_client_is_reused_per_thread(self) -> None:
        backend = VLLMBackend(timeout_s=5)
        try:
            c1 = backend._get_client()
            c2 = backend._get_client()
            self.assertIs(c1, c2)
            self.assertEqual(backend.config["http_connection_pool"], "thread_local_keepalive")
        finally:
            backend.close()
        self.assertEqual(backend._all_clients, [])
