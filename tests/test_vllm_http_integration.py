from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

from inferproof.backends.vllm import VLLMBackend
from inferproof.clock import RealClock
from inferproof.runner import run_workload
from inferproof.workload import RequestSpec, Workload


class _VLLMHandler(BaseHTTPRequestHandler):
    payloads: ClassVar[list[dict]] = []
    lock = threading.Lock()

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_error(404)
            return
        body = json.dumps({"data": [{"id": "test-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(content_length))
        with self.lock:
            self.payloads.append(
                {
                    "path": self.path,
                    "headers": dict(self.headers),
                    "body": payload,
                }
            )

        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if payload.get("return_token_ids") is not True:
            self.send_error(400, "return_token_ids missing")
            return
        if not payload.get("messages"):
            self.send_error(400, "messages missing")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        events = [{"choices": [{"token_ids": [101], "text": "A"}]}]
        if payload.get("max_tokens", 0) > 1:
            events.append(
                {
                    "choices": [
                        {
                            "token_ids": [102, 103],
                            "delta": {"content": "BC"},
                        }
                    ]
                }
            )
        for event in events:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, format, *args):
        pass


class VLLMHTTPIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        _VLLMHandler.payloads = []
        try:
            self.server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                _VLLMHandler,
            )
        except PermissionError:
            self.skipTest("local socket binding is blocked by the sandbox")
        self.server.daemon_threads = True
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def test_chat_stream_and_concurrent_requests(self) -> None:
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        backend = VLLMBackend(
            base_url=base_url,
            model="test-model",
            timeout_s=5,
        )
        workload = Workload(
            name="vllm-http-test",
            model="test-model",
            seed=1,
            requests=(
                RequestSpec("one", "hello", 3),
                RequestSpec("two", "world", 3),
            ),
        )

        result = run_workload(
            workload,
            backend,
            RealClock(),
            concurrency=2,
        )

        self.assertEqual(result.metrics.success_count, 2)
        self.assertEqual(result.metrics.output_tokens, 6)
        self.assertEqual(len(_VLLMHandler.payloads), 2)
        for record in _VLLMHandler.payloads:
            self.assertEqual(record["path"], "/v1/chat/completions")
            self.assertEqual(record["body"]["model"], "test-model")
            self.assertEqual(
                record["body"]["chat_template_kwargs"],
                {"enable_thinking": False},
            )
        self.assertEqual(
            [trace.metadata["token_ids"] for trace in result.traces],
            [[101, 102, 103], [101, 102, 103]],
        )
        self.assertEqual(
            [trace.metadata["text"] for trace in result.traces],
            ["ABC", "ABC"],
        )

    def test_probe_reports_ready_endpoint(self) -> None:
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        backend = VLLMBackend(
            base_url=base_url,
            model="test-model",
            timeout_s=5,
        )

        report = backend.probe()

        self.assertTrue(report["passed"])
        self.assertEqual(report["models"], ["test-model"])
        self.assertTrue(report["model_present"])
        self.assertTrue(report["chat_stream_ok"])
        self.assertTrue(report["token_ids_ok"])

    def test_probe_reports_missing_model(self) -> None:
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        backend = VLLMBackend(
            base_url=base_url,
            model="other-model",
            timeout_s=5,
        )

        report = backend.probe()

        self.assertFalse(report["passed"])
        self.assertFalse(report["model_present"])

    def test_probe_uses_api_key_without_leaking_it(self) -> None:
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        backend = VLLMBackend(
            base_url=base_url,
            model="test-model",
            timeout_s=5,
            api_key="test-secret",
        )

        report = backend.probe()

        self.assertTrue(report["passed"])
        self.assertTrue(
            any(
                record["headers"].get("Authorization") == "Bearer test-secret"
                for record in _VLLMHandler.payloads
            )
        )
        self.assertNotIn("test-secret", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
