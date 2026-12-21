from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import ClassVar

from inferproof.backends.mock import MockBackend
from inferproof.clock import VirtualClock
from inferproof.events import RequestTrace
from inferproof.runner import run_workload, write_result
from inferproof.workload import RequestSpec, Workload


class _BarrierBackend:
    name = "barrier"
    max_concurrency = 2
    config: ClassVar[dict[str, str]] = {"kind": "test"}

    def __init__(self) -> None:
        self._barrier = threading.Barrier(2)

    def generate(self, request: RequestSpec, clock) -> RequestTrace:
        started_ns = clock.now_ns()
        self._barrier.wait(timeout=1)
        finished_ns = clock.now_ns()
        return RequestTrace(
            request_id=request.request_id,
            started_ns=started_ns,
            token_timestamps_ns=(finished_ns,),
            finished_ns=finished_ns,
        )


class _ResettableBackend(MockBackend):
    def __init__(self) -> None:
        super().__init__(ttft_ms=20, tpot_ms=4)
        self.reset_count = 0

    def reset_state(self) -> None:
        self.reset_count += 1


class _PromptRecordingBackend(MockBackend):
    def __init__(self) -> None:
        super().__init__(ttft_ms=0, tpot_ms=0)
        self.prompts: list[str] = []

    def generate(self, request, clock):
        self.prompts.append(request.prompt)
        return super().generate(request, clock)


class RunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.workload = Workload(
            name="unit",
            model="Qwen/Qwen3-0.6B",
            seed=1,
            requests=(
                RequestSpec(
                    request_id="one",
                    prompt="hello",
                    max_new_tokens=3,
                ),
                RequestSpec(
                    request_id="two",
                    prompt="world",
                    max_new_tokens=5,
                ),
            ),
        )

    def test_runs_all_requests_with_shared_clock(self) -> None:
        result = run_workload(
            self.workload,
            MockBackend(ttft_ms=20, tpot_ms=4),
            VirtualClock(),
        )

        self.assertEqual(result.metrics.request_count, 2)
        self.assertEqual(result.metrics.output_tokens, 8)
        self.assertAlmostEqual(result.traces[0].started_ns, 0)
        self.assertEqual(
            result.traces[0].metadata["token_count_source"],
            "synthetic",
        )
        self.assertEqual(
            len(result.traces[0].metadata["token_ids"]),
            self.workload.requests[0].max_new_tokens,
        )
        self.assertAlmostEqual(result.metrics.ttft_p50_ms or 0, 20)
        self.assertAlmostEqual(result.metrics.tpot_p50_ms or 0, 4)

    def test_result_is_json_serializable(self) -> None:
        result = run_workload(
            self.workload,
            MockBackend(ttft_ms=20, tpot_ms=4),
            VirtualClock(),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            write_result(result, path)
            document = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(document["schema_version"], "0.1")
        self.assertEqual(document["concurrency"], 1)
        self.assertEqual(document["warmup_runs"], 0)
        self.assertFalse(document["reset_after_warmup"])
        self.assertEqual(document["clock"], "VirtualClock")
        self.assertIn("python", document["environment"])
        self.assertIn("platform", document["environment"])
        self.assertEqual(document["metrics"]["request_count"], 2)
        self.assertEqual(len(document["requests"]), 2)
        self.assertEqual(document["backend"]["name"], "mock")

    def test_concurrent_requests_are_in_flight_together(self) -> None:
        result = run_workload(
            self.workload,
            _BarrierBackend(),
            VirtualClock(),
            concurrency=2,
        )

        self.assertEqual(result.metrics.success_count, 2)
        self.assertEqual(
            [trace.request_id for trace in result.traces],
            ["one", "two"],
        )

    def test_rejects_concurrency_above_backend_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "at most concurrency=2"):
            run_workload(
                self.workload,
                _BarrierBackend(),
                VirtualClock(),
                concurrency=3,
            )

    def test_warmup_is_not_in_measured_traces(self) -> None:
        result = run_workload(
            self.workload,
            MockBackend(ttft_ms=20, tpot_ms=4),
            VirtualClock(),
            warmup_runs=2,
        )

        self.assertEqual(result.warmup_runs, 2)
        self.assertEqual(result.metrics.request_count, 2)
        self.assertEqual(
            [trace.request_id for trace in result.traces],
            ["one", "two"],
        )

    def test_resets_backend_state_after_warmup(self) -> None:
        backend = _ResettableBackend()

        result = run_workload(
            self.workload,
            backend,
            VirtualClock(),
            warmup_runs=1,
        )

        self.assertEqual(backend.reset_count, 1)
        self.assertTrue(result.reset_after_warmup)

    def test_shared_prefix_is_rendered_for_backend(self) -> None:
        workload = Workload(
            name="prefix",
            model="model",
            seed=1,
            shared_prefix="shared context",
            requests=(
                RequestSpec("one", "first question", 1),
                RequestSpec("two", "second question", 1),
            ),
        )
        backend = _PromptRecordingBackend()

        run_workload(workload, backend, VirtualClock())

        self.assertEqual(
            backend.prompts,
            [
                "shared context\n\nfirst question",
                "shared context\n\nsecond question",
            ],
        )


if __name__ == "__main__":
    unittest.main()

