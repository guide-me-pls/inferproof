from __future__ import annotations

import zlib
from typing import Any

from inferproof.clock import Clock
from inferproof.events import RequestTrace
from inferproof.workload import RequestSpec


class MockBackend:
    """Synthetic backend used to test the measurement contract."""

    name = "mock"
    max_concurrency = 64

    def __init__(self, ttft_ms: float = 40.0, tpot_ms: float = 8.0) -> None:
        if ttft_ms < 0:
            raise ValueError("ttft_ms cannot be negative")
        if tpot_ms < 0:
            raise ValueError("tpot_ms cannot be negative")
        self._ttft_ms = ttft_ms
        self._tpot_ms = tpot_ms

    @property
    def config(self) -> dict[str, Any]:
        return {
            "kind": "synthetic",
            "ttft_ms": self._ttft_ms,
            "tpot_ms": self._tpot_ms,
        }

    def generate(self, request: RequestSpec, clock: Clock) -> RequestTrace:
        started_ns = clock.now_ns()
        clock.sleep_ms(self._ttft_ms)

        token_timestamps: list[int] = []
        token_seed = zlib.crc32(
            f"{request.request_id}\0{request.prompt}".encode("utf-8")
        )
        token_ids: list[int] = []
        for token_index in range(request.max_new_tokens):
            if token_index:
                clock.sleep_ms(self._tpot_ms)
            token_timestamps.append(clock.now_ns())
            token_ids.append((token_seed + token_index) % 100_000)

        finished_ns = clock.now_ns()
        return RequestTrace(
            request_id=request.request_id,
            started_ns=started_ns,
            token_timestamps_ns=tuple(token_timestamps),
            finished_ns=finished_ns,
            metadata={
                "synthetic": True,
                "token_ids": token_ids,
                "token_count_source": "synthetic",
                **request.metadata,
            },
        )

