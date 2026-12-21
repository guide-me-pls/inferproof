from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RequestTrace:
    """Timestamped result for one inference request.

    The first token timestamp is the only TTFT source of truth. Generated-token
    counts are derived from ``token_timestamps_ns`` rather than supplied by a
    backend.
    """

    request_id: str
    started_ns: int
    token_timestamps_ns: tuple[int, ...]
    finished_ns: int
    error: str | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id cannot be empty")
        if self.finished_ns < self.started_ns:
            raise ValueError("request cannot finish before it starts")

        previous = self.started_ns
        for timestamp in self.token_timestamps_ns:
            if timestamp < previous:
                raise ValueError("token timestamps must be monotonic")
            if timestamp > self.finished_ns:
                raise ValueError("token timestamp cannot exceed request finish")
            previous = timestamp

    @property
    def succeeded(self) -> bool:
        return self.error is None

    @property
    def first_token_ns(self) -> int | None:
        if not self.token_timestamps_ns:
            return None
        return self.token_timestamps_ns[0]

    @property
    def output_tokens(self) -> int:
        return len(self.token_timestamps_ns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "started_ns": self.started_ns,
            "first_token_ns": self.first_token_ns,
            "finished_ns": self.finished_ns,
            "token_timestamps_ns": list(self.token_timestamps_ns),
            "output_tokens": self.output_tokens,
            "status": "ok" if self.succeeded else "error",
            "error": self.error,
            "metadata": self.metadata or {},
        }

