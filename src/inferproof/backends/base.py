from __future__ import annotations

from typing import Any, Mapping, Protocol

from inferproof.clock import Clock
from inferproof.events import RequestTrace
from inferproof.workload import RequestSpec


class Backend(Protocol):
    """Common streaming contract implemented by every inference backend."""

    name: str
    config: Mapping[str, Any]
    max_concurrency: int

    def generate(self, request: RequestSpec, clock: Clock) -> RequestTrace:
        """Generate one request and timestamp every emitted token."""

