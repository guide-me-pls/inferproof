from __future__ import annotations

import time
from threading import Lock
from typing import Protocol


class Clock(Protocol):
    """Clock used to timestamp backend events."""

    def now_ns(self) -> int:
        """Return the current time in nanoseconds."""

    def sleep_ms(self, milliseconds: float) -> None:
        """Advance time by the requested number of milliseconds."""


class RealClock:
    def now_ns(self) -> int:
        return time.monotonic_ns()

    def sleep_ms(self, milliseconds: float) -> None:
        if milliseconds < 0:
            raise ValueError("sleep duration cannot be negative")
        if milliseconds:
            time.sleep(milliseconds / 1_000)


class VirtualClock:
    """Deterministic clock for contract tests and synthetic smoke runs."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now_ns = start_ns
        self._lock = Lock()

    def now_ns(self) -> int:
        with self._lock:
            return self._now_ns

    def sleep_ms(self, milliseconds: float) -> None:
        if milliseconds < 0:
            raise ValueError("sleep duration cannot be negative")
        with self._lock:
            self._now_ns += round(milliseconds * 1_000_000)

