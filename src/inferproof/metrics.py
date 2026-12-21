from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from inferproof.events import RequestTrace


def _tokens_per_second(token_count: int, duration_ns: int) -> float | None:
    if token_count <= 0 or duration_ns <= 0:
        return None
    return token_count / (duration_ns / 1_000_000_000)


def percentile(values: Iterable[float], percentage: float) -> float | None:
    """Return a nearest-rank percentile."""

    ordered = sorted(values)
    if not ordered:
        return None
    if not 0 < percentage <= 100:
        raise ValueError("percentage must be in (0, 100]")
    rank = max(1, math.ceil(percentage / 100 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class RequestMetrics:
    request_id: str
    status: str
    output_tokens: int
    ttft_ms: float | None
    tpot_ms: float | None
    end_to_end_ms: float
    output_tokens_per_second: float | None
    peak_memory_gb: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "output_tokens": self.output_tokens,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "end_to_end_ms": self.end_to_end_ms,
            "output_tokens_per_second": self.output_tokens_per_second,
            "peak_memory_gb": self.peak_memory_gb,
        }


def request_metrics(trace: RequestTrace) -> RequestMetrics:
    end_to_end_ns = trace.finished_ns - trace.started_ns
    ttft_ns = None
    if trace.first_token_ns is not None:
        ttft_ns = trace.first_token_ns - trace.started_ns

    tpot_ns: float | None = None
    if trace.first_token_ns is not None and trace.output_tokens > 1:
        decode_duration_ns = trace.finished_ns - trace.first_token_ns
        tpot_ns = decode_duration_ns / (trace.output_tokens - 1)
    metadata = trace.metadata or {}
    raw_peak_memory = metadata.get("peak_memory_gb")
    peak_memory_gb = (
        float(raw_peak_memory)
        if isinstance(raw_peak_memory, (int, float))
        else None
    )

    return RequestMetrics(
        request_id=trace.request_id,
        status="ok" if trace.succeeded else "error",
        output_tokens=trace.output_tokens,
        ttft_ms=None if ttft_ns is None else ttft_ns / 1_000_000,
        tpot_ms=None if tpot_ns is None else tpot_ns / 1_000_000,
        end_to_end_ms=end_to_end_ns / 1_000_000,
        output_tokens_per_second=_tokens_per_second(
            trace.output_tokens, end_to_end_ns
        ),
        peak_memory_gb=peak_memory_gb,
    )


@dataclass(frozen=True)
class RunMetrics:
    request_count: int
    success_count: int
    error_count: int
    output_tokens: int
    wall_time_ms: float
    output_tokens_per_second: float | None
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    tpot_p50_ms: float | None
    tpot_p95_ms: float | None
    end_to_end_p50_ms: float | None
    end_to_end_p95_ms: float | None
    peak_memory_gb_max: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "request_count": self.request_count,
            "success_count": self.success_count,
            "error_count": self.error_count,
            "output_tokens": self.output_tokens,
            "wall_time_ms": self.wall_time_ms,
            "output_tokens_per_second": self.output_tokens_per_second,
            "peak_memory_gb_max": self.peak_memory_gb_max,
            "latency_ms": {
                "ttft": {"p50": self.ttft_p50_ms, "p95": self.ttft_p95_ms},
                "tpot": {"p50": self.tpot_p50_ms, "p95": self.tpot_p95_ms},
                "end_to_end": {
                    "p50": self.end_to_end_p50_ms,
                    "p95": self.end_to_end_p95_ms,
                },
            },
        }


def summarize_run(
    traces: Iterable[RequestTrace],
    wall_started_ns: int,
    wall_finished_ns: int,
) -> RunMetrics:
    trace_list = list(traces)
    per_request = [request_metrics(trace) for trace in trace_list]
    successful = [trace for trace in trace_list if trace.succeeded]
    successful_metrics = [
        metrics for trace, metrics in zip(trace_list, per_request) if trace.succeeded
    ]

    ttft_values = [
        metrics.ttft_ms
        for metrics in successful_metrics
        if metrics.ttft_ms is not None
    ]
    tpot_values = [
        metrics.tpot_ms
        for metrics in successful_metrics
        if metrics.tpot_ms is not None
    ]
    end_to_end_values = [metrics.end_to_end_ms for metrics in successful_metrics]
    peak_memory_values = [
        metrics.peak_memory_gb
        for metrics in successful_metrics
        if metrics.peak_memory_gb is not None
    ]

    output_tokens = sum(trace.output_tokens for trace in successful)
    wall_duration_ns = max(0, wall_finished_ns - wall_started_ns)

    return RunMetrics(
        request_count=len(trace_list),
        success_count=len(successful),
        error_count=len(trace_list) - len(successful),
        output_tokens=output_tokens,
        wall_time_ms=wall_duration_ns / 1_000_000,
        output_tokens_per_second=_tokens_per_second(output_tokens, wall_duration_ns),
        ttft_p50_ms=percentile(ttft_values, 50),
        ttft_p95_ms=percentile(ttft_values, 95),
        tpot_p50_ms=percentile(tpot_values, 50),
        tpot_p95_ms=percentile(tpot_values, 95),
        end_to_end_p50_ms=percentile(end_to_end_values, 50),
        end_to_end_p95_ms=percentile(end_to_end_values, 95),
        peak_memory_gb_max=max(peak_memory_values) if peak_memory_values else None,
    )

