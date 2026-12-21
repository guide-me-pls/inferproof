from __future__ import annotations

import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from inferproof.backends.base import Backend
from inferproof.clock import Clock, RealClock
from inferproof.events import RequestTrace
from inferproof.metrics import RequestMetrics, RunMetrics, request_metrics, summarize_run
from inferproof.workload import RequestSpec, Workload

RUN_SCHEMA_VERSION = "0.1"


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


@dataclass(frozen=True)
class RunResult:
    run_id: str
    workload: Workload
    backend_name: str
    backend_config: dict[str, Any]
    concurrency: int
    warmup_runs: int
    reset_after_warmup: bool
    clock_name: str
    environment: dict[str, str]
    started_ns: int
    finished_ns: int
    traces: tuple[RequestTrace, ...]
    metrics: RunMetrics

    @property
    def request_metrics(self) -> tuple[RequestMetrics, ...]:
        return tuple(request_metrics(trace) for trace in self.traces)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RUN_SCHEMA_VERSION,
            "run_id": self.run_id,
            "workload": self.workload.to_dict(),
            "backend": {
                "name": self.backend_name,
                "config": self.backend_config,
            },
            "concurrency": self.concurrency,
            "warmup_runs": self.warmup_runs,
            "reset_after_warmup": self.reset_after_warmup,
            "clock": self.clock_name,
            "environment": self.environment,
            "started_ns": self.started_ns,
            "finished_ns": self.finished_ns,
            "metrics": self.metrics.to_dict(),
            "requests": [
                {
                    **trace.to_dict(),
                    "metrics": metrics.to_dict(),
                }
                for trace, metrics in zip(self.traces, self.request_metrics)
            ],
        }


def run_workload(
    workload: Workload,
    backend: Backend,
    clock: Clock | None = None,
    concurrency: int = 1,
    warmup_runs: int = 0,
) -> RunResult:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    backend_limit = getattr(backend, "max_concurrency", concurrency)
    if concurrency > backend_limit:
        raise ValueError(
            f"{backend.name} supports at most concurrency={backend_limit}"
        )
    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative")

    active_clock = clock or RealClock()
    reset_state = getattr(backend, "reset_state", None)
    reset_after_warmup = bool(warmup_runs and callable(reset_state))
    if warmup_runs:
        source_request = workload.requests[0]
        source_prompt = workload.prompt_for(source_request)
        for warmup_index in range(warmup_runs):
            warmup_request = RequestSpec(
                request_id=f"warmup-{warmup_index + 1}",
                prompt=f"[warmup {warmup_index + 1}]\n{source_prompt}",
                max_new_tokens=min(source_request.max_new_tokens, 8),
                metadata={"warmup": True},
            )
            try:
                trace = backend.generate(warmup_request, active_clock)
            except Exception as exc:
                raise RuntimeError(
                    f"{backend.name} warmup failed: {type(exc).__name__}: {exc}"
                ) from exc
            if not trace.succeeded:
                raise RuntimeError(
                    f"{backend.name} warmup failed: {trace.error or 'unknown error'}"
                )
        if reset_after_warmup:
            reset_state()

    started_ns = active_clock.now_ns()

    def generate_one(request: RequestSpec) -> RequestTrace:
        effective_request = replace(
            request,
            prompt=workload.prompt_for(request),
        )
        try:
            return backend.generate(effective_request, active_clock)
        except Exception as exc:
            now_ns = active_clock.now_ns()
            return RequestTrace(
                request_id=request.request_id,
                started_ns=now_ns,
                token_timestamps_ns=(),
                finished_ns=now_ns,
                error=f"{type(exc).__name__}: {exc}",
            )

    if concurrency == 1:
        traces = [generate_one(request) for request in workload.requests]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            traces = list(executor.map(generate_one, workload.requests))

    finished_ns = active_clock.now_ns()
    run_id = f"{workload.name}-{time.time_ns():x}"
    return RunResult(
        run_id=run_id,
        workload=workload,
        backend_name=backend.name,
        backend_config=dict(backend.config),
        concurrency=concurrency,
        warmup_runs=warmup_runs,
        reset_after_warmup=reset_after_warmup,
        clock_name=type(active_clock).__name__,
        environment=_environment(),
        started_ns=started_ns,
        finished_ns=finished_ns,
        traces=tuple(traces),
        metrics=summarize_run(traces, started_ns, finished_ns),
    )


def write_result(result: RunResult, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination

