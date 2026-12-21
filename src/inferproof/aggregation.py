from __future__ import annotations

import json
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from inferproof.comparison import (
    ComparisonError,
    compare_run_documents,
    load_run_document,
)

AGGREGATE_SCHEMA_VERSION = "0.1"
METRIC_PATHS = {
    "wall_time_ms": ("wall_time_ms",),
    "output_tokens_per_second": ("output_tokens_per_second",),
    "peak_memory_gb_max": ("peak_memory_gb_max",),
    "ttft_p50_ms": ("latency_ms", "ttft", "p50"),
    "ttft_p95_ms": ("latency_ms", "ttft", "p95"),
    "tpot_p50_ms": ("latency_ms", "tpot", "p50"),
    "tpot_p95_ms": ("latency_ms", "tpot", "p95"),
    "end_to_end_p50_ms": ("latency_ms", "end_to_end", "p50"),
    "end_to_end_p95_ms": ("latency_ms", "end_to_end", "p95"),
}


class AggregationError(ValueError):
    pass


def aggregate_result_files(paths: Iterable[str | Path]) -> dict[str, Any]:
    documents = [load_run_document(path) for path in paths]
    return aggregate_run_documents(documents)


def aggregate_run_documents(documents: list[dict[str, Any]]) -> dict[str, Any]:
    if not documents:
        raise AggregationError("at least one result is required")

    reference = documents[0]
    run_ids = [document.get("run_id") for document in documents]
    if len(set(run_ids)) != len(run_ids):
        raise AggregationError("aggregate inputs must have unique run ids")

    for index, candidate in enumerate(documents[1:], start=2):
        if candidate.get("backend") != reference.get("backend"):
            raise AggregationError(f"run {index} uses a different backend config")
        try:
            comparison = compare_run_documents(reference, candidate)
        except ComparisonError as exc:
            raise AggregationError(f"cannot compare run {index}: {exc}") from exc
        if not comparison["execution"]["identical"]:
            raise AggregationError(
                f"run {index} changes experiment or optimization configuration"
            )
        if not comparison["accepted"]:
            raise AggregationError(
                f"run {index} does not match reference workload or token ids"
            )

    workload = reference["workload"]
    backend = reference["backend"]
    metrics = reference["metrics"]
    metric_summaries = {
        name: _summarize_values(
            [_metric_value(document, path) for document in documents]
        )
        for name, path in METRIC_PATHS.items()
    }

    return {
        "schema_version": AGGREGATE_SCHEMA_VERSION,
        "kind": "aggregate",
        "run_count": len(documents),
        "run_ids": run_ids,
        "workload": {
            "name": workload.get("name"),
            "model": workload.get("model"),
        },
        "backend": {
            "name": backend.get("name"),
            "config": backend.get("config"),
        },
        "environment": reference.get("environment"),
        "execution": {
            "concurrency": reference.get("concurrency"),
            "warmup_runs": reference.get("warmup_runs", 0),
            "reset_after_warmup": reference.get("reset_after_warmup", False),
            "clock": reference.get("clock"),
        },
        "correctness": {
            "passed": True,
            "exact_matches": len(documents),
        },
        "metrics": metric_summaries,
        "output_tokens": metrics.get("output_tokens"),
    }


def _metric_value(document: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = document.get("metrics")
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current if isinstance(current, (int, float)) else None


def _summarize_values(values: list[Any]) -> dict[str, Any] | None:
    if not values or any(value is None for value in values):
        return None
    numeric = [float(value) for value in values]
    return {
        "n": len(numeric),
        "median": statistics.median(numeric),
        "mean": statistics.fmean(numeric),
        "min": min(numeric),
        "max": max(numeric),
        "values": numeric,
    }


def write_aggregation(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
