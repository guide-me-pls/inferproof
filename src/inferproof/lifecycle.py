from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LIFECYCLE_SCHEMA_VERSION = "0.1"
DEFAULT_LIFECYCLE = (
    Path(__file__).resolve().parents[2] / "docs" / "request-lifecycle.json"
)


class LifecycleError(ValueError):
    pass


@dataclass(frozen=True)
class StageSpec:
    id: str
    label: str
    layer: str
    scope: str
    metric: str
    diagnostic: str
    optimizations: tuple[str, ...]
    guardrail: str


def _required_text(stage: Mapping[str, Any], field: str, index: int) -> str:
    value = stage.get(field)
    if not isinstance(value, str) or not value.strip():
        raise LifecycleError(f"stage {index} is missing non-empty {field}")
    return value


def load_stage_catalog(
    path: str | Path = DEFAULT_LIFECYCLE,
) -> tuple[StageSpec, ...]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise LifecycleError("lifecycle document must be an object")
    if document.get("schema_version") != LIFECYCLE_SCHEMA_VERSION:
        raise LifecycleError(
            f"unsupported lifecycle schema {document.get('schema_version')!r}"
        )
    raw_stages = document.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise LifecycleError("lifecycle document must contain stages")

    stages: list[StageSpec] = []
    ids: set[str] = set()
    for index, raw_stage in enumerate(raw_stages):
        if not isinstance(raw_stage, dict):
            raise LifecycleError(f"stage {index} must be an object")
        stage_id = _required_text(raw_stage, "id", index)
        if stage_id in ids:
            raise LifecycleError(f"duplicate lifecycle stage id: {stage_id}")
        ids.add(stage_id)
        optimizations = raw_stage.get("optimizations")
        if not isinstance(optimizations, list) or not optimizations:
            raise LifecycleError(f"stage {stage_id!r} has no optimizations")
        if not all(
            isinstance(optimization, str) and optimization.strip()
            for optimization in optimizations
        ):
            raise LifecycleError(
                f"stage {stage_id!r} has an invalid optimization"
            )
        stages.append(
            StageSpec(
                id=stage_id,
                label=_required_text(raw_stage, "label", index),
                layer=_required_text(raw_stage, "layer", index),
                scope=_required_text(raw_stage, "scope", index),
                metric=_required_text(raw_stage, "metric", index),
                diagnostic=_required_text(raw_stage, "diagnostic", index),
                optimizations=tuple(optimizations),
                guardrail=_required_text(raw_stage, "guardrail", index),
            )
        )
    return tuple(stages)


def _validate_duration(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LifecycleError(f"{name} must be an integer nanosecond value")
    if value < 0:
        raise LifecycleError(f"{name} cannot be negative")
    return value


def audit_stage_budget(
    stage_ns: Mapping[str, int],
    *,
    gpu_busy_ns: int | None = None,
    stages: tuple[StageSpec, ...] | None = None,
    gpu_busy_target: float = 0.90,
) -> dict[str, Any]:
    if not 0.0 < gpu_busy_target <= 1.0:
        raise LifecycleError("gpu_busy_target must be in (0, 1]")
    catalog = stages or load_stage_catalog()
    by_id = {stage.id: stage for stage in catalog}
    if not stage_ns:
        raise LifecycleError("stage_ns must not be empty")

    normalized: dict[str, int] = {}
    for stage_id, raw_ns in stage_ns.items():
        if stage_id not in by_id:
            raise LifecycleError(f"unknown lifecycle stage: {stage_id}")
        normalized[stage_id] = _validate_duration(raw_ns, stage_id)
    total_ns = sum(normalized.values())
    if total_ns <= 0:
        raise LifecycleError("stage budget total must be positive")

    layer_ns: dict[str, int] = defaultdict(int)
    ranked = sorted(
        normalized.items(),
        key=lambda item: (-item[1], item[0]),
    )
    top_stages = []
    cumulative_ns = 0
    pareto_count = 0
    pareto_reached = False
    for stage_id, duration_ns in ranked:
        stage = by_id[stage_id]
        layer_ns[stage.layer] += duration_ns
        cumulative_ns += duration_ns
        if not pareto_reached and cumulative_ns / total_ns >= 0.80:
            pareto_count = len(top_stages) + 1
            pareto_reached = True
        top_stages.append(
            {
                "id": stage.id,
                "label": stage.label,
                "layer": stage.layer,
                "scope": stage.scope,
                "total_ns": duration_ns,
                "share_percent": duration_ns / total_ns * 100.0,
                "next_optimization": stage.optimizations[0],
                "guardrail": stage.guardrail,
            }
        )

    layers = sorted(
        (
            {
                "layer": layer,
                "total_ns": duration_ns,
                "share_percent": duration_ns / total_ns * 100.0,
            }
            for layer, duration_ns in layer_ns.items()
        ),
        key=lambda item: (-item["total_ns"], item["layer"]),
    )

    gpu_busy_ratio = None
    gpu_idle_ratio = None
    gpu_idle_ns = None
    diagnosis = "stage_budget_only"
    if gpu_busy_ns is not None:
        gpu_busy_ns = _validate_duration(gpu_busy_ns, "gpu_busy_ns")
        if gpu_busy_ns > total_ns:
            raise LifecycleError("gpu_busy_ns cannot exceed the stage budget total")
        gpu_idle_ns = total_ns - gpu_busy_ns
        gpu_busy_ratio = gpu_busy_ns / total_ns
        gpu_idle_ratio = gpu_idle_ns / total_ns
        diagnosis = (
            "host_queue_or_io_limited"
            if gpu_busy_ratio < gpu_busy_target
            else "accelerator_budgeted"
        )

    next_actions = [
        f"{item['label']}: {item['next_optimization']}"
        for item in top_stages[:3]
    ]
    if diagnosis == "host_queue_or_io_limited":
        next_actions.insert(
            0,
            "GPU is not busy enough: remove host, queue, cache or I/O stalls before "
            "tuning GPU kernels.",
        )
    elif diagnosis == "accelerator_budgeted":
        next_actions.insert(
            0,
            "GPU is already the budget: compare kernels with the roofline, then tune "
            "batching, KV bandwidth and collectives without violating the ITL SLO.",
        )

    return {
        "schema_version": LIFECYCLE_SCHEMA_VERSION,
        "kind": "request_lifecycle_audit",
        "total_stage_ns": total_ns,
        "gpu_busy_ns": gpu_busy_ns,
        "gpu_idle_ns": gpu_idle_ns,
        "gpu_busy_ratio": gpu_busy_ratio,
        "gpu_idle_ratio": gpu_idle_ratio,
        "gpu_busy_target": gpu_busy_target,
        "diagnosis": diagnosis,
        "pareto_stage_count_for_80_percent": pareto_count,
        "layers": layers,
        "top_stages": top_stages,
        "next_actions": next_actions,
    }


def load_stage_timing(path: str | Path) -> dict[str, Any]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise LifecycleError("timing document must be an object")
    stage_ns = document.get("stage_ns")
    if not isinstance(stage_ns, dict):
        raise LifecycleError("timing document must contain a stage_ns object")
    gpu_busy_ns = document.get("gpu_busy_ns")
    if gpu_busy_ns is not None:
        gpu_busy_ns = _validate_duration(gpu_busy_ns, "gpu_busy_ns")
    request_id = document.get("request_id")
    if request_id is not None and not isinstance(request_id, str):
        raise LifecycleError("request_id must be a string")
    return {
        "request_id": request_id,
        "stage_ns": stage_ns,
        "gpu_busy_ns": gpu_busy_ns,
    }


def write_lifecycle_audit(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
