from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from inferproof.metrics import percentile

STAGE_EVAL_SCHEMA_VERSION = "0.1"
STAGE_COMPARISON_SCHEMA_VERSION = "0.1"
STAGE_NOISE_SCHEMA_VERSION = "0.1"


class StageEvalError(ValueError):
    pass


def _require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise StageEvalError(f"{name} must be an object")
    return value


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StageEvalError(f"{name} must be a non-empty string")
    return value


def _require_digest(value: Any, name: str) -> str:
    digest = _require_text(value, name)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise StageEvalError(f"{name} must be a lowercase SHA-256 hex digest")
    return digest


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise StageEvalError(f"{name} must be a positive integer")
    return value


def _validate_samples(raw_samples: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_samples, list) or not raw_samples:
        raise StageEvalError("samples must be a non-empty array")
    samples: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, raw_sample in enumerate(raw_samples):
        sample = _require_object(raw_sample, f"samples[{index}]")
        sample_id = _require_text(sample.get("sample_id"), f"samples[{index}].sample_id")
        if sample_id in ids:
            raise StageEvalError(f"duplicate sample_id: {sample_id}")
        ids.add(sample_id)
        duration_ns = _require_positive_int(
            sample.get("duration_ns"),
            f"samples[{index}].duration_ns",
        )
        units = sample.get("units")
        if units is not None:
            if isinstance(units, bool) or not isinstance(units, (int, float)):
                raise StageEvalError(f"samples[{index}].units must be numeric")
            if units <= 0:
                raise StageEvalError(f"samples[{index}].units must be positive")
        samples.append(
            {
                "sample_id": sample_id,
                "duration_ns": duration_ns,
                "units": units,
            }
        )
    return samples


def validate_stage_eval(document: Any, *, side: str = "stage eval") -> dict[str, Any]:
    root = _require_object(document, side)
    if root.get("schema_version") != STAGE_EVAL_SCHEMA_VERSION:
        raise StageEvalError(f"{side} has unsupported schema_version")
    if root.get("kind") != "stage_eval":
        raise StageEvalError(f"{side}.kind must be 'stage_eval'")
    stage_id = _require_text(root.get("stage_id"), f"{side}.stage_id")
    run_id = _require_text(root.get("run_id"), f"{side}.run_id")

    code = _require_object(root.get("code"), f"{side}.code")
    revision = _require_text(code.get("revision"), f"{side}.code.revision")
    raw_paths = code.get("paths")
    if not isinstance(raw_paths, list) or not raw_paths:
        raise StageEvalError(f"{side}.code.paths must be a non-empty array")
    paths = [
        _require_text(path, f"{side}.code.paths[{index}]")
        for index, path in enumerate(raw_paths)
    ]

    workload = _require_object(root.get("workload"), f"{side}.workload")
    workload_id = _require_text(workload.get("id"), f"{side}.workload.id")
    workload_digest = _require_digest(
        workload.get("digest"),
        f"{side}.workload.digest",
    )

    correctness = _require_object(root.get("correctness"), f"{side}.correctness")
    passed = correctness.get("passed")
    if not isinstance(passed, bool):
        raise StageEvalError(f"{side}.correctness.passed must be boolean")
    artifact_digest = _require_digest(
        correctness.get("artifact_sha256"),
        f"{side}.correctness.artifact_sha256",
    )

    environment = _require_object(root.get("environment"), f"{side}.environment")
    config = _require_object(root.get("config", {}), f"{side}.config")
    diagnostics = _require_object(root.get("diagnostics", {}), f"{side}.diagnostics")
    samples = _validate_samples(root.get("samples"))
    return {
        "schema_version": STAGE_EVAL_SCHEMA_VERSION,
        "kind": "stage_eval",
        "stage_id": stage_id,
        "run_id": run_id,
        "code": {"revision": revision, "paths": paths},
        "workload": {"id": workload_id, "digest": workload_digest},
        "config": config,
        "correctness": {
            "passed": passed,
            "artifact_sha256": artifact_digest,
        },
        "environment": environment,
        "diagnostics": diagnostics,
        "samples": samples,
    }


def load_stage_eval(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise StageEvalError(f"cannot read stage eval {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise StageEvalError(f"invalid JSON in {source}: {exc}") from exc
    return validate_stage_eval(document, side=str(source))


def _summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    durations = sorted(sample["duration_ns"] for sample in samples)
    total_ns = sum(durations)
    units_present = all(sample["units"] is not None for sample in samples)
    total_units = (
        sum(float(sample["units"]) for sample in samples)
        if units_present
        else None
    )
    throughput = (
        total_units / (total_ns / 1_000_000_000)
        if total_units is not None and total_ns > 0
        else None
    )
    return {
        "sample_count": len(samples),
        "total_ns": total_ns,
        "p50_ns": percentile(durations, 50),
        "p95_ns": percentile(durations, 95),
        "total_units": total_units,
        "units_per_second": throughput,
    }


def _delta_percent(candidate: float | None, reference: float | None) -> float | None:
    if candidate is None or reference is None or reference == 0:
        return None
    return (candidate - reference) / reference * 100.0


def _same_string_set(left: list[str], right: list[str]) -> bool:
    return set(left) == set(right)


def _sample_ids(document: Mapping[str, Any]) -> list[str]:
    return sorted(sample["sample_id"] for sample in document["samples"])


def _abs_delta_percent(left: float, right: float) -> float:
    reference = min(left, right)
    return abs(left - right) / reference * 100.0 if reference else 0.0


def build_stage_noise_calibration(
    runs: list[Mapping[str, Any]],
    *,
    minimum_runs: int = 3,
) -> dict[str, Any]:
    if minimum_runs < 2:
        raise StageEvalError("minimum_runs must be at least 2")
    if len(runs) < minimum_runs:
        raise StageEvalError(
            f"noise calibration needs at least {minimum_runs} baseline runs"
        )
    documents = [
        validate_stage_eval(dict(run), side=f"baseline run {index}")
        for index, run in enumerate(runs)
    ]
    first = documents[0]
    for document in documents[1:]:
        if document["stage_id"] != first["stage_id"]:
            raise StageEvalError("calibration runs have different stage ids")
        if document["workload"] != first["workload"]:
            raise StageEvalError("calibration runs have different workloads")
        if document["environment"] != first["environment"]:
            raise StageEvalError("calibration runs have different environments")
        if _same_string_set(
            document["code"]["paths"],
            first["code"]["paths"],
        ) is False:
            raise StageEvalError("calibration runs have different code paths")
        if document["code"]["revision"] != first["code"]["revision"]:
            raise StageEvalError("calibration runs have different code revisions")
        if _sample_ids(document) != _sample_ids(first):
            raise StageEvalError("calibration runs have different sample ids")
        if (
            document["correctness"]["artifact_sha256"]
            != first["correctness"]["artifact_sha256"]
        ):
            raise StageEvalError("calibration runs have different artifacts")

    summaries = [_summary(document["samples"]) for document in documents]
    p50_noise = 0.0
    p95_noise = 0.0
    for left_index, left in enumerate(summaries):
        for right in summaries[left_index + 1 :]:
            p50_noise = max(
                p50_noise,
                _abs_delta_percent(left["p50_ns"], right["p50_ns"]),
            )
            p95_noise = max(
                p95_noise,
                _abs_delta_percent(left["p95_ns"], right["p95_ns"]),
            )
    return {
        "schema_version": STAGE_NOISE_SCHEMA_VERSION,
        "kind": "stage_noise",
        "stage_id": first["stage_id"],
        "code": first["code"],
        "workload": first["workload"],
        "environment": first["environment"],
        "correctness_artifact_sha256": first["correctness"]["artifact_sha256"],
        "sample_ids": _sample_ids(first),
        "run_count": len(documents),
        "runs": [
            {
                "run_id": document["run_id"],
                "p50_ns": summary["p50_ns"],
                "p95_ns": summary["p95_ns"],
            }
            for document, summary in zip(documents, summaries)
        ],
        "p50_noise_percent": p50_noise,
        "p95_noise_percent": p95_noise,
        "recommended_min_improvement_percent": max(2.0, p50_noise * 1.5),
        "recommended_max_tail_regression_percent": max(
            5.0,
            p95_noise * 1.5,
        ),
    }


def validate_stage_noise(document: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(document, Mapping):
        raise StageEvalError("stage noise document must be an object")
    if document.get("schema_version") != STAGE_NOISE_SCHEMA_VERSION:
        raise StageEvalError("stage noise has unsupported schema_version")
    if document.get("kind") != "stage_noise":
        raise StageEvalError("stage noise kind must be 'stage_noise'")
    stage_id = _require_text(document.get("stage_id"), "stage_noise.stage_id")
    code = _require_object(document.get("code"), "stage_noise.code")
    paths = code.get("paths")
    if not isinstance(paths, list) or not paths:
        raise StageEvalError("stage_noise.code.paths must be a non-empty array")
    code_paths = [
        _require_text(path, f"stage_noise.code.paths[{index}]")
        for index, path in enumerate(paths)
    ]
    workload = _require_object(document.get("workload"), "stage_noise.workload")
    environment = _require_object(
        document.get("environment"),
        "stage_noise.environment",
    )
    sample_ids = document.get("sample_ids")
    if not isinstance(sample_ids, list) or not sample_ids:
        raise StageEvalError("stage_noise.sample_ids must be non-empty")
    sample_ids = [
        _require_text(sample_id, f"stage_noise.sample_ids[{index}]")
        for index, sample_id in enumerate(sample_ids)
    ]
    recommended_min = document.get("recommended_min_improvement_percent")
    recommended_tail = document.get("recommended_max_tail_regression_percent")
    if not isinstance(recommended_min, (int, float)) or recommended_min < 0:
        raise StageEvalError("stage_noise recommended min threshold is invalid")
    if not isinstance(recommended_tail, (int, float)) or recommended_tail < 0:
        raise StageEvalError("stage_noise recommended tail threshold is invalid")
    return {
        "schema_version": STAGE_NOISE_SCHEMA_VERSION,
        "kind": "stage_noise",
        "stage_id": stage_id,
        "code": {
            "revision": _require_text(
                code.get("revision"),
                "stage_noise.code.revision",
            ),
            "paths": code_paths,
        },
        "workload": workload,
        "environment": environment,
        "correctness_artifact_sha256": _require_digest(
            document.get("correctness_artifact_sha256"),
            "stage_noise.correctness_artifact_sha256",
        ),
        "sample_ids": sample_ids,
        "run_count": int(document.get("run_count", 0)),
        "runs": document.get("runs", []),
        "p50_noise_percent": float(document.get("p50_noise_percent", 0.0)),
        "p95_noise_percent": float(document.get("p95_noise_percent", 0.0)),
        "recommended_min_improvement_percent": float(recommended_min),
        "recommended_max_tail_regression_percent": float(recommended_tail),
    }


def load_stage_noise(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise StageEvalError(f"cannot read stage noise {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise StageEvalError(f"invalid JSON in {source}: {exc}") from exc
    return validate_stage_noise(document)


def compare_stage_evals(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    min_improvement_pct: float = 2.0,
    max_tail_regression_pct: float = 5.0,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if min_improvement_pct < 0:
        raise StageEvalError("min_improvement_pct cannot be negative")
    if max_tail_regression_pct < 0:
        raise StageEvalError("max_tail_regression_pct cannot be negative")
    ref = validate_stage_eval(dict(reference), side="reference")
    cand = validate_stage_eval(dict(candidate), side="candidate")
    if calibration is not None:
        noise = validate_stage_noise(calibration)
        if noise["stage_id"] != ref["stage_id"]:
            raise StageEvalError("calibration stage does not match reference")
        if noise["workload"] != ref["workload"]:
            raise StageEvalError("calibration workload does not match reference")
        if noise["environment"] != ref["environment"]:
            raise StageEvalError("calibration environment does not match reference")
        if _same_string_set(
            noise["code"]["paths"],
            ref["code"]["paths"],
        ) is False:
            raise StageEvalError("calibration code paths do not match reference")
        if noise["sample_ids"] != _sample_ids(ref):
            raise StageEvalError("calibration sample ids do not match reference")
        if (
            noise["correctness_artifact_sha256"]
            != ref["correctness"]["artifact_sha256"]
        ):
            raise StageEvalError("calibration artifact does not match reference")
        min_improvement_pct = max(
            min_improvement_pct,
            noise["recommended_min_improvement_percent"],
        )
        max_tail_regression_pct = max(
            max_tail_regression_pct,
            noise["recommended_max_tail_regression_percent"],
        )

    stage_same = ref["stage_id"] == cand["stage_id"]
    workload_same = ref["workload"] == cand["workload"]
    code_paths_same = _same_string_set(
        ref["code"]["paths"],
        cand["code"]["paths"],
    )
    reference_sample_ids = sorted(sample["sample_id"] for sample in ref["samples"])
    candidate_sample_ids = sorted(sample["sample_id"] for sample in cand["samples"])
    sample_set_same = reference_sample_ids == candidate_sample_ids
    environment_same = ref["environment"] == cand["environment"]
    artifact_same = (
        ref["correctness"]["artifact_sha256"]
        == cand["correctness"]["artifact_sha256"]
    )
    correctness_passed = (
        stage_same
        and workload_same
        and code_paths_same
        and sample_set_same
        and environment_same
        and ref["correctness"]["passed"]
        and cand["correctness"]["passed"]
        and artifact_same
    )

    ref_summary = _summary(ref["samples"])
    cand_summary = _summary(cand["samples"])
    p50_delta = _delta_percent(cand_summary["p50_ns"], ref_summary["p50_ns"])
    p95_delta = _delta_percent(cand_summary["p95_ns"], ref_summary["p95_ns"])
    throughput_delta = _delta_percent(
        cand_summary["units_per_second"],
        ref_summary["units_per_second"],
    )
    if not correctness_passed:
        decision = "rejected"
    elif (
        p50_delta is not None
        and p50_delta <= -min_improvement_pct
        and (p95_delta is None or p95_delta <= max_tail_regression_pct)
    ):
        decision = "improved"
    elif (
        p50_delta is not None
        and p50_delta <= -min_improvement_pct
        and p95_delta is not None
        and p95_delta > max_tail_regression_pct
    ):
        decision = "mixed"
    elif (
        (p50_delta is not None and p50_delta >= min_improvement_pct)
        or (p95_delta is not None and p95_delta > max_tail_regression_pct)
    ):
        decision = "regressed"
    else:
        decision = "unchanged"
    if decision == "improved" and calibration is None:
        decision = "uncalibrated"

    return {
        "schema_version": STAGE_COMPARISON_SCHEMA_VERSION,
        "kind": "stage_comparison",
        "stage_id": ref["stage_id"],
        "reference_run_id": ref["run_id"],
        "candidate_run_id": cand["run_id"],
        "code": {
            "reference_revision": ref["code"]["revision"],
            "candidate_revision": cand["code"]["revision"],
            "paths_same": code_paths_same,
            "paths": ref["code"]["paths"],
        },
        "invariants": {
            "stage_same": stage_same,
            "workload_same": workload_same,
            "code_paths_same": code_paths_same,
            "sample_set_same": sample_set_same,
            "environment_same": environment_same,
        },
        "correctness": {
            "passed": correctness_passed,
            "artifact_same": artifact_same,
            "reference_artifact_sha256": ref["correctness"]["artifact_sha256"],
            "candidate_artifact_sha256": cand["correctness"]["artifact_sha256"],
        },
        "performance": {
            "reference": ref_summary,
            "candidate": cand_summary,
            "p50_delta_percent": p50_delta,
            "p95_delta_percent": p95_delta,
            "p50_speedup": (
                ref_summary["p50_ns"] / cand_summary["p50_ns"]
                if ref_summary["p50_ns"] and cand_summary["p50_ns"]
                else None
            ),
            "throughput_delta_percent": throughput_delta,
        },
        "thresholds": {
            "min_improvement_percent": min_improvement_pct,
            "max_tail_regression_percent": max_tail_regression_pct,
        },
        "calibration": None if calibration is None else noise,
        "decision": decision,
        "accepted": decision == "improved",
    }


def write_stage_comparison(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def write_stage_noise(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def promote_stage_eval(
    comparison: Mapping[str, Any],
    candidate_path: str | Path,
    baseline_path: str | Path,
) -> Path:
    if comparison.get("kind") != "stage_comparison":
        raise StageEvalError("promotion requires a stage_comparison report")
    if comparison.get("decision") != "improved" or comparison.get("accepted") is not True:
        raise StageEvalError("promotion requires an accepted improved comparison")
    candidate = load_stage_eval(candidate_path)
    if candidate["stage_id"] != comparison.get("stage_id"):
        raise StageEvalError("candidate stage_id does not match comparison")

    destination = Path(baseline_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
