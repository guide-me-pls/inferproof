from __future__ import annotations

import json
from pathlib import Path
from typing import Any

COMPARISON_SCHEMA_VERSION = "0.1"
SUPPORTED_RUN_SCHEMA_VERSIONS = {"0.1"}


class ComparisonError(ValueError):
    pass


def load_run_document(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ComparisonError(f"cannot read result {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ComparisonError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(document, dict):
        raise ComparisonError(f"result root in {source} must be an object")

    schema_version = document.get("schema_version")
    if schema_version not in SUPPORTED_RUN_SCHEMA_VERSIONS:
        raise ComparisonError(
            f"unsupported result schema {schema_version!r} in {source}"
        )
    return document


def compare_result_files(
    reference_path: str | Path,
    candidate_path: str | Path,
) -> dict[str, Any]:
    return compare_run_documents(
        load_run_document(reference_path),
        load_run_document(candidate_path),
    )


def compare_run_documents(
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    reference_workload = _require_dict(reference, "workload", "reference")
    candidate_workload = _require_dict(candidate, "workload", "candidate")
    workload_same = reference_workload == candidate_workload

    reference_requests = _requests_by_id(reference, "reference")
    candidate_requests = _requests_by_id(candidate, "candidate")
    all_request_ids = list(reference_requests)
    all_request_ids.extend(
        request_id
        for request_id in candidate_requests
        if request_id not in reference_requests
    )

    request_comparisons = [
        _compare_request(
            request_id,
            reference_requests.get(request_id),
            candidate_requests.get(request_id),
        )
        for request_id in all_request_ids
    ]
    exact_matches = sum(item["status"] == "match" for item in request_comparisons)
    mismatches = sum(item["status"] == "mismatch" for item in request_comparisons)
    unverifiable = sum(
        item["status"] == "unverifiable" for item in request_comparisons
    )
    missing = sum(
        item["status"] in {"missing_reference", "missing_candidate"}
        for item in request_comparisons
    )
    comparable = [
        item
        for item in request_comparisons
        if item.get("compared_token_positions") is not None
    ]
    matching_token_positions = sum(
        item["matching_token_positions"] for item in comparable
    )
    compared_token_positions = sum(
        item["compared_token_positions"] for item in comparable
    )
    token_agreement = (
        matching_token_positions / compared_token_positions
        if compared_token_positions
        else None
    )
    reference_invariants = _invariant_config(reference)
    candidate_invariants = _invariant_config(candidate)
    invariants_same = reference_invariants == candidate_invariants
    reference_optimization = _optimization_config(reference)
    candidate_optimization = _optimization_config(candidate)
    optimization_diff = _config_diff(
        reference_optimization,
        candidate_optimization,
    )
    correctness_passed = (
        workload_same
        and invariants_same
        and bool(request_comparisons)
        and exact_matches == len(request_comparisons)
    )

    reference_metrics = _require_dict(reference, "metrics", "reference")
    candidate_metrics = _require_dict(candidate, "metrics", "candidate")
    performance = _performance_comparison(
        reference_metrics,
        candidate_metrics,
    )

    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "reference_run_id": reference.get("run_id"),
        "candidate_run_id": candidate.get("run_id"),
        "workload": {
            "name": reference_workload.get("name"),
            "model": reference_workload.get("model"),
            "same": workload_same,
        },
        "backends": {
            "reference": _backend_name(reference),
            "candidate": _backend_name(candidate),
        },
        "environment": {
            "reference": reference.get("environment"),
            "candidate": candidate.get("environment"),
        },
        "execution": {
            "same": invariants_same,
            "identical": not optimization_diff,
            "optimization_diff": optimization_diff,
            "reference": reference_invariants,
            "candidate": candidate_invariants,
        },
        "accepted": correctness_passed,
        "correctness": {
            "passed": correctness_passed,
            "request_count": len(request_comparisons),
            "exact_matches": exact_matches,
            "mismatches": mismatches,
            "unverifiable": unverifiable,
            "missing_requests": missing,
            "matching_token_positions": matching_token_positions,
            "compared_token_positions": compared_token_positions,
            "token_agreement": token_agreement,
            "requests": request_comparisons,
        },
        "performance": performance,
    }


def _require_dict(
    document: dict[str, Any],
    key: str,
    side: str,
) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ComparisonError(f"{side}.{key} must be an object")
    return value


def _requests_by_id(
    document: dict[str, Any],
    side: str,
) -> dict[str, dict[str, Any]]:
    raw_requests = document.get("requests")
    if not isinstance(raw_requests, list):
        raise ComparisonError(f"{side}.requests must be an array")

    requests: dict[str, dict[str, Any]] = {}
    for index, request in enumerate(raw_requests):
        if not isinstance(request, dict):
            raise ComparisonError(f"{side}.requests[{index}] must be an object")
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ComparisonError(
                f"{side}.requests[{index}].request_id must be a non-empty string"
            )
        if request_id in requests:
            raise ComparisonError(f"{side} contains duplicate request {request_id!r}")
        requests[request_id] = request
    return requests


def _compare_request(
    request_id: str,
    reference: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    if reference is None:
        return {
            "request_id": request_id,
            "status": "missing_reference",
        }
    if candidate is None:
        return {
            "request_id": request_id,
            "status": "missing_candidate",
        }
    if reference.get("status") != "ok":
        return {
            "request_id": request_id,
            "status": "mismatch",
            "reason": "reference request did not succeed",
        }
    if candidate.get("status") != "ok":
        return {
            "request_id": request_id,
            "status": "mismatch",
            "reason": "candidate request did not succeed",
        }

    reference_tokens = _token_ids(reference)
    candidate_tokens = _token_ids(candidate)
    if reference_tokens is None or candidate_tokens is None:
        return {
            "request_id": request_id,
            "status": "unverifiable",
            "reason": "both runs must expose metadata.token_ids",
            "reference_tokens": None
            if reference_tokens is None
            else len(reference_tokens),
            "candidate_tokens": None
            if candidate_tokens is None
            else len(candidate_tokens),
        }
    if reference_tokens == candidate_tokens:
        return {
            "request_id": request_id,
            "status": "match",
            "output_tokens": len(reference_tokens),
            "matching_token_positions": len(reference_tokens),
            "compared_token_positions": len(reference_tokens),
        }

    divergence_index = _first_divergence(reference_tokens, candidate_tokens)
    matching_token_positions = sum(
        reference_token == candidate_token
        for reference_token, candidate_token in zip(reference_tokens, candidate_tokens)
    )
    compared_token_positions = max(len(reference_tokens), len(candidate_tokens))
    return {
        "request_id": request_id,
        "status": "mismatch",
        "reference_tokens": len(reference_tokens),
        "candidate_tokens": len(candidate_tokens),
        "first_divergence_index": divergence_index,
        "reference_token_id": _at(reference_tokens, divergence_index),
        "candidate_token_id": _at(candidate_tokens, divergence_index),
        "matching_token_positions": matching_token_positions,
        "compared_token_positions": compared_token_positions,
    }


def _token_ids(request: dict[str, Any]) -> list[int] | None:
    metadata = request.get("metadata")
    if not isinstance(metadata, dict):
        return None
    raw_ids = metadata.get("token_ids")
    if not isinstance(raw_ids, list) or not all(
        isinstance(token_id, int) for token_id in raw_ids
    ):
        return None
    return raw_ids


def _first_divergence(reference: list[int], candidate: list[int]) -> int:
    for index, (reference_token, candidate_token) in enumerate(
        zip(reference, candidate)
    ):
        if reference_token != candidate_token:
            return index
    return min(len(reference), len(candidate))


def _at(values: list[int], index: int) -> int | None:
    if index >= len(values):
        return None
    return values[index]


def _backend_name(document: dict[str, Any]) -> str | None:
    backend = document.get("backend")
    if not isinstance(backend, dict):
        return None
    name = backend.get("name")
    return name if isinstance(name, str) else None


def _backend_config(document: dict[str, Any]) -> dict[str, Any]:
    backend = document.get("backend")
    backend_config = backend.get("config") if isinstance(backend, dict) else None
    if not isinstance(backend_config, dict):
        return {}
    return backend_config


def _invariant_config(document: dict[str, Any]) -> dict[str, Any]:
    backend_config = _backend_config(document)
    workload = document.get("workload")
    workload_model = (
        workload.get("model") if isinstance(workload, dict) else None
    )
    return {
        "concurrency": document.get("concurrency"),
        "warmup_runs": document.get("warmup_runs", 0),
        "reset_after_warmup": document.get("reset_after_warmup", False),
        "clock": document.get("clock"),
        "behavior": {
            "ignore_eos": backend_config.get("ignore_eos", True),
            "chat_template": backend_config.get("chat_template", True),
            "enable_thinking": backend_config.get("enable_thinking", False),
            "temp": backend_config.get("temp", 0.0),
            "model_id": backend_config.get("model_id", workload_model),
        },
    }


def _optimization_config(document: dict[str, Any]) -> dict[str, Any]:
    backend_config = _backend_config(document)
    optimization_keys = (
        "kv_bits",
        "kv_group_size",
        "quantized_kv_start",
        "max_kv_size",
        "model_path",
        "prefix_cache",
        "prefix_cache_size",
        "prefix_cache_recompute_tokens",
        "chat_template_renderer",
    )
    return {
        key: backend_config[key]
        for key in optimization_keys
        if key in backend_config
    }


def _config_diff(
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for key in sorted(reference.keys() | candidate.keys()):
        reference_value = reference.get(key)
        candidate_value = candidate.get(key)
        if reference_value != candidate_value:
            diff[key] = {
                "reference": reference_value,
                "candidate": candidate_value,
            }
    return diff


def _performance_comparison(
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    reference_latency = reference.get("latency_ms", {})
    candidate_latency = candidate.get("latency_ms", {})
    if not isinstance(reference_latency, dict):
        reference_latency = {}
    if not isinstance(candidate_latency, dict):
        candidate_latency = {}

    return {
        "wall_time_ms": _metric_delta(
            reference.get("wall_time_ms"),
            candidate.get("wall_time_ms"),
            "lower_is_better",
        ),
        "output_tokens_per_second": _metric_delta(
            reference.get("output_tokens_per_second"),
            candidate.get("output_tokens_per_second"),
            "higher_is_better",
        ),
        "ttft_p50_ms": _latency_delta(reference_latency, candidate_latency, "ttft", "p50"),
        "ttft_p95_ms": _latency_delta(reference_latency, candidate_latency, "ttft", "p95"),
        "tpot_p50_ms": _latency_delta(reference_latency, candidate_latency, "tpot", "p50"),
        "tpot_p95_ms": _latency_delta(reference_latency, candidate_latency, "tpot", "p95"),
        "end_to_end_p50_ms": _latency_delta(
            reference_latency,
            candidate_latency,
            "end_to_end",
            "p50",
        ),
        "end_to_end_p95_ms": _latency_delta(
            reference_latency,
            candidate_latency,
            "end_to_end",
            "p95",
        ),
        "peak_memory_gb_max": _metric_delta(
            reference.get("peak_memory_gb_max"),
            candidate.get("peak_memory_gb_max"),
            "lower_is_better",
        ),
    }


def _latency_delta(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    metric: str,
    percentile: str,
) -> dict[str, Any] | None:
    reference_values = reference.get(metric)
    candidate_values = candidate.get(metric)
    if not isinstance(reference_values, dict) or not isinstance(candidate_values, dict):
        return None
    return _metric_delta(
        reference_values.get(percentile),
        candidate_values.get(percentile),
        "lower_is_better",
    )


def _metric_delta(
    reference: Any,
    candidate: Any,
    direction: str,
) -> dict[str, Any] | None:
    if not isinstance(reference, (int, float)) or not isinstance(
        candidate, (int, float)
    ):
        return None
    absolute = candidate - reference
    percent = None
    if reference != 0:
        percent = absolute / reference * 100
    return {
        "reference": reference,
        "candidate": candidate,
        "absolute_delta": absolute,
        "percent_delta": percent,
        "direction": direction,
    }


def write_comparison(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
