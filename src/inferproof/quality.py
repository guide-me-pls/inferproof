from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from inferproof.comparison import load_run_document

QUALITY_SCHEMA_VERSION = "0.1"


class QualityError(ValueError):
    pass


def load_quality_suite(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        raw = source.read_text(encoding="utf-8")
        suite = json.loads(raw)
    except OSError as exc:
        raise QualityError(f"cannot read quality suite {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise QualityError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(suite, dict):
        raise QualityError("quality suite root must be an object")
    if suite.get("schema_version") != QUALITY_SCHEMA_VERSION:
        raise QualityError(
            f"unsupported quality schema {suite.get('schema_version')!r}"
        )
    if not isinstance(suite.get("requests"), list) or not suite["requests"]:
        raise QualityError("quality suite requests must be a non-empty array")
    suite["_suite_digest"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return suite


def evaluate_quality_files(
    result_path: str | Path,
    suite_path: str | Path,
) -> dict[str, Any]:
    return evaluate_quality(
        load_run_document(result_path),
        load_quality_suite(suite_path),
    )


def evaluate_quality(
    result: dict[str, Any],
    suite: dict[str, Any],
) -> dict[str, Any]:
    requests = _requests_by_id(result)
    default_case_sensitive = bool(suite.get("case_sensitive", False))
    case_results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, case in enumerate(suite["requests"]):
        if not isinstance(case, dict):
            raise QualityError(f"requests[{index}] must be an object")
        request_id = case.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise QualityError(f"requests[{index}].request_id is required")
        if request_id in seen_ids:
            raise QualityError(f"duplicate quality request id {request_id!r}")
        seen_ids.add(request_id)
        if request_id not in requests:
            raise QualityError(f"result is missing request {request_id!r}")

        text = _request_text(requests[request_id])
        failures = _evaluate_case(
            text,
            case,
            default_case_sensitive=default_case_sensitive,
        )
        case_results.append(
            {
                "request_id": request_id,
                "passed": not failures,
                "failures": failures,
                "text": text,
            }
        )

    passed_count = sum(item["passed"] for item in case_results)
    return {
        "schema_version": QUALITY_SCHEMA_VERSION,
        "kind": "quality",
        "suite": suite.get("name"),
        "suite_digest": suite.get("_suite_digest"),
        "run_id": result.get("run_id"),
        "passed": passed_count == len(case_results),
        "case_count": len(case_results),
        "passed_count": passed_count,
        "failed_count": len(case_results) - passed_count,
        "cases": case_results,
    }


def write_quality_report(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def _requests_by_id(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_requests = document.get("requests")
    if not isinstance(raw_requests, list):
        raise QualityError("result.requests must be an array")
    requests: dict[str, dict[str, Any]] = {}
    for request in raw_requests:
        if not isinstance(request, dict):
            continue
        request_id = request.get("request_id")
        if isinstance(request_id, str):
            requests[request_id] = request
    return requests


def _request_text(request: dict[str, Any]) -> str:
    metadata = request.get("metadata")
    text = metadata.get("text") if isinstance(metadata, dict) else None
    if not isinstance(text, str):
        raise QualityError(
            f"request {request.get('request_id')!r} has no metadata.text"
        )
    return text


def _evaluate_case(
    text: str,
    case: dict[str, Any],
    *,
    default_case_sensitive: bool,
) -> list[str]:
    case_sensitive = bool(case.get("case_sensitive", default_case_sensitive))
    haystack = text if case_sensitive else text.casefold()

    def normalize(value: str) -> str:
        return value if case_sensitive else value.casefold()

    failures: list[str] = []
    must_contain_all = _string_list(case, "must_contain_all")
    for expected in must_contain_all:
        if normalize(expected) not in haystack:
            failures.append(f"missing required text: {expected!r}")

    must_contain_any = _string_list(case, "must_contain_any")
    if must_contain_any and not any(
        normalize(expected) in haystack for expected in must_contain_any
    ):
        failures.append(
            "missing any-of text: "
            + ", ".join(repr(expected) for expected in must_contain_any)
        )

    for forbidden in _string_list(case, "must_not_contain"):
        if normalize(forbidden) in haystack:
            failures.append(f"found forbidden text: {forbidden!r}")

    min_chars = case.get("min_chars")
    if min_chars is not None:
        if not isinstance(min_chars, int) or min_chars < 0:
            raise QualityError("min_chars must be a non-negative integer")
        if len(text) < min_chars:
            failures.append(f"text length {len(text)} < min_chars {min_chars}")

    max_chars = case.get("max_chars")
    if max_chars is not None:
        if not isinstance(max_chars, int) or max_chars < 0:
            raise QualityError("max_chars must be a non-negative integer")
        if len(text) > max_chars:
            failures.append(f"text length {len(text)} > max_chars {max_chars}")

    regex = case.get("regex")
    if regex is not None:
        if not isinstance(regex, str):
            raise QualityError("regex must be a string")
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            matched = re.search(regex, text, flags) is not None
        except re.error as exc:
            raise QualityError(f"invalid regex {regex!r}: {exc}") from exc
        if not matched:
            failures.append(f"regex did not match: {regex!r}")

    return failures


def _string_list(case: dict[str, Any], key: str) -> list[str]:
    value = case.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise QualityError(f"{key} must be an array of strings")
    return value
