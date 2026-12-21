from __future__ import annotations

from pathlib import Path
from typing import Any

from inferproof.comparison import (
    compare_run_documents,
    load_run_document,
)
from inferproof.quality import (
    evaluate_quality,
    load_quality_suite,
)

DECISION_SCHEMA_VERSION = "0.1"


def decide_from_files(
    reference_path: str | Path,
    candidate_path: str | Path,
    quality_suite_path: str | Path | None = None,
) -> dict[str, Any]:
    suite = (
        load_quality_suite(quality_suite_path)
        if quality_suite_path is not None
        else None
    )
    return decide_run_documents(
        load_run_document(reference_path),
        load_run_document(candidate_path),
        suite,
    )


def decide_run_documents(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    quality_suite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    comparison = compare_run_documents(reference, candidate)
    exact_accepted = bool(comparison["accepted"])

    if quality_suite is None:
        quality = None
        quality_compatible = False
    else:
        reference_quality = evaluate_quality(reference, quality_suite)
        candidate_quality = evaluate_quality(candidate, quality_suite)
        quality_compatible = (
            reference_quality["passed"] and candidate_quality["passed"]
        )
        quality = {
            "suite": quality_suite.get("name"),
            "suite_digest": quality_suite.get("_suite_digest"),
            "compatible": quality_compatible,
            "reference": reference_quality,
            "candidate": candidate_quality,
        }

    if exact_accepted:
        decision = "accepted_exact"
    elif quality_compatible:
        decision = "quality_compatible"
    else:
        decision = "rejected"

    return {
        **comparison,
        "decision_schema_version": DECISION_SCHEMA_VERSION,
        "decision": decision,
        "exact_accepted": exact_accepted,
        "quality_compatible": quality_compatible,
        "quality": quality,
    }
