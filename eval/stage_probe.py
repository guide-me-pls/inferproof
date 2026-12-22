"""Emit a self-comparable stage_eval for a CPU stage.

The probe deliberately measures the stage's own code boundary on a fixed task
set. Code revision may change between reference and candidate; workload,
environment, code paths, sample ids and the correctness artifact may not.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from eval.kaggle_eval import _format_prompt, load_tasks

DEFAULT_TASKS = Path(__file__).resolve().parent / "tasks.jsonl"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

STAGE_CODE_PATHS = {
    "chat_template": [
        "eval/kaggle_eval.py::_format_prompt",
    ],
    "tokenize": [
        "eval/stage_probe.py::_tokenize_prompt",
        "transformers.PreTrainedTokenizerBase.__call__",
    ],
}


def _code_revision(explicit: str | None) -> str:
    if explicit:
        return explicit
    from_environment = os.environ.get("INFERPROOF_CODE_REVISION")
    if from_environment:
        return from_environment
    try:
        completed = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    revision = completed.stdout.strip()
    if not revision:
        return "unknown"
    return revision


def _package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "transformers": _package_version("transformers"),
        "tokenizers": _package_version("tokenizers"),
        "torch": _package_version("torch"),
    }


def _tokenize_prompt(tokenizer: Any, prompt: str) -> list[int]:
    encoded = tokenizer(prompt, add_special_tokens=False)
    token_ids = encoded["input_ids"]
    if isinstance(token_ids, list) and all(
        isinstance(token_id, int) for token_id in token_ids
    ):
        return token_ids
    return [int(token_id) for token_id in token_ids]


def _artifact_sha256(artifacts: list[Any]) -> str:
    payload = json.dumps(
        artifacts,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def measure_stage(
    stage: str,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    *,
    repeats: int,
    warmup: int,
    renderer: str = "optimized",
) -> tuple[list[dict[str, Any]], str]:
    if stage not in STAGE_CODE_PATHS:
        raise ValueError(f"unsupported stage: {stage}")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if warmup < 0:
        raise ValueError("warmup cannot be negative")

    rendered = {
        task["id"]: _format_prompt(
            tokenizer,
            task["prompt"],
            renderer=renderer,
        )
        for task in tasks
    }
    expected: dict[str, Any] = {}
    units: dict[str, int] = {}
    for task in tasks:
        task_id = task["id"]
        if stage == "chat_template":
            expected[task_id] = rendered[task_id]
            units[task_id] = 1
        else:
            token_ids = _tokenize_prompt(tokenizer, rendered[task_id])
            expected[task_id] = token_ids
            units[task_id] = len(token_ids)

    def invoke(task_id: str) -> Any:
        if stage == "chat_template":
            prompt = next(
                task["prompt"] for task in tasks if task["id"] == task_id
            )
            return _format_prompt(tokenizer, prompt, renderer=renderer)
        return _tokenize_prompt(tokenizer, rendered[task_id])

    for _ in range(warmup):
        for task in tasks:
            result = invoke(task["id"])
            if result != expected[task["id"]]:
                raise RuntimeError("warmup changed the stage artifact")

    samples: list[dict[str, Any]] = []
    for task in tasks:
        task_id = task["id"]
        for repetition in range(repeats):
            started = time.perf_counter_ns()
            result = invoke(task_id)
            finished = time.perf_counter_ns()
            if result != expected[task_id]:
                raise RuntimeError("stage artifact changed during measurement")
            samples.append(
                {
                    "sample_id": f"{task_id}:{repetition:03d}",
                    "duration_ns": max(1, finished - started),
                    "units": units[task_id],
                }
            )

    ordered_artifacts = [expected[task["id"]] for task in tasks]
    return samples, _artifact_sha256(ordered_artifacts)


def build_workload(
    stage: str,
    model_id: str,
    tasks: list[dict[str, Any]],
    *,
    repeats: int,
    warmup: int,
) -> dict[str, str]:
    fixed_inputs = [
        {
            "id": task["id"],
            "prompt": task["prompt"],
            "max_new_tokens": task.get("max_new_tokens"),
        }
        for task in tasks
    ]
    digest_payload = {
        "stage": stage,
        "model_id": model_id,
        "tasks": fixed_inputs,
        "repeats": repeats,
        "warmup": warmup,
    }
    digest = hashlib.sha256(
        json.dumps(
            digest_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "id": f"{stage}:{model_id.rsplit('/', 1)[-1]}:fixed-v1",
        "digest": digest,
    }


def build_stage_eval(
    stage: str,
    model_id: str,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    *,
    repeats: int,
    warmup: int,
    code_revision: str,
    environment: dict[str, Any] | None = None,
    renderer: str = "optimized",
) -> dict[str, Any]:
    samples, artifact_sha256 = measure_stage(
        stage,
        tokenizer,
        tasks,
        repeats=repeats,
        warmup=warmup,
        renderer=renderer,
    )
    return {
        "schema_version": "0.1",
        "kind": "stage_eval",
        "stage_id": stage,
        "run_id": f"{stage}-{time.time_ns():x}",
        "code": {
            "revision": code_revision,
            "paths": STAGE_CODE_PATHS[stage],
        },
        "workload": build_workload(
            stage,
            model_id,
            tasks,
            repeats=repeats,
            warmup=warmup,
        ),
        "config": {
            "model_id": model_id,
            "repeats": repeats,
            "warmup": warmup,
            "add_special_tokens": False,
            "renderer": renderer,
        },
        "correctness": {
            "passed": True,
            "artifact_sha256": artifact_sha256,
        },
        "environment": environment or _environment(),
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGE_CODE_PATHS), required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--code-revision")
    parser.add_argument(
        "--renderer",
        choices=("optimized", "native", "compiled", "transformers"),
        default="optimized",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tasks = load_tasks(args.tasks)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    document = build_stage_eval(
        args.stage,
        args.model,
        tokenizer,
        tasks,
        repeats=args.repeats,
        warmup=args.warmup,
        code_revision=_code_revision(args.code_revision),
        renderer=args.renderer,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "stage_id": document["stage_id"],
                "run_id": document["run_id"],
                "samples": len(document["samples"]),
                "artifact_sha256": document["correctness"]["artifact_sha256"],
            },
            indent=2,
        )
    )
    print(f"result: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
