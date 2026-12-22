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
from inferproof.tokenize_cache import (
    ExactTokenizationCache,
    tokenizer_fingerprint,
)

DEFAULT_TASKS = Path(__file__).resolve().parent / "tasks.jsonl"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

STAGE_CODE_PATHS = {
    "chat_template": [
        "eval/kaggle_eval.py::_format_prompt",
        "src/inferproof/chat_template.py::format_user_prompt",
    ],
    "tokenize": [
        "eval/stage_probe.py::_tokenize_prompt",
        "eval/stage_probe.py::_tokenize_batch",
        "transformers.PreTrainedTokenizerBase.__call__",
    ],
    "tokenize_cache": [
        "eval/stage_probe.py::_tokenize_cached",
        "eval/stage_probe.py::_tokenize_prompt",
        "src/inferproof/tokenize_cache.py::ExactTokenizationCache.get_or_compute",
        "src/inferproof/tokenize_cache.py::tokenizer_fingerprint",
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


def _tokenize_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    tokenize_impl: str = "call",
) -> list[int]:
    if tokenize_impl not in {"call", "backend"}:
        raise ValueError(f"unknown tokenize_impl: {tokenize_impl}")
    if tokenize_impl == "backend":
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            encoding = backend.encode(
                prompt,
                add_special_tokens=False,
            )
            return [int(token_id) for token_id in encoding.ids]
    encoded = tokenizer(prompt, add_special_tokens=False)
    token_ids = encoded["input_ids"]
    if isinstance(token_ids, list) and all(
        isinstance(token_id, int) for token_id in token_ids
    ):
        return token_ids
    return [int(token_id) for token_id in token_ids]


def _tokenize_batch(tokenizer: Any, prompts: list[str]) -> list[list[int]]:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return [_tokenize_prompt(tokenizer, prompt) for prompt in prompts]
    encodings = backend.encode_batch(prompts, add_special_tokens=False)
    return [
        [int(token_id) for token_id in encoding.ids]
        for encoding in encodings
    ]


def _tokenize_cached(
    cache: ExactTokenizationCache,
    tokenizer: Any,
    prompt: str,
    *,
    tokenize_impl: str = "call",
) -> list[int]:
    return list(
        cache.get_or_compute(
            prompt,
            lambda value: _tokenize_prompt(
                tokenizer,
                value,
                tokenize_impl=tokenize_impl,
            ),
        )
    )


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
    tokenize_mode: str = "sequential",
    tokenize_batch_size: int = 1,
    tokenize_impl: str = "call",
    cache: ExactTokenizationCache | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if stage not in STAGE_CODE_PATHS:
        raise ValueError(f"unsupported stage: {stage}")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    if tokenize_mode not in {"sequential", "batched"}:
        raise ValueError("tokenize_mode must be sequential or batched")
    if tokenize_batch_size <= 0:
        raise ValueError("tokenize_batch_size must be positive")
    if tokenize_impl not in {"call", "backend"}:
        raise ValueError("tokenize_impl must be call or backend")
    if stage == "tokenize_cache" and cache is None:
        raise ValueError("tokenize_cache requires a cache")
    if stage != "tokenize_cache" and cache is not None:
        raise ValueError("cache is only supported for tokenize_cache")
    if stage != "tokenize" and (
        tokenize_mode != "sequential"
        or tokenize_batch_size != 1
    ):
        raise ValueError("batch tokenize options are only supported for tokenize")
    if stage != "tokenize" and tokenize_impl != "call":
        raise ValueError("tokenize_impl is only supported for tokenize")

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
    ordered_prompts: list[str] = []
    ordered_task_ids: list[str] = []
    for task in tasks:
        task_id = task["id"]
        ordered_task_ids.append(task_id)
        ordered_prompts.append(rendered[task_id])
        if stage == "chat_template":
            expected[task_id] = rendered[task_id]
            units[task_id] = 1
        else:
            token_ids = _tokenize_prompt(
                tokenizer,
                rendered[task_id],
                tokenize_impl=tokenize_impl,
            )
            expected[task_id] = token_ids
            units[task_id] = len(token_ids)

    def invoke(task_id: str) -> Any:
        if stage == "chat_template":
            prompt = next(
                task["prompt"] for task in tasks if task["id"] == task_id
            )
            return _format_prompt(tokenizer, prompt, renderer=renderer)
        if stage == "tokenize_cache":
            return _tokenize_cached(
                cache,
                tokenizer,
                rendered[task_id],
                tokenize_impl=tokenize_impl,
            )
        return _tokenize_prompt(
            tokenizer,
            rendered[task_id],
            tokenize_impl=tokenize_impl,
        )

    use_batches = stage == "tokenize" and tokenize_batch_size > 1
    batches = [
        (
            ordered_task_ids[index : index + tokenize_batch_size],
            ordered_prompts[index : index + tokenize_batch_size],
        )
        for index in range(0, len(tasks), tokenize_batch_size)
    ]

    def invoke_batch(
        task_ids: list[str],
        prompts: list[str],
    ) -> list[Any]:
        if tokenize_mode == "batched":
            results = _tokenize_batch(tokenizer, prompts)
        else:
            results = [
                _tokenize_prompt(
                    tokenizer,
                    prompt,
                    tokenize_impl=tokenize_impl,
                )
                for prompt in prompts
            ]
        expected_results = [expected[task_id] for task_id in task_ids]
        if results != expected_results:
            raise RuntimeError("batch artifact changed during measurement")
        return results

    for _ in range(warmup):
        if use_batches:
            for task_ids, prompts in batches:
                invoke_batch(task_ids, prompts)
        else:
            for task in tasks:
                result = invoke(task["id"])
                if result != expected[task["id"]]:
                    raise RuntimeError("warmup changed the stage artifact")

    samples: list[dict[str, Any]] = []
    if use_batches:
        for batch_index, (task_ids, prompts) in enumerate(batches):
            batch_units = sum(units[task_id] for task_id in task_ids)
            for repetition in range(repeats):
                started = time.perf_counter_ns()
                invoke_batch(task_ids, prompts)
                finished = time.perf_counter_ns()
                samples.append(
                    {
                        "sample_id": f"batch-{batch_index:03d}:{repetition:03d}",
                        "duration_ns": max(1, finished - started),
                        "units": batch_units,
                    }
                )
    else:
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
    tokenize_batch_size: int = 1,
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
        "tokenize_batch_size": tokenize_batch_size,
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
    tokenize_mode: str = "sequential",
    tokenize_batch_size: int = 1,
    tokenize_impl: str = "call",
    exact_cache_enabled: bool = False,
    exact_cache_max_entries: int = 4096,
) -> dict[str, Any]:
    if stage == "tokenize_cache":
        cache = ExactTokenizationCache(
            tokenizer_fingerprint(tokenizer, model_id=model_id),
            max_entries=exact_cache_max_entries,
            enabled=exact_cache_enabled,
        )
    elif exact_cache_enabled or exact_cache_max_entries != 4096:
        raise ValueError("exact cache options are only supported for tokenize_cache")
    else:
        cache = None
    samples, artifact_sha256 = measure_stage(
        stage,
        tokenizer,
        tasks,
        repeats=repeats,
        warmup=warmup,
        renderer=renderer,
        tokenize_mode=tokenize_mode,
        tokenize_batch_size=tokenize_batch_size,
        tokenize_impl=tokenize_impl,
        cache=cache,
    )
    document = {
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
            tokenize_batch_size=tokenize_batch_size,
        ),
        "config": {
            "model_id": model_id,
            "repeats": repeats,
            "warmup": warmup,
            "add_special_tokens": False,
            "renderer": renderer,
            "tokenize_mode": tokenize_mode,
            "tokenize_batch_size": tokenize_batch_size,
            "tokenize_impl": tokenize_impl,
            **(
                {
                    "exact_cache_enabled": exact_cache_enabled,
                    "exact_cache_max_entries": exact_cache_max_entries,
                }
                if stage == "tokenize_cache"
                else {}
            ),
        },
        "correctness": {
            "passed": True,
            "artifact_sha256": artifact_sha256,
        },
        "environment": environment or _environment(),
        "samples": samples,
    }
    if cache is not None:
        document["diagnostics"] = {"tokenize_cache": cache.stats()}
    return document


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
    parser.add_argument(
        "--tokenize-mode",
        choices=("sequential", "batched"),
        default="sequential",
    )
    parser.add_argument("--tokenize-batch-size", type=int, default=1)
    parser.add_argument(
        "--tokenize-impl",
        choices=("call", "backend"),
        default="call",
    )
    parser.add_argument("--exact-cache", action="store_true")
    parser.add_argument("--exact-cache-max-entries", type=int, default=4096)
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
        tokenize_mode=args.tokenize_mode,
        tokenize_batch_size=args.tokenize_batch_size,
        tokenize_impl=args.tokenize_impl,
        exact_cache_enabled=args.exact_cache,
        exact_cache_max_entries=args.exact_cache_max_entries,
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
