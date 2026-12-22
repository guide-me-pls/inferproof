"""Drive a real vLLM engine with concurrent requests and profile host steps."""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import pstats
import statistics
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CONTEXT_PARAGRAPH = (
    "This production runbook describes a multi-tenant inference cluster. "
    "Each replica owns a bounded KV cache, the scheduler admits work only "
    "while token and block budgets remain, and operators inspect queue delay, "
    "prefill progress, decode latency, and GPU idle gaps before changing "
    "routing or batch limits. "
)


def build_prompts(
    count: int,
    *,
    context_repeats: int,
) -> list[str]:
    if count <= 0:
        raise ValueError("count must be positive")
    if context_repeats < 0:
        raise ValueError("context_repeats cannot be negative")
    context = CONTEXT_PARAGRAPH * context_repeats
    return [
        (
            f"{context}\nRequest {index}: summarize the admission rule in one "
            "sentence and return the request number only."
        )
        for index in range(count)
    ]


def summarize_ns(values: Iterable[int]) -> dict[str, float | int | None]:
    present = [value for value in values if value >= 0]
    if not present:
        return {"count": 0, "p50_ms": None, "p95_ms": None}
    ordered = sorted(present)
    p50 = statistics.median(ordered)
    p95_index = max(0, min(len(ordered) - 1, int(len(ordered) * 0.95) - 1))
    return {
        "count": len(ordered),
        "p50_ms": p50 / 1_000_000,
        "p95_ms": ordered[p95_index] / 1_000_000,
    }


def summarize_requests(
    requests: list[dict[str, Any]],
    *,
    wall_s: float,
) -> dict[str, Any]:
    ttfts = [
        request["ttft_s"] * 1_000_000_000
        for request in requests
        if isinstance(request.get("ttft_s"), (int, float))
    ]
    totals = [
        request["total_s"] * 1_000_000_000
        for request in requests
        if isinstance(request.get("total_s"), (int, float))
    ]
    output_tokens = sum(int(request.get("output_tokens", 0)) for request in requests)
    return {
        "request_count": len(requests),
        "success_count": sum(request.get("status") == "ok" for request in requests),
        "output_tokens": output_tokens,
        "wall_s": wall_s,
        "output_tokens_per_second": output_tokens / wall_s if wall_s > 0 else None,
        "ttft": summarize_ns(int(value) for value in ttfts),
        "total_latency": summarize_ns(int(value) for value in totals),
    }


def _profile_rows(
    profile: cProfile.Profile,
    *,
    prefix: str,
) -> list[dict[str, Any]]:
    stats = pstats.Stats(profile)
    rows = []
    for (filename, line, function), values in stats.stats.items():
        if prefix not in filename:
            continue
        _, _, _, calls, _, cumulative, _ = values
        rows.append(
            {
                "function": f"{Path(filename).name}:{line}:{function}",
                "calls": calls,
                "cumulative_s": cumulative,
            }
        )
    return sorted(
        rows,
        key=lambda row: row["cumulative_s"],
        reverse=True,
    )[:20]


def _gpu_sample() -> dict[str, float | int | None]:
    try:
        import pynvml

        pynvml.nvmlInit()
        used = []
        utilization = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            used.append(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            utilization.append(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        return {
            "max_used_gb": max(used) / 1_000_000_000 if used else None,
            "max_gpu_util_percent": max(utilization) if utilization else None,
        }
    except Exception:  # noqa: BLE001 - NVML is optional observational data
        return {"max_used_gb": None, "max_gpu_util_percent": None}


def run(
    *,
    model: str,
    request_count: int,
    context_repeats: int,
    max_new_tokens: int,
    max_model_len: int,
    max_num_seqs: int,
    max_batched_tokens: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    admission_window: int,
    profile: bool,
) -> dict[str, Any]:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    prompts = build_prompts(
        request_count,
        context_repeats=context_repeats,
    )
    prompt_tokens = [
        len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        for prompt in prompts
    ]

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=model,
            dtype="float16",
            max_model_len=max_model_len,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_batched_tokens,
            enforce_eager=True,
            enable_prefix_caching=False,
            tensor_parallel_size=tensor_parallel_size,
        )
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        ignore_eos=True,
    )
    if admission_window <= 0:
        raise ValueError("admission_window must be positive")
    window = min(admission_window, request_count)
    started = time.perf_counter()

    request_state = {
        f"request-{index}": {
            "request_id": f"request-{index}",
            "prompt_index": index,
            "prompt_tokens": prompt_tokens[index],
            "started_s": started,
            "first_token_s": None,
            "finished_s": None,
            "token_ids": [],
            "status": "unfinished",
        }
        for index in range(request_count)
    }
    pending_index = 0
    outstanding = 0
    while pending_index < request_count and outstanding < window:
        engine.add_request(f"request-{pending_index}", prompts[pending_index], sampling)
        pending_index += 1
        outstanding += 1
    step_durations_ns: list[int] = []
    scheduled_tokens_per_step: list[int] = []
    gpu_used_gb: list[float] = []
    gpu_utilization: list[int] = []
    profile_handle = cProfile.Profile() if profile else None
    if profile_handle is not None:
        profile_handle.enable()

    max_steps = max_model_len * 4
    while (
        pending_index < request_count or outstanding > 0
    ) and len(step_durations_ns) < max_steps:
        step_started = time.perf_counter_ns()
        outputs = engine.step()
        step_finished = time.perf_counter_ns()
        step_durations_ns.append(step_finished - step_started)
        step_tokens = 0
        for output in outputs:
            state = request_state[output.request_id]
            if not output.outputs or not output.outputs[0].token_ids:
                continue
            token_ids = list(output.outputs[0].token_ids)
            step_tokens += len(token_ids)
            state["token_ids"] = token_ids
            if state["first_token_s"] is None:
                state["first_token_s"] = time.perf_counter()
            if output.finished:
                state["finished_s"] = time.perf_counter()
                state["status"] = "ok"
                outstanding -= 1
        scheduled_tokens_per_step.append(step_tokens)
        sample = _gpu_sample()
        if isinstance(sample["max_used_gb"], (int, float)):
            gpu_used_gb.append(float(sample["max_used_gb"]))
        if isinstance(sample["max_gpu_util_percent"], (int, float)):
            gpu_utilization.append(int(sample["max_gpu_util_percent"]))
        while pending_index < request_count and outstanding < window:
            engine.add_request(
                f"request-{pending_index}",
                prompts[pending_index],
                sampling,
            )
            pending_index += 1
            outstanding += 1

    if profile_handle is not None:
        profile_handle.disable()
    wall_s = time.perf_counter() - started
    shutdown = getattr(engine, "shutdown", None)
    if callable(shutdown):
        shutdown()

    requests = []
    for state in request_state.values():
        first = state["first_token_s"]
        finished = state["finished_s"]
        requests.append(
            {
                "request_id": state["request_id"],
                "prompt_index": state["prompt_index"],
                "prompt_tokens": state["prompt_tokens"],
                "output_tokens": len(state["token_ids"]),
                "token_ids": state["token_ids"],
                "ttft_s": None if first is None else first - started,
                "total_s": None if finished is None else finished - started,
                "status": state["status"],
            }
        )

    result = {
        "schema_version": "0.1",
        "kind": "vllm_concurrency_eval",
        "model": model,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "multiprocessing": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"),
        },
        "config": {
            "request_count": request_count,
            "context_repeats": context_repeats,
            "max_new_tokens": max_new_tokens,
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": max_batched_tokens,
            "gpu_memory_utilization": gpu_memory_utilization,
            "tensor_parallel_size": tensor_parallel_size,
            "admission_window": window,
            "profile": profile,
        },
        "summary": summarize_requests(requests, wall_s=wall_s),
        "step_time": summarize_ns(step_durations_ns),
        "scheduled_tokens_per_step": {
            "p50": (
                statistics.median(scheduled_tokens_per_step)
                if scheduled_tokens_per_step
                else None
            ),
            "max": max(scheduled_tokens_per_step) if scheduled_tokens_per_step else None,
        },
        "gpu": {
            "max_used_gb": max(gpu_used_gb) if gpu_used_gb else None,
            "max_util_percent": max(gpu_utilization) if gpu_utilization else None,
            "mean_util_percent": (
                statistics.mean(gpu_utilization) if gpu_utilization else None
            ),
        },
        "requests": requests,
    }
    if profile_handle is not None:
        result["profile"] = {
            "scheduler": _profile_rows(profile_handle, prefix="vllm/v1/core/sched/"),
            "vllm_v1": _profile_rows(profile_handle, prefix="vllm/v1/"),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--context-repeats", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--admission-window", type=int, default=32)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = run(
        model=args.model,
        request_count=args.requests,
        context_repeats=args.context_repeats,
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_batched_tokens=args.max_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        admission_window=args.admission_window,
        profile=args.profile,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], indent=2))
    print(f"result: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
