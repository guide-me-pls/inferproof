"""Measure prefix-cache reuse on identical long prompts.

The workload is a long shared system document followed by different questions.
The same prompts run twice: once with prefix caching disabled, once enabled.
Correctness is enforced by exact token-id comparison between the two runs.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from eval.kaggle_eval import configure_vllm_environment

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "prefix"

RUNBOOK_PARAGRAPH = (
    "This operations runbook describes the deployment of the ORION-7312 inference "
    "cluster. The cluster runs in region eu-west-4 and serves three production "
    "models behind a single router. Each model replica owns a fixed KV-cache "
    "budget, and the scheduler admits requests only while free blocks remain. "
    "Operators must check the shard count, the admission limit, and the alert "
    "threshold before changing any routing weight. The rollback plan requires a "
    "drained replica, a saved configuration snapshot, and a verified health probe. "
)

FACTS = [
    ("cluster", "ORION-7312"),
    ("region", "eu-west-4"),
    ("shard count", "48"),
    ("admission limit", "512"),
    ("alert threshold", "0.82"),
    ("rollback owner", "team-atlas"),
]

QUESTIONS = [
    ("cluster", "What is the cluster name? Answer with the value only."),
    ("region", "Which region does the cluster run in? Answer with the value only."),
    ("shard count", "How many shards does the cluster use? Answer with the number only."),
    ("admission limit", "What is the admission limit? Answer with the number only."),
    ("alert threshold", "What is the alert threshold? Answer with the number only."),
    ("rollback owner", "Which team owns the rollback? Answer with the value only."),
]


def build_shared_document(tokenizer: Any, target_tokens: int) -> str:
    """Repeat the runbook until it reaches roughly ``target_tokens`` tokens."""
    block = RUNBOOK_PARAGRAPH
    facts = "\n".join(f"{name}: {value}" for name, value in FACTS)
    text = f"INTERNAL RUNBOOK\n{facts}\n{block}"
    while len(tokenizer(text, add_special_tokens=False)["input_ids"]) < target_tokens:
        text += block
    return text


def build_prompt(tokenizer: Any, document: str, question: str) -> str:
    messages = [
        {"role": "system", "content": document},
        {"role": "user", "content": question},
    ]
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    if fraction == 0.5:
        return statistics.median(ordered)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summary(values: list[float | None]) -> dict[str, float | None]:
    present = [value for value in values if isinstance(value, (int, float))]
    if not present:
        return {"median": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "median": statistics.median(present),
        "p50": _percentile(present, 0.50),
        "p95": _percentile(present, 0.95),
        "min": min(present),
        "max": max(present),
    }


def run_once(
    engine: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    warmup_prompt: str,
) -> dict[str, Any]:
    from vllm import SamplingParams

    def device_memory_gb() -> float | None:
        try:
            import pynvml

            pynvml.nvmlInit()
            used = []
            for index in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                used.append(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            return max(used) / 1_000_000_000 if used else None
        except Exception:  # noqa: BLE001 - NVML failures must not abort a run
            return None

    def generate(request_id: str, prompt: str, sampling: Any) -> dict[str, Any]:
        peak = device_memory_gb()
        started = time.perf_counter()
        engine.add_request(request_id, prompt, sampling)
        first: float | None = None
        finished: float | None = None
        token_ids: list[int] = []
        text = ""
        cached: int | None = None
        prompt_tokens = 0
        while engine.has_unfinished_requests():
            outputs = engine.step()
            now = time.perf_counter()
            sample = device_memory_gb()
            if sample is not None:
                peak = max(peak or 0.0, sample)
            for output in outputs:
                if output.request_id != request_id:
                    continue
                prompt_tokens = len(output.prompt_token_ids or [])
                cached = getattr(output, "num_cached_tokens", cached)
                if not output.outputs or not output.outputs[0].token_ids:
                    continue
                if first is None:
                    first = now - started
                if output.finished:
                    finished = now - started
                    token_ids = list(output.outputs[0].token_ids)
                    text = output.outputs[0].text
        if finished is None:
            finished = time.perf_counter() - started
        return {
            "ttft_s": first,
            "total_s": finished,
            "token_ids": token_ids,
            "text": text,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached,
            "peak_memory_gb": peak,
        }

    generate(
        "warmup",
        warmup_prompt,
        SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
    )

    requests: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
            ignore_eos=True,
        )
        output = generate(f"request-{index}", prompt, sampling)
        ttft = output["ttft_s"]
        total = output["total_s"]
        token_ids = output["token_ids"]
        requests.append(
            {
                "index": index,
                "prompt_tokens": output["prompt_tokens"],
                "num_cached_tokens": output["cached_tokens"],
                "output_tokens": len(token_ids),
                "token_ids": token_ids,
                "text": output["text"],
                "ttft_s": ttft,
                "total_s": total,
                "tpot_s": (
                    (total - ttft) / (len(token_ids) - 1)
                    if ttft is not None and len(token_ids) > 1
                    else None
                ),
                "output_tokens_per_second": (
                    len(token_ids) / total if total > 0 else None
                ),
                "peak_memory_gb": output["peak_memory_gb"],
            }
        )
    ttfts = [item["ttft_s"] for item in requests]
    return {
        "requests": requests,
        "summary": {
            "ttft_s": _summary(ttfts),
            "ttft_s_excluding_first": _summary(ttfts[1:]),
            "total_s": _summary([item["total_s"] for item in requests]),
            "tpot_s": _summary([item["tpot_s"] for item in requests]),
            "output_tokens_per_second": _summary(
                [item["output_tokens_per_second"] for item in requests]
            ),
            "prompt_tokens": _summary(
                [float(item["prompt_tokens"]) for item in requests]
            ),
            "cached_tokens": _summary(
                [
                    float(item["num_cached_tokens"])
                    for item in requests
                    if isinstance(item["num_cached_tokens"], (int, float))
                ]
            ),
        },
    }


def compare(baseline: dict[str, Any], cached: dict[str, Any]) -> dict[str, Any]:
    base_requests = baseline["requests"]
    cached_requests = cached["requests"]

    def median_ttft(items: list[dict[str, Any]], skip_first: bool) -> float | None:
        values = [
            item["ttft_s"]
            for item in (items[1:] if skip_first else items)
            if isinstance(item["ttft_s"], (int, float))
        ]
        return statistics.median(values) if values else None

    base_ttft = median_ttft(base_requests, skip_first=True)
    cached_ttft = median_ttft(cached_requests, skip_first=True)
    speedup = (
        base_ttft / cached_ttft
        if base_ttft and cached_ttft and cached_ttft > 0
        else None
    )
    exact = sum(
        1
        for left, right in zip(base_requests, cached_requests, strict=False)
        if left["token_ids"] == right["token_ids"]
    )
    return {
        "median_ttft_after_first_s": {
            "no_prefix_cache": base_ttft,
            "prefix_cache": cached_ttft,
        },
        "ttft_speedup": speedup,
        "exact_token_matches": exact,
        "request_count": min(len(base_requests), len(cached_requests)),
        "output_tokens_identical": all(
            left["output_tokens"] == right["output_tokens"]
            for left, right in zip(base_requests, cached_requests, strict=False)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--revision")
    parser.add_argument("--prefix-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--skip-mm-profiling", action="store_true")
    parser.add_argument("--triton-force-first-config", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--output-name")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    triton_force_first_config = configure_vllm_environment(
        triton_force_first_config=args.triton_force_first_config
    )
    import torch
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=True,
    )
    document = build_shared_document(tokenizer, args.prefix_tokens)
    prompts = [build_prompt(tokenizer, document, question) for _, question in QUESTIONS]
    warmup_prompt = build_prompt(tokenizer, "warmup", "Say hello.")

    environment: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": (
            torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        ),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }

    runs: dict[str, Any] = {}
    for label, enabled in (("no_prefix_cache", False), ("prefix_cache", True)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        load_started = time.perf_counter()
        engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=args.model,
                revision=args.revision,
                dtype="float16",
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=args.enforce_eager,
                enable_prefix_caching=enabled,
                tensor_parallel_size=args.tensor_parallel_size,
                skip_mm_profiling=args.skip_mm_profiling,
                kv_cache_dtype=args.kv_cache_dtype or "auto",
                trust_remote_code=True,
            )
        )
        load_s = time.perf_counter() - load_started
        result = run_once(
            engine,
            prompts,
            max_new_tokens=args.max_new_tokens,
            warmup_prompt=warmup_prompt,
        )
        result["model_load_s"] = load_s
        result["peak_memory_gb"] = max(
            (
                item["peak_memory_gb"]
                for item in result["requests"]
                if item["peak_memory_gb"] is not None
            ),
            default=None,
        )
        runs[label] = result
        shutdown = getattr(engine, "shutdown", None)
        if callable(shutdown):
            shutdown()
        del engine
        torch.cuda.empty_cache()

    result = {
        "schema_version": "0.1",
        "kind": "prefix_cache_eval",
        "model": {"id": args.model, "revision": args.revision},
        "environment": environment,
        "workload": {
            "shared_prefix_tokens": len(
                tokenizer(document, add_special_tokens=False)["input_ids"]
            ),
            "request_count": len(prompts),
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": True,
            "throughput_scope": "per_request_sequential",
            "dtype": "float16",
            "kv_cache_dtype": args.kv_cache_dtype,
            "enforce_eager": args.enforce_eager,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "tensor_parallel_size": args.tensor_parallel_size,
            "skip_mm_profiling": args.skip_mm_profiling,
            "triton_force_first_config": triton_force_first_config,
            "questions": [question for _, question in QUESTIONS],
        },
        "runs": runs,
        "comparison": compare(runs["no_prefix_cache"], runs["prefix_cache"]),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_name = args.output_name or (
        f"prefix-cache-{args.model.rsplit('/', 1)[-1].lower()}.json"
    )
    output = args.out_dir / output_name
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["comparison"], indent=2))
    print(json.dumps(runs["no_prefix_cache"]["summary"], indent=2))
    print(json.dumps(runs["prefix_cache"]["summary"], indent=2))
    print(f"result: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
