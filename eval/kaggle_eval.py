from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_MATRIX = EVAL_DIR / "model_matrix.json"
DEFAULT_TASKS = EVAL_DIR / "tasks.jsonl"


def _log(message: str) -> None:
    print(f"[inferproof-eval] {message}", flush=True)


def load_model_matrix(path: str | Path = DEFAULT_MATRIX) -> dict[str, Any]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("models"), list):
        raise TypeError("model matrix must contain a models array")
    models = document["models"]
    ids: set[str] = set()
    for model in models:
        if not isinstance(model, dict):
            raise TypeError("each model entry must be an object")
        model_id = model.get("id")
        hf_id = model.get("hf_id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model entry is missing id")
        if not isinstance(hf_id, str) or not hf_id:
            raise ValueError(f"model {model_id!r} is missing hf_id")
        if model_id in ids:
            raise ValueError(f"duplicate model id: {model_id}")
        ids.add(model_id)
    return document


def load_tasks(path: str | Path = DEFAULT_TASKS) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    ids: set[str] = set()
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        task = json.loads(line)
        if not isinstance(task, dict):
            raise TypeError(f"task line {line_number} must be an object")
        task_id = task.get("id")
        prompt = task.get("prompt")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"task line {line_number} is missing id")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"task {task_id!r} is missing prompt")
        if task_id in ids:
            raise ValueError(f"duplicate task id: {task_id}")
        ids.add(task_id)
        tasks.append(task)
    if not tasks:
        raise ValueError("task file is empty")
    return tasks


def check_quality(text: str, task: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    lowered = text.casefold()
    must_contain_any = [
        item.casefold() for item in task.get("must_contain_any", [])
    ]
    if must_contain_any and not any(item in lowered for item in must_contain_any):
        failures.append(
            "missing any required text: "
            + ", ".join(repr(item) for item in task["must_contain_any"])
        )
    for item in task.get("must_not_contain", []):
        if item.casefold() in lowered:
            failures.append(f"found forbidden text: {item!r}")
    return {"passed": not failures, "failures": failures}


def select_model(
    matrix: dict[str, Any],
    model_id: str,
) -> dict[str, Any]:
    for model in matrix["models"]:
        if model["id"] == model_id:
            return dict(model)
    raise ValueError(
        f"unknown model {model_id!r}; use --list-models to see valid ids"
    )


def _format_prompt(tokenizer: Any, prompt: str) -> str:
    if not hasattr(tokenizer, "apply_chat_template"):
        return prompt
    messages = [{"role": "user", "content": prompt}]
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


def configure_vllm_environment(*, triton_force_first_config: bool) -> bool:
    """Configure vLLM before its first import and return the effective setting."""
    if triton_force_first_config:
        os.environ["VLLM_TRITON_FORCE_FIRST_CONFIG"] = "1"
    value = os.environ.get("VLLM_TRITON_FORCE_FIRST_CONFIG", "")
    return value.strip().casefold() not in {"", "0", "false", "no", "off"}


def _environment() -> dict[str, Any]:
    environment: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch

        environment["torch"] = torch.__version__
        environment["cuda"] = torch.version.cuda
        environment["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            environment["device"] = torch.cuda.get_device_name(0)
            environment["capability"] = torch.cuda.get_device_capability(0)
            environment["device_count"] = torch.cuda.device_count()
    except ImportError:
        environment["torch"] = None
    return environment


def _metric_summary(values: Iterable[float | None]) -> dict[str, float | None]:
    present = [value for value in values if isinstance(value, (int, float))]
    if not present:
        return {"median": None, "min": None, "max": None}
    return {
        "median": statistics.median(present),
        "min": min(present),
        "max": max(present),
    }


def _task_result(
    task: dict[str, Any],
    text: str,
    token_ids: list[int],
    *,
    ttft_s: float | None,
    total_s: float,
    peak_memory_gb: float | None,
) -> dict[str, Any]:
    quality = check_quality(text, task)
    tpot_s = None
    if ttft_s is not None and len(token_ids) > 1:
        tpot_s = max(0.0, total_s - ttft_s) / (len(token_ids) - 1)
    return {
        "id": task["id"],
        "category": task.get("category"),
        "text": text,
        "token_ids": token_ids,
        "output_tokens": len(token_ids),
        "ttft_s": ttft_s,
        "tpot_s": tpot_s,
        "total_s": total_s,
        "output_tokens_per_second": (
            len(token_ids) / total_s if total_s > 0 else None
        ),
        "peak_memory_gb": peak_memory_gb,
        "quality": quality,
    }


def _generation_output(holder: dict[str, Any]) -> Any:
    error = holder.get("error")
    if error is not None:
        raise RuntimeError("generation failed in the worker thread") from error
    output = holder.get("output")
    if output is None:
        raise RuntimeError(
            "generation produced no output; inspect the worker-thread traceback"
        )
    return output


def _result_filename(model_id: str, engine: str) -> str:
    return f"{model_id.replace('/', '-')}-{engine}.json"


def run_transformers(
    model: dict[str, Any],
    tasks: list[dict[str, Any]],
    *,
    max_model_len: int,
    max_new_tokens: int | None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    _log(f"loading {model['hf_id']} with transformers")
    tokenizer = AutoTokenizer.from_pretrained(
        model["hf_id"],
        trust_remote_code=True,
    )
    load_started = time.perf_counter()
    language_model = AutoModelForCausalLM.from_pretrained(
        model["hf_id"],
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    ).eval()
    load_s = time.perf_counter() - load_started
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    results: list[dict[str, Any]] = []
    for task in tasks:
        _log(f"task {task['id']} (transformers)")
        prompt = _format_prompt(tokenizer, task["prompt"])
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=False,
        )
        generation_kwargs = {
            **inputs,
            "max_new_tokens": max_new_tokens or task.get("max_new_tokens", 64),
            "do_sample": False,
            "streamer": streamer,
        }
        holder: dict[str, Any] = {}

        def generate(
            holder: dict[str, Any] = holder,
            generation_kwargs: dict[str, Any] = generation_kwargs,
        ) -> None:
            try:
                holder["output"] = language_model.generate(**generation_kwargs)
            except Exception as error:  # noqa: BLE001 - re-raised on the main thread
                holder["error"] = error

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        worker = threading.Thread(target=generate)
        worker.start()
        first_token = None
        text_parts: list[str] = []
        for part in streamer:
            if part and first_token is None:
                first_token = time.perf_counter()
            if part:
                text_parts.append(part)
        worker.join()
        finished = time.perf_counter()
        output_ids = _generation_output(holder)[0][
            inputs["input_ids"].shape[-1] :
        ].tolist()
        text = tokenizer.decode(output_ids, skip_special_tokens=True)
        results.append(
            _task_result(
                task,
                text,
                output_ids,
                ttft_s=None if first_token is None else first_token - started,
                total_s=finished - started,
                peak_memory_gb=torch.cuda.max_memory_allocated() / 1_000_000_000,
            )
        )

    return {
        "engine": "transformers",
        "model_load_s": load_s,
        "config": {
            "dtype": "float16",
            "max_model_len": max_model_len,
            "max_new_tokens": max_new_tokens,
        },
        "tasks": results,
    }


def run_vllm(
    model: dict[str, Any],
    tasks: list[dict[str, Any]],
    *,
    max_model_len: int,
    max_new_tokens: int | None,
    enforce_eager: bool,
    enable_prefix_caching: bool,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    skip_mm_profiling: bool,
    mm_encoder_attn_backend: str | None,
    kv_cache_dtype: str | None,
    triton_force_first_config: bool,
) -> dict[str, Any]:
    triton_force_first_config = configure_vllm_environment(
        triton_force_first_config=triton_force_first_config
    )
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams

    _log(
        f"loading {model['hf_id']} with vLLM "
        f"(tp={tensor_parallel_size}, max_model_len={max_model_len})"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model["hf_id"],
        trust_remote_code=True,
    )
    load_started = time.perf_counter()
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=model["hf_id"],
            dtype="float16",
            max_model_len=max_model_len,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            enable_prefix_caching=enable_prefix_caching,
            tensor_parallel_size=tensor_parallel_size,
            skip_mm_profiling=skip_mm_profiling,
            mm_encoder_attn_backend=mm_encoder_attn_backend,
            kv_cache_dtype=kv_cache_dtype or "auto",
        )
    )
    load_s = time.perf_counter() - load_started
    _log(f"engine ready in {load_s:.1f}s")
    results: list[dict[str, Any]] = []

    def device_memory_gb() -> float | None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.used / 1_000_000_000
        except Exception:  # noqa: BLE001 - NVML failures must not abort a run
            return None

    def generate(request_id: str, prompt: str, max_tokens: int) -> dict[str, Any]:
        sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        peak_memory = device_memory_gb()
        started = time.perf_counter()
        engine.add_request(request_id, prompt, sampling)
        first_token_s: float | None = None
        finished_s: float | None = None
        token_ids: list[int] = []
        text = ""
        cached_tokens: int | None = None
        prompt_tokens = 0
        while engine.has_unfinished_requests():
            outputs = engine.step()
            now = time.perf_counter()
            sample = device_memory_gb()
            if sample is not None:
                peak_memory = max(peak_memory or 0.0, sample)
            for output in outputs:
                if output.request_id != request_id:
                    continue
                prompt_tokens = len(output.prompt_token_ids or [])
                cached_tokens = getattr(output, "num_cached_tokens", cached_tokens)
                if not output.outputs or not output.outputs[0].token_ids:
                    continue
                if first_token_s is None:
                    first_token_s = now - started
                if output.finished:
                    finished_s = now - started
                    token_ids = list(output.outputs[0].token_ids)
                    text = output.outputs[0].text
        if finished_s is None:
            finished_s = time.perf_counter() - started
        return {
            "ttft_s": first_token_s,
            "total_s": finished_s,
            "token_ids": token_ids,
            "text": text,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "peak_memory_gb": peak_memory,
        }

    _log("warmup request")
    generate(
        "warmup",
        _format_prompt(tokenizer, "Reply with the single word ready."),
        4,
    )

    for index, task in enumerate(tasks):
        _log(f"task {task['id']} ({index + 1}/{len(tasks)})")
        prompt = _format_prompt(tokenizer, task["prompt"])
        output = generate(
            f"task-{index}",
            prompt,
            max_new_tokens or task.get("max_new_tokens", 64),
        )
        result = _task_result(
            task,
            output["text"],
            output["token_ids"],
            ttft_s=output["ttft_s"],
            total_s=output["total_s"],
            peak_memory_gb=output["peak_memory_gb"],
        )
        result["prompt_tokens"] = output["prompt_tokens"]
        result["cached_tokens"] = output["cached_tokens"]
        results.append(result)

    shutdown = getattr(engine, "shutdown", None)
    if callable(shutdown):
        shutdown()

    return {
        "engine": "vllm",
        "model_load_s": load_s,
        "config": {
            "dtype": "float16",
            "max_model_len": max_model_len,
            "max_new_tokens": max_new_tokens,
            "enforce_eager": enforce_eager,
            "enable_prefix_caching": enable_prefix_caching,
            "gpu_memory_utilization": gpu_memory_utilization,
            "tensor_parallel_size": tensor_parallel_size,
            "skip_mm_profiling": skip_mm_profiling,
            "mm_encoder_attn_backend": mm_encoder_attn_backend,
            "kv_cache_dtype": kv_cache_dtype,
            "triton_force_first_config": triton_force_first_config,
        },
        "tasks": results,
    }


def evaluate(
    model: dict[str, Any],
    tasks: list[dict[str, Any]],
    *,
    engine: str,
    max_model_len: int,
    max_new_tokens: int | None,
    enforce_eager: bool,
    enable_prefix_caching: bool,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    skip_mm_profiling: bool,
    mm_encoder_attn_backend: str | None,
    kv_cache_dtype: str | None,
    triton_force_first_config: bool,
) -> dict[str, Any]:
    if engine == "transformers":
        result = run_transformers(
            model,
            tasks,
            max_model_len=max_model_len,
            max_new_tokens=max_new_tokens,
        )
    elif engine == "vllm":
        result = run_vllm(
            model,
            tasks,
            max_model_len=max_model_len,
            max_new_tokens=max_new_tokens,
            enforce_eager=enforce_eager,
            enable_prefix_caching=enable_prefix_caching,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            skip_mm_profiling=skip_mm_profiling,
            mm_encoder_attn_backend=mm_encoder_attn_backend,
            kv_cache_dtype=kv_cache_dtype,
            triton_force_first_config=triton_force_first_config,
        )
    else:
        raise ValueError(f"unknown engine: {engine}")

    task_results = result["tasks"]
    result.update(
        {
            "schema_version": "0.1",
            "kind": "kaggle_model_eval",
            "model": model,
            "environment": _environment(),
            "summary": {
                "task_count": len(task_results),
                "quality_passed": sum(
                    bool(item["quality"]["passed"]) for item in task_results
                ),
                "ttft_s": _metric_summary(
                    item["ttft_s"] for item in task_results
                ),
                "tpot_s": _metric_summary(
                    item["tpot_s"] for item in task_results
                ),
                "total_s": _metric_summary(
                    item["total_s"] for item in task_results
                ),
                "output_tokens_per_second": _metric_summary(
                    item["output_tokens_per_second"] for item in task_results
                ),
                "peak_memory_gb": _metric_summary(
                    item["peak_memory_gb"] for item in task_results
                ),
            },
        }
    )
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a small model on Kaggle-style text tasks."
    )
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--model", help="model id from the matrix")
    parser.add_argument("--model-id", help="direct Hugging Face model id override")
    parser.add_argument(
        "--engine",
        choices=("auto", "transformers", "vllm"),
        default="auto",
    )
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR / "results")
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--skip-mm-profiling", action="store_true")
    parser.add_argument("--mm-encoder-attn-backend")
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--triton-force-first-config", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    matrix = load_model_matrix(args.matrix)
    if args.list_models:
        for model in matrix["models"]:
            print(
                f"{model['id']}: {model['hf_id']} "
                f"({model.get('tier', 'unknown')}, "
                f">= {model.get('min_vram_gb', '?')} GB)"
            )
        return 0

    if not args.model and not args.model_id:
        raise SystemExit("provide --model or --model-id")
    if args.model_id:
        model = {
            "id": args.model_id,
            "hf_id": args.model_id,
            "engine": args.engine if args.engine != "auto" else "transformers",
        }
    else:
        model = select_model(matrix, args.model)

    tasks = load_tasks(args.tasks)
    engine = (
        model.get("engine", "transformers")
        if args.engine == "auto"
        else args.engine
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "model": model,
                    "engine": engine,
                    "task_count": len(tasks),
                    "tasks": [task["id"] for task in tasks],
                },
                indent=2,
            )
        )
        return 0

    result = evaluate(
        model,
        tasks,
        engine=engine,
        max_model_len=args.max_model_len
        or int(model.get("max_model_len", 4096)),
        max_new_tokens=args.max_new_tokens,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=args.enable_prefix_caching,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        skip_mm_profiling=args.skip_mm_profiling,
        mm_encoder_attn_backend=args.mm_encoder_attn_backend,
        kv_cache_dtype=args.kv_cache_dtype,
        triton_force_first_config=args.triton_force_first_config,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / _result_filename(model["id"], engine)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], indent=2))
    print(f"result: {output}")
    return 0 if result["summary"]["quality_passed"] == len(tasks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
