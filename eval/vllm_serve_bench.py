"""Run an OpenAI-compatible `vllm serve` and benchmark it with InferProof.

This is the production-shaped harness: real HTTP server, EngineCore process,
continuous batching, and client-observed token events via return_token_ids.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_COMPILATION_CONFIG = ""
SHARED_DOCUMENT = (
    "You are analyzing a production language-model inference cluster. "
    "The cluster uses continuous batching, paged KV cache blocks, chunked "
    "prefill, and prefix caching. Admission control must respect both token "
    "budgets and KV block capacity. When a request arrives, the scheduler "
    "first reuses matching KV blocks, then assigns new blocks, and only "
    "preempts lower-priority requests if the block pool is exhausted. "
    "Operators monitor time to first token, inter-token latency, and GPU "
    "utilization to decide whether to raise batch limits. "
) * 12
QUESTIONS = [
    "What is the primary purpose of continuous batching? Answer in one short sentence.",
    "When does preemption happen? Answer in one short sentence.",
    "Which two budgets limit admission? Answer with the names only.",
    "What does chunked prefill help prevent? Answer in one short sentence.",
    "Name one reason operators monitor ITL. Answer in one short sentence.",
    "Explain KV cache reuse in one short sentence.",
    "Why is paged KV cache better than contiguous allocation? One sentence.",
    "What is the role of the scheduler? One sentence.",
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def build_workload(
    model: str,
    *,
    name: str,
    requests_per_pass: int = 32,
    max_new_tokens: int = 32,
    shared_prefix: str = SHARED_DOCUMENT,
    shared_prefix_repeats: int = 1,
) -> dict[str, Any]:
    prefix_text = (
        shared_prefix * shared_prefix_repeats
        if shared_prefix_repeats != 1
        else shared_prefix
    )
    requests = []
    for pass_index in range(max(1, requests_per_pass // len(QUESTIONS))):
        for q_index, question in enumerate(QUESTIONS):
            requests.append(
                {
                    "id": f"p{pass_index}-q{q_index}",
                    "prompt": (
                        f"{question}\n"
                        f"(request-context tag: pass={pass_index},q={q_index})"
                    ),
                    "max_new_tokens": max_new_tokens,
                    "metadata": {"pass": pass_index, "question_index": q_index},
                }
            )
    return {
        "schema_version": "0.1",
        "name": name,
        "model": model,
        "seed": 0,
        "shared_prefix": prefix_text,
        "requests": requests,
    }


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize_run(document: dict[str, Any]) -> dict[str, Any]:
    metrics = document["metrics"]
    latencies = metrics["latency_ms"]
    tpot_values = [
        request["metrics"]["tpot_ms"]
        for request in document["requests"]
        if request.get("status") == "ok"
        and isinstance(request.get("metrics", {}).get("tpot_ms"), (int, float))
    ]
    itl_values: list[float] = []
    for request in document["requests"]:
        stamps = request.get("token_timestamps_ns") or []
        itl_values.extend(
            (stamps[index] - stamps[index - 1]) / 1_000_000
            for index in range(1, len(stamps))
        )
    return {
        "run_id": document["run_id"],
        "concurrency": document["concurrency"],
        "success_count": metrics["success_count"],
        "request_count": metrics["request_count"],
        "output_tokens": metrics["output_tokens"],
        "wall_time_s": metrics["wall_time_ms"] / 1000,
        "output_tokens_per_second": metrics["output_tokens_per_second"],
        "ttft_p50_ms": latencies["ttft"]["p50"],
        "ttft_p95_ms": latencies["ttft"]["p95"],
        "tpot_p50_ms": latencies["tpot"]["p50"],
        "tpot_p95_ms": latencies["tpot"]["p95"],
        "mean_request_tpot_ms": (
            statistics.mean(tpot_values) if tpot_values else None
        ),
        "itl_p50_ms": _percentile(itl_values, 0.50),
        "itl_p95_ms": _percentile(itl_values, 0.95),
        "end_to_end_p50_ms": latencies["end_to_end"]["p50"],
        "peak_memory_gb_max": metrics.get("peak_memory_gb_max"),
    }


ENGINE_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
    "vllm:num_preemptions_total",
)


def fetch_engine_stats(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(
            f"{base_url.rstrip('/')}/metrics", timeout=3
        ) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return out
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_name = parts[0].split("{", 1)[0]
        if metric_name not in ENGINE_METRICS:
            continue
        try:
            value = float(parts[1])
        except ValueError:
            continue
        out[metric_name] = max(out.get(metric_name, 0.0), value)
    return out


def run_cell(
    *,
    workload_path: Path,
    base_url: str,
    model: str,
    concurrency: int,
    warmup_runs: int,
    out_path: Path,
) -> dict[str, Any]:
    if warmup_runs > 0:
        _warmup_prefix(
            workload_path=workload_path,
            base_url=base_url,
            model=model,
            warmup_requests=warmup_runs,
        )
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        src_dir + os.pathsep + env["PYTHONPATH"]
        if env.get("PYTHONPATH")
        else src_dir
    )
    command = [
        sys.executable,
        "-m",
        "inferproof",
        "run",
        "--workload",
        str(workload_path),
        "--backend",
        "vllm",
        "--base-url",
        base_url,
        "--model",
        model,
        "--concurrency",
        str(concurrency),
        "--warmup-runs",
        "0",
        "--out",
        str(out_path),
    ]
    subprocess.run(command, check=True, env=env)
    document = json.loads(out_path.read_text(encoding="utf-8"))
    return document


def _warmup_prefix(
    *,
    workload_path: Path,
    base_url: str,
    model: str,
    warmup_requests: int,
) -> None:
    """Warm up with the unmodified prompt so shared-prefix KV blocks persist.

    `inferproof run --warmup-runs N` prepends `[warmup i]` to the prompt,
    which changes the very first KV block and defeats prefix-cache warmup.
    """
    import httpx

    workload = json.loads(workload_path.read_text(encoding="utf-8"))
    prompt = (
        workload.get("shared_prefix", "")
        + "\n\n"
        + workload["requests"][0]["prompt"]
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8,
        "temperature": 0,
        "ignore_eos": True,
    }
    with httpx.Client(timeout=httpx.Timeout(120.0)) as client:
        for _ in range(warmup_requests):
            response = client.post(
                f"{base_url}/v1/chat/completions", json=payload
            )
            response.raise_for_status()


def compare_documents(
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    ref_by_id = {item["request_id"]: item for item in reference["requests"]}
    cand_by_id = {item["request_id"]: item for item in candidate["requests"]}
    ids = sorted(ref_by_id)
    exact = sum(
        ref_by_id[request_id]["metadata"].get("token_ids")
        == cand_by_id[request_id]["metadata"].get("token_ids")
        for request_id in ids
    )
    ref_summary = summarize_run(reference)
    cand_summary = summarize_run(candidate)
    deltas = {}
    for key in (
        "wall_time_s",
        "output_tokens_per_second",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "tpot_p50_ms",
        "tpot_p95_ms",
    ):
        left = ref_summary[key]
        right = cand_summary[key]
        deltas[key] = (
            (right - left) / left * 100 if left and right is not None else None
        )
    return {
        "request_count": len(ids),
        "exact_matches": exact,
        "all_tokens_identical": exact == len(ids),
        "reference": ref_summary,
        "candidate": cand_summary,
        "delta_percent": deltas,
    }


def _scheduler_summary(probe_dir: Path) -> dict[str, Any]:
    files = sorted(probe_dir.glob("scheduler-*.json"))
    summaries = [
        json.loads(path.read_text(encoding="utf-8")) for path in files
    ]
    return {"files": [str(p) for p in files], "summaries": summaries}


def _tail_text(path: Path, max_bytes: int = 16000) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        return f"(could not read {path})"
    return raw[-max_bytes:].decode("utf-8", errors="replace")


def run_profile_window(
    *,
    base_url: str,
    model: str,
    out_dir: Path,
    concurrency: int,
    requests_per_cell: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    flag_path = out_dir / "cprofile.flag"
    if flag_path.exists():
        flag_path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    warmup_doc = run_cell(
        workload_path=_write_workload(
            out_dir / "profile-warmup-workload.json",
            model=model,
            name="profile-warmup",
            requests_per_pass=requests_per_cell,
            max_new_tokens=max_new_tokens,
        ),
        base_url=base_url,
        model=model,
        concurrency=concurrency,
        warmup_runs=2,
        out_path=out_dir / "profile-warmup-result.json",
    )

    flag_path.write_text("1", encoding="utf-8")
    try:
        profile_doc = run_cell(
            workload_path=_write_workload(
                out_dir / "profile-window-workload.json",
                model=model,
                name="profile-window",
                requests_per_pass=requests_per_cell,
                max_new_tokens=max_new_tokens,
            ),
            base_url=base_url,
            model=model,
            concurrency=concurrency,
            warmup_runs=0,
            out_path=out_dir / "profile-window-result.json",
        )
    finally:
        flag_path.unlink(missing_ok=True)
    time.sleep(1.0)
    return {
        "clean": summarize_run(warmup_doc),
        "profiled_window": summarize_run(profile_doc),
    }


def _write_workload(
    path: Path,
    *,
    model: str,
    name: str,
    requests_per_pass: int,
    max_new_tokens: int,
    shared_prefix_repeats: int = 1,
) -> Path:
    workload = build_workload(
        model,
        name=name,
        requests_per_pass=requests_per_pass,
        max_new_tokens=max_new_tokens,
        shared_prefix_repeats=shared_prefix_repeats,
    )
    path.write_text(json.dumps(workload, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enable-chunked-prefill", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--concurrency-levels",
        type=int,
        nargs="+",
        default=[1, 4, 8, 16, 32],
    )
    parser.add_argument("--requests-per-cell", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--shared-prefix-repeats",
        type=int,
        default=1,
        help="Multiply the default shared document this many times.",
    )
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cprofile", action="store_true")
    parser.add_argument(
        "--extra-server-arg",
        action="append",
        default=[],
        help="extra flag passed to `vllm serve` (repeatable)",
    )
    parser.add_argument(
        "--fresh-compile-cache",
        action="store_true",
        help=(
            "Use a dedicated fresh cache_dir under --out-dir so stale AOT "
            "artifacts from earlier runs cannot be loaded into a new model/config."
        ),
    )
    parser.add_argument(
        "--compilation-config",
        default=DEFAULT_COMPILATION_CONFIG,
        help=(
            "Optional vLLM compilation-config JSON override. By default "
            "vLLM's native VLLM_COMPILE + CUDA graphs are kept enabled; "
            "eval/torch_compat/sitecustomize.py supplies tuple_return on "
            "torch<2.14."
        ),
    )
    parser.add_argument("--startup-timeout-s", type=float, default=900.0)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--profile-base-url")
    parser.add_argument("--profile-concurrency", type=int, default=16)
    parser.add_argument("--profile-requests", type=int, default=128)
    parser.add_argument("--profile-max-new-tokens", type=int, default=32)
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()

    if args.profile_base_url:
        out_dir = args.out_dir or Path("/tmp/inferproof-profile")
        result = run_profile_window(
            base_url=args.profile_base_url,
            model=args.model,
            out_dir=out_dir,
            concurrency=args.profile_concurrency,
            requests_per_cell=args.profile_requests,
            max_new_tokens=args.profile_max_new_tokens,
        )
        (out_dir / "profile-window-summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2), flush=True)
        return 0

    if args.out_dir is None:
        parser.error("--out-dir is required unless --profile-base-url is set")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    probe_dir = args.out_dir / f"scheduler-probe-{args.label}"
    probe_dir.mkdir(parents=True, exist_ok=True)

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    server_log_path = args.out_dir / f"server-{args.label}.log"

    env = os.environ.copy()
    env["INFERPROOF_SCHED_PROBE_DIR"] = str(probe_dir.resolve())
    env["INFERPROOF_SCHED_CPROFILE"] = "1" if args.cprofile else "0"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["VLLM_LOGGING_LEVEL"] = "INFO"

    server_cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--served-model-name",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        args.dtype,
        "--kv-cache-dtype",
        args.kv_cache_dtype,
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--trust-remote-code",
    ]
    if args.enable_prefix_caching:
        server_cmd.append("--enable-prefix-caching")
    else:
        server_cmd.append("--no-enable-prefix-caching")
    if args.enable_chunked_prefill:
        server_cmd.append("--enable-chunked-prefill")
    if args.enforce_eager:
        server_cmd.append("--enforce-eager")
    if args.fresh_compile_cache and not args.enforce_eager:
        cache_dir = (args.out_dir / f"vllm-compile-cache-{args.label}").resolve()
        env["VLLM_CACHE_ROOT"] = str(cache_dir)
        args.compilation_config = args.compilation_config or json.dumps({"cache_dir": str(cache_dir)})
    if args.compilation_config and not args.enforce_eager:
        server_cmd.extend(["--compilation-config", args.compilation_config])
    server_cmd.extend(args.extra_server_arg)

    compat_dir = Path(__file__).resolve().parent / "torch_compat"
    if compat_dir.is_dir():
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(compat_dir)
            + (os.pathsep + existing_pp if existing_pp else "")
        )
        manifest_compat = True
    else:
        manifest_compat = False

    manifest: dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "dtype": args.dtype,
        "kv_cache_dtype": args.kv_cache_dtype,
        "server_command": server_cmd,
        "compilation_config": (
            None if args.enforce_eager else args.compilation_config
        ),
        "concurrency_levels": args.concurrency_levels,
        "requests_per_cell": args.requests_per_cell,
        "max_new_tokens": args.max_new_tokens,
        "shared_prefix_repeats": args.shared_prefix_repeats,
        "repeats": args.repeats,
        "tuple_return_compat": manifest_compat,
        "runs": [],
    }

    with server_log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            server_cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + args.startup_timeout_s
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"vllm serve exited with code {process.returncode}; "
                        f"see {server_log_path}\n"
                        f"--- server log tail ---\n"
                        f"{_tail_text(server_log_path)}"
                    )
                if _http_ok(f"{base_url}/v1/models"):
                    break
                time.sleep(3)
            else:
                raise RuntimeError(
                    f"vllm serve did not become ready within "
                    f"{args.startup_timeout_s}s; see {server_log_path}\n"
                    f"--- server log tail ---\n"
                    f"{_tail_text(server_log_path)}"
                )
            manifest["server_ready_s"] = round(
                args.startup_timeout_s
                - (deadline - time.monotonic()),
                3,
            )
            print(f"vllm serve ready at {base_url}", flush=True)

            for level in args.concurrency_levels:
                for repeat in range(args.repeats):
                    workload = build_workload(
                        args.model,
                        name=(
                            f"{args.label}-c{level}-r{repeat}-"
                            f"n{args.requests_per_cell}-t{args.max_new_tokens}"
                        ),
                        requests_per_pass=args.requests_per_cell,
                        max_new_tokens=args.max_new_tokens,
                        shared_prefix_repeats=args.shared_prefix_repeats,
                    )
                    workload_path = (
                        args.out_dir
                        / f"workload-{args.label}-c{level}-r{repeat}.json"
                    )
                    out_path = (
                        args.out_dir
                        / f"result-{args.label}-c{level}-r{repeat}.json"
                    )
                    workload_path.write_text(
                        json.dumps(workload, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    document = run_cell(
                        workload_path=workload_path,
                        base_url=base_url,
                        model=args.model,
                        concurrency=level,
                        warmup_runs=args.warmup_runs if repeat == 0 else 0,
                        out_path=out_path,
                    )
                    summary = summarize_run(document)
                    summary["engine_metrics_after"] = fetch_engine_stats(base_url)
                    manifest["runs"].append(
                        {
                            "concurrency": level,
                            "repeat": repeat,
                            "workload": str(workload_path),
                            "result": str(out_path),
                            "summary": summary,
                        }
                    )
                    print(
                        f"label={args.label} c={level} r={repeat} "
                        f"tok/s={summary['output_tokens_per_second']:.1f} "
                        f"ttft_p50={summary['ttft_p50_ms']:.1f}ms",
                        flush=True,
                    )
        finally:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

    time.sleep(2)
    manifest["scheduler_profile"] = _scheduler_summary(probe_dir)
    (args.out_dir / f"manifest-{args.label}.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"manifest: {args.out_dir / f'manifest-{args.label}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
