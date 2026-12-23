"""One-server-per-config production eval on ModelScope A10 (or any single GPU).

Starts `vllm serve` once for a given config and runs, against the same warm engine:
  1. strict capability gate (36 items, token ids + code execution grading)
  2. short-prompt concurrency sweep with exact-token comparison vs cell c=1
  3. long shared-prefix A/B (cold vs prefix-cache-warm TTFT and exact tokens)
  4. KV-pressure stress workload reporting Prometheus preemptions and KV usage

Usage:
    python -m eval.a10_serve_eval --model /path/to/model --label glm4-w4a16 \
        --out-dir /mnt/workspace/results/glm4-w4a16
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from eval.capability_eval import run_capability_suite
from eval.vllm_serve_bench import (
    _free_port,
    _http_ok,
    _tail_text,
    build_workload,
    fetch_engine_stats,
    run_cell,
    summarize_run,
)


def run_determinism_check(
    *,
    base_url: str,
    model: str,
    out_dir: Path,
    label: str,
    concurrency_high: int = 16,
) -> dict[str, Any]:
    """Compare serial (c=1) vs batched (c=N) greedy tokens with natural EOS."""
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    from eval.capability_eval import build_jobs

    jobs = [job for job in build_jobs() if job[0] in ("arithmetic", "reasoning", "json")][:16]

    def one(prompt: str) -> tuple[list[int], str]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 128,
            "ignore_eos": False,
            "return_token_ids": True,
        }
        with httpx.Client(timeout=httpx.Timeout(180.0)) as client:
            resp = client.post(f"{base_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        choice = data["choices"][0]
        ids = choice.get("token_ids") or choice["message"].get("token_ids") or []
        return list(ids), choice["message"].get("content") or ""

    serial = [one(job[2]) for job in jobs]
    with ThreadPoolExecutor(max_workers=concurrency_high) as pool:
        parallel = list(pool.map(lambda j: one(j[2]), jobs))

    exact = sum(s[0] == p[0] for s, p in zip(serial, parallel))
    text_exact = sum(s[1] == p[1] for s, p in zip(serial, parallel))
    diffs = []
    for idx, (s, p) in enumerate(zip(serial, parallel)):
        if s[0] != p[0]:
            diffs.append(
                {
                    "job_index": idx,
                    "serial_tokens": len(s[0]),
                    "parallel_tokens": len(p[0]),
                    "serial_text": s[1][:200],
                    "parallel_text": p[1][:200],
                }
            )
    result = {
        "items": len(jobs),
        "concurrency_high": concurrency_high,
        "exact_token_matches": exact,
        "exact_text_matches": text_exact,
        "differences": diffs,
    }
    (out_dir / f"determinism-{label}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def _stats_delta(after: dict[str, float], before: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in after.items():
        before_val = before.get(key)
        if before_val is None:
            out[key] = value
        elif "per_second" not in key and ("total" in key or "sum" in key):
            out[key] = max(0.0, value - before_val)
        else:
            out[key] = value
    return out


def run_prefix_ab(
    *,
    base_url: str,
    model: str,
    out_dir: Path,
    label: str,
    prefix_repeats: int,
    concurrency: int,
    requests_per_pass: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    """A/B on identical requests: first pass cold vs later pass warm."""
    wl = build_workload(
        model,
        name=f"{label}-prefix-ab",
        requests_per_pass=requests_per_pass,
        max_new_tokens=max_new_tokens,
        shared_prefix_repeats=prefix_repeats,
    )
    wl_path = out_dir / f"workload-{label}-prefix-ab.json"
    wl_path.write_text(json.dumps(wl, indent=2) + "\n", encoding="utf-8")

    before = fetch_engine_stats(base_url)
    # Pass 0 is cold; subsequent passes reuse the same shared prefix.
    doc = run_cell(
        workload_path=wl_path,
        base_url=base_url,
        model=model,
        concurrency=concurrency,
        warmup_runs=0,
        out_path=out_dir / f"result-{label}-prefix-ab.json",
    )
    after = fetch_engine_stats(base_url)

    by_q: dict[int, list[dict[str, Any]]] = {}
    for item in doc["requests"]:
        q_idx = item["metadata"]["question_index"]
        by_q.setdefault(q_idx, []).append(item)

    per_question: list[dict[str, Any]] = []
    for q_idx, items in sorted(by_q.items()):
        items_sorted = sorted(items, key=lambda x: x["metadata"]["pass"])
        first = items_sorted[0]
        later = items_sorted[1:]
        first_ttft = first["metrics"]["ttft_ms"]
        later_ttft = statistics.mean(x["metrics"]["ttft_ms"] for x in later) if later else None
        first_ids = first["metadata"].get("token_ids") or []
        later_exact = sum(
            (x["metadata"].get("token_ids") or []) == first_ids for x in later
        )
        per_question.append(
            {
                "question_index": q_idx,
                "passes": len(items_sorted),
                "cold_ttft_ms": round(first_ttft, 3),
                "warm_ttft_mean_ms": round(later_ttft, 3) if later_ttft is not None else None,
                "warm_vs_cold_ttft_pct": (
                    round((later_ttft - first_ttft) / first_ttft * 100, 2)
                    if later_ttft is not None and first_ttft
                    else None
                ),
                "later_passes_exact_to_first": later_exact,
                "later_passes_count": len(later),
            }
        )
    return {
        "concurrency": concurrency,
        "requests_per_question_pass": requests_per_pass,
        "total_requests": len(doc["requests"]),
        "per_question": per_question,
        "engine_metrics_delta": _stats_delta(after, before),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model directory path")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--limit-mm-per-prompt", default="")
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--capability-concurrency", type=int, default=8)
    parser.add_argument("--concurrency-levels", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--requests-per-cell", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--prefix-repeats", type=int, default=1)
    parser.add_argument("--prefix-concurrency", type=int, default=8)
    parser.add_argument("--stress-concurrency", type=int, default=48)
    parser.add_argument("--stress-requests", type=int, default=192)
    parser.add_argument("--startup-timeout-s", type=float, default=900.0)
    parser.add_argument("--extra-server-arg", action="append", default=[])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = args.out_dir / f"server-{args.label}.log"

    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["VLLM_LOGGING_LEVEL"] = "INFO"
    if os.path.isdir(args.model):
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    server_cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--served-model-name",
        args.label,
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
        "--trust-remote-code",
        "--no-enable-prefix-caching" if not args.enable_prefix_caching else "--enable-prefix-caching",
    ]
    if args.enforce_eager:
        server_cmd.append("--enforce-eager")
    if args.limit_mm_per_prompt:
        server_cmd.extend(["--limit-mm-per-prompt", args.limit_mm_per_prompt])
    if args.language_model_only:
        server_cmd.append("--language-model-only")
    server_cmd.extend(args.extra_server_arg)

    report: dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "server_command": server_cmd,
        "enable_prefix_caching": args.enable_prefix_caching,
        "kv_cache_dtype": args.kv_cache_dtype,
        "max_model_len": args.max_model_len,
    }

    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            server_cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            start = time.monotonic()
            deadline = start + args.startup_timeout_s
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"vllm serve exited with code {proc.returncode}\n"
                        f"--- tail ---\n{_tail_text(log_path)}"
                    )
                if _http_ok(f"{base_url}/v1/models"):
                    break
                time.sleep(3)
            else:
                raise RuntimeError(f"server timeout\n{_tail_text(log_path)}")

            report["server_ready_s"] = round(time.monotonic() - start, 2)
            print(f"[{args.label}] server ready in {report['server_ready_s']}s at {base_url}", flush=True)

            # 1. Capability gate
            cap = run_capability_suite(
                base_url=base_url,
                model=args.label,
                label=args.label,
                concurrency=args.capability_concurrency,
            )
            cap_path = args.out_dir / f"capability-{args.label}.json"
            cap_path.write_text(json.dumps(cap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            report["capability"] = {
                k: v for k, v in cap.items() if k != "details"
            }
            print(
                f"[{args.label}] capability {cap['total_passed']}/{cap['total_count']} "
                f"{cap['categories']}",
                flush=True,
            )

            report["determinism_c1_vs_batch"] = run_determinism_check(
                base_url=base_url,
                model=args.label,
                out_dir=args.out_dir,
                label=args.label,
            )
            print(
                f"[{args.label}] determinism exact tokens: "
                f"{report['determinism_c1_vs_batch']['exact_token_matches']}"
                f"/{report['determinism_c1_vs_batch']['items']}",
                flush=True,
            )

            # 2. Concurrency sweep
            conc_results: list[dict[str, Any]] = []
            c1_doc: dict[str, Any] | None = None
            for level in args.concurrency_levels:
                wl = build_workload(
                    args.label,
                    name=f"{args.label}-conc-c{level}",
                    requests_per_pass=args.requests_per_cell,
                    max_new_tokens=args.max_new_tokens,
                )
                wl_path = args.out_dir / f"workload-{args.label}-c{level}.json"
                wl_path.write_text(json.dumps(wl, indent=2) + "\n", encoding="utf-8")
                before = fetch_engine_stats(base_url)
                doc = run_cell(
                    workload_path=wl_path,
                    base_url=base_url,
                    model=args.label,
                    concurrency=level,
                    warmup_runs=1 if c1_doc is None else 0,
                    out_path=args.out_dir / f"result-{args.label}-c{level}.json",
                )
                after = fetch_engine_stats(base_url)
                if c1_doc is None:
                    c1_doc = doc
                summary = summarize_run(doc)
                summary["engine_delta"] = _stats_delta(after, before)
                summary["concurrency"] = level
                conc_results.append(summary)
                print(
                    f"[{args.label}] c={level} tok/s={summary['output_tokens_per_second']} "
                    f"ttft_p50={summary['ttft_p50_ms']}ms tpot_p50={summary['tpot_p50_ms']}ms",
                    flush=True,
                )
            report["concurrency_sweep"] = conc_results

            # 3. Prefix cache A/B on same server
            report["prefix_ab"] = run_prefix_ab(
                base_url=base_url,
                model=args.label,
                out_dir=args.out_dir,
                label=args.label,
                prefix_repeats=args.prefix_repeats,
                concurrency=args.prefix_concurrency,
                requests_per_pass=max(24, args.prefix_concurrency * 4),
                max_new_tokens=args.max_new_tokens,
            )
            print(
                f"[{args.label}] prefix_ab done, engine delta: {report['prefix_ab']['engine_metrics_delta']}",
                flush=True,
            )

            # 4. KV pressure stress (trigger preemption on small-KV-pool models)
            stress_wl = build_workload(
                args.label,
                name=f"{args.label}-stress",
                requests_per_pass=args.stress_requests,
                max_new_tokens=512,
            )
            stress_wl_path = args.out_dir / f"workload-{args.label}-stress.json"
            stress_wl_path.write_text(json.dumps(stress_wl, indent=2) + "\n", encoding="utf-8")
            s_before = fetch_engine_stats(base_url)
            s_doc = run_cell(
                workload_path=stress_wl_path,
                base_url=base_url,
                model=args.label,
                concurrency=args.stress_concurrency,
                warmup_runs=0,
                out_path=args.out_dir / f"result-{args.label}-stress.json",
            )
            s_after = fetch_engine_stats(base_url)
            report["kv_stress"] = {
                "concurrency": args.stress_concurrency,
                "requests": args.stress_requests,
                "max_new_tokens": 512,
                "summary": summarize_run(s_doc),
                "engine_metrics_delta": _stats_delta(s_after, s_before),
            }
            print(f"[{args.label}] kv_stress delta: {report['kv_stress']['engine_metrics_delta']}", flush=True)

        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

    time.sleep(3)
    manifest_path = args.out_dir / f"manifest-{args.label}.json"
    manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{args.label}] manifest written: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
