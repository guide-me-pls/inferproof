from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from inferproof.aggregation import (
    AggregationError,
    aggregate_result_files,
    write_aggregation,
)
from inferproof.backends.base import Backend
from inferproof.backends.mlx import MLXBackend
from inferproof.backends.mock import MockBackend
from inferproof.backends.vllm import VLLMBackend
from inferproof.clock import RealClock, VirtualClock
from inferproof.comparison import (
    ComparisonError,
    write_comparison,
)
from inferproof.decision import decide_from_files
from inferproof.lifecycle import (
    DEFAULT_LIFECYCLE,
    LifecycleError,
    audit_stage_budget,
    load_stage_catalog,
    load_stage_timing,
    write_lifecycle_audit,
)
from inferproof.probe import write_probe
from inferproof.quality import (
    QualityError,
    evaluate_quality_files,
    write_quality_report,
)
from inferproof.report import load_comparison, write_report
from inferproof.runner import run_workload, write_result
from inferproof.stage_eval import (
    StageEvalError,
    build_stage_noise_calibration,
    compare_stage_evals,
    load_stage_eval,
    load_stage_noise,
    promote_stage_eval,
    write_stage_comparison,
    write_stage_noise,
)
from inferproof.workload import WorkloadError, load_workload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inferproof",
        description="Reproducible LLM inference acceleration experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="validate a workload")
    validate_parser.add_argument("--workload", required=True, type=Path)

    run_parser = subparsers.add_parser("run", help="run a workload")
    run_parser.add_argument("--workload", required=True, type=Path)
    run_parser.add_argument(
        "--backend",
        required=True,
        choices=("mock", "mlx", "vllm"),
        help="inference backend",
    )
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument(
        "--clock",
        choices=("virtual", "real"),
        default="virtual",
        help="virtual is deterministic and synthetic; real uses wall-clock sleeps",
    )
    run_parser.add_argument("--ttft-ms", type=float, default=40.0)
    run_parser.add_argument("--tpot-ms", type=float, default=8.0)
    run_parser.add_argument(
        "--model-path",
        help="local MLX model path; defaults to workload.model",
    )
    run_parser.add_argument(
        "--max-kv-size",
        type=int,
        help="optional mlx-lm rotating KV cache size",
    )
    run_parser.add_argument(
        "--kv-bits",
        type=int,
        choices=(4, 8),
        help="MLX KV cache quantization bits",
    )
    run_parser.add_argument(
        "--kv-group-size",
        type=int,
        default=64,
        help="MLX KV quantization group size",
    )
    run_parser.add_argument(
        "--quantized-kv-start",
        type=int,
        default=0,
        help="token offset where MLX KV quantization begins",
    )
    run_parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="vLLM server base URL",
    )
    run_parser.add_argument(
        "--model",
        help="vLLM model name; defaults to the workload model",
    )
    run_parser.add_argument(
        "--api-key",
        help="vLLM bearer token; prefer the INFERPROOF_API_KEY environment variable",
    )
    run_parser.add_argument("--timeout-s", type=float, default=600.0)
    run_parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="maximum number of in-flight requests",
    )
    run_parser.add_argument(
        "--warmup-runs",
        type=int,
        default=None,
        help="unmeasured warmup requests; defaults to 1 for real backends",
    )
    run_parser.add_argument(
        "--respect-eos",
        action="store_true",
        help="stop at model EOS instead of forcing the requested output length",
    )
    run_parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="disable the chat template and send the prompt as completion text",
    )
    run_parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="preserve model thinking behavior when a chat template is used",
    )
    run_parser.add_argument(
        "--chat-template-renderer",
        choices=("optimized", "native", "compiled", "transformers"),
        default="optimized",
        help="chat-template implementation used by the MLX backend",
    )
    run_parser.add_argument(
        "--prefix-cache",
        action="store_true",
        help="reuse MLX prompt caches across requests with shared prefixes",
    )
    run_parser.add_argument(
        "--prefix-cache-size",
        type=int,
        default=4,
        help="maximum number of MLX prompt-cache entries",
    )
    run_parser.add_argument(
        "--prefix-cache-recompute-tokens",
        type=int,
        default=32,
        help="recompute this many cached suffix tokens to protect correctness",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="compare a candidate result against a reference",
    )
    compare_parser.add_argument("--reference", required=True, type=Path)
    compare_parser.add_argument("--candidate", required=True, type=Path)
    compare_parser.add_argument("--quality-suite", type=Path)
    compare_parser.add_argument("--out", required=True, type=Path)

    aggregate_parser = subparsers.add_parser(
        "aggregate",
        help="summarize repeated results after correctness/config checks",
    )
    aggregate_parser.add_argument("--results", nargs="+", required=True, type=Path)
    aggregate_parser.add_argument("--out", required=True, type=Path)

    quality_parser = subparsers.add_parser(
        "quality",
        help="evaluate deterministic task-quality rules against a result",
    )
    quality_parser.add_argument("--result", required=True, type=Path)
    quality_parser.add_argument("--suite", required=True, type=Path)
    quality_parser.add_argument("--out", required=True, type=Path)

    probe_parser = subparsers.add_parser(
        "probe-vllm",
        help="check a vLLM endpoint and its streaming token-id extension",
    )
    probe_parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    probe_parser.add_argument("--model", required=True)
    probe_parser.add_argument(
        "--api-key",
        help="vLLM bearer token; prefer the INFERPROOF_API_KEY environment variable",
    )
    probe_parser.add_argument("--timeout-s", type=float, default=30.0)
    probe_parser.add_argument("--out", required=True, type=Path)

    report_parser = subparsers.add_parser(
        "report",
        help="render a self-contained HTML evidence report",
    )
    report_parser.add_argument("--comparison", required=True, type=Path)
    report_parser.add_argument("--out", required=True, type=Path)

    lifecycle_parser = subparsers.add_parser(
        "lifecycle-audit",
        help="find the dominant stages in a request-to-token stage budget",
    )
    lifecycle_parser.add_argument("--timings", required=True, type=Path)
    lifecycle_parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_LIFECYCLE,
    )
    lifecycle_parser.add_argument("--gpu-busy-ns", type=int)
    lifecycle_parser.add_argument("--gpu-busy-target", type=float, default=0.90)
    lifecycle_parser.add_argument("--out", required=True, type=Path)

    stage_compare_parser = subparsers.add_parser(
        "stage-compare",
        help="compare a stage's code change against its own previous baseline",
    )
    stage_compare_parser.add_argument("--reference", required=True, type=Path)
    stage_compare_parser.add_argument("--candidate", required=True, type=Path)
    stage_compare_parser.add_argument("--calibration", required=True, type=Path)
    stage_compare_parser.add_argument(
        "--min-improvement-pct",
        type=float,
        default=2.0,
    )
    stage_compare_parser.add_argument(
        "--max-tail-regression-pct",
        type=float,
        default=5.0,
    )
    stage_compare_parser.add_argument("--out", required=True, type=Path)

    stage_promote_parser = subparsers.add_parser(
        "stage-promote",
        help="promote an improved stage candidate to its self-baseline",
    )
    stage_promote_parser.add_argument("--comparison", required=True, type=Path)
    stage_promote_parser.add_argument("--candidate", required=True, type=Path)
    stage_promote_parser.add_argument("--baseline", required=True, type=Path)

    stage_calibrate_parser = subparsers.add_parser(
        "stage-calibrate",
        help="measure a stage's self-noise from unchanged baseline runs",
    )
    stage_calibrate_parser.add_argument("--runs", nargs="+", required=True, type=Path)
    stage_calibrate_parser.add_argument("--minimum-runs", type=int, default=3)
    stage_calibrate_parser.add_argument("--out", required=True, type=Path)
    return parser


def _build_backend(name: str, workload_model: str, args: argparse.Namespace) -> Backend:
    if name == "mock":
        return MockBackend(ttft_ms=args.ttft_ms, tpot_ms=args.tpot_ms)
    if name == "mlx":
        return MLXBackend(
            model_path=args.model_path or workload_model,
            model_id=workload_model,
            max_kv_size=args.max_kv_size,
            kv_bits=args.kv_bits,
            kv_group_size=args.kv_group_size,
            quantized_kv_start=args.quantized_kv_start,
            ignore_eos=not args.respect_eos,
            chat_template=not args.raw_prompt,
            enable_thinking=args.enable_thinking,
            chat_template_renderer=args.chat_template_renderer,
            prefix_cache=args.prefix_cache,
            prefix_cache_size=args.prefix_cache_size,
            prefix_cache_recompute_tokens=args.prefix_cache_recompute_tokens,
        )
    if name == "vllm":
        return VLLMBackend(
            base_url=args.base_url,
            api_key=_resolve_api_key(args.api_key),
            timeout_s=args.timeout_s,
            model=args.model or workload_model,
            ignore_eos=not args.respect_eos,
            chat_template=not args.raw_prompt,
            enable_thinking=args.enable_thinking,
        )
    raise ValueError(f"unknown backend: {name}")


def _resolve_api_key(explicit: str | None) -> str | None:
    return explicit or os.environ.get("INFERPROOF_API_KEY")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "compare":
        try:
            report = decide_from_files(
                args.reference,
                args.candidate,
                args.quality_suite,
            )
        except ComparisonError as exc:
            parser.error(str(exc))
        except QualityError as exc:
            parser.error(str(exc))
        destination = write_comparison(report, args.out)
        correctness = report["correctness"]
        performance = report["performance"]
        throughput = performance["output_tokens_per_second"]

        print(f"decision: {report['decision']}")
        status = "PASS" if correctness["passed"] else "FAIL"
        print(
            f"correctness: {status} "
            f"({correctness['exact_matches']}/{correctness['request_count']} exact)"
        )
        if throughput is not None:
            message = (
                "output tok/s: "
                f"{throughput['reference']:.2f} -> "
                f"{throughput['candidate']:.2f}"
            )
            if throughput["percent_delta"] is not None:
                message += f" ({throughput['percent_delta']:+.2f}%)"
            print(message)
        print(f"report: {destination}")
        return 0 if report["exact_accepted"] else 2

    if args.command == "aggregate":
        try:
            report = aggregate_result_files(args.results)
        except (AggregationError, ComparisonError) as exc:
            parser.error(str(exc))
        destination = write_aggregation(report, args.out)
        throughput = report["metrics"]["output_tokens_per_second"]
        print(
            f"runs: {report['run_count']} "
            f"correctness: PASS ({report['run_count']}/{report['run_count']})"
        )
        if throughput is not None:
            print(
                "output tok/s: "
                f"median={throughput['median']:.2f} "
                f"range={throughput['min']:.2f}..{throughput['max']:.2f}"
            )
        print(f"report: {destination}")
        return 0

    if args.command == "quality":
        try:
            report = evaluate_quality_files(args.result, args.suite)
        except QualityError as exc:
            parser.error(str(exc))
        destination = write_quality_report(report, args.out)
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"quality: {status} "
            f"({report['passed_count']}/{report['case_count']} cases)"
        )
        print(f"report: {destination}")
        return 0 if report["passed"] else 2

    if args.command == "probe-vllm":
        try:
            backend = VLLMBackend(
                base_url=args.base_url,
                api_key=_resolve_api_key(args.api_key),
                timeout_s=args.timeout_s,
                model=args.model,
            )
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        report = backend.probe()
        destination = write_probe(report, args.out)
        print(f"probe: {'PASS' if report['passed'] else 'FAIL'}")
        print(
            "models_ok="
            f"{report['models_ok']} model_present={report['model_present']} "
            f"chat_stream_ok={report['chat_stream_ok']} "
            f"token_ids_ok={report['token_ids_ok']}"
        )
        if report["error"]:
            print(f"error: {report['error']}")
        print(f"report: {destination}")
        return 0 if report["passed"] else 2

    if args.command == "report":
        try:
            comparison = load_comparison(args.comparison)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
        destination = write_report(comparison, args.out)
        print(f"decision: {comparison['decision']}")
        print(f"report: {destination}")
        return 0

    if args.command == "lifecycle-audit":
        try:
            timings = load_stage_timing(args.timings)
            stages = load_stage_catalog(args.catalog)
            gpu_busy_ns = (
                args.gpu_busy_ns
                if args.gpu_busy_ns is not None
                else timings["gpu_busy_ns"]
            )
            report = audit_stage_budget(
                timings["stage_ns"],
                gpu_busy_ns=gpu_busy_ns,
                stages=stages,
                gpu_busy_target=args.gpu_busy_target,
            )
        except (LifecycleError, TypeError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        report["request_id"] = timings["request_id"]
        destination = write_lifecycle_audit(report, args.out)
        print(f"diagnosis: {report['diagnosis']}")
        if report["gpu_busy_ratio"] is not None:
            print(f"gpu busy: {report['gpu_busy_ratio']:.1%}")
        print(
            "80% of the budget is in "
            f"{report['pareto_stage_count_for_80_percent']} stages"
        )
        for stage in report["top_stages"][:3]:
            print(
                f"{stage['share_percent']:5.1f}% "
                f"{stage['id']}: {stage['next_optimization']}"
            )
        print(f"report: {destination}")
        return 0

    if args.command == "stage-compare":
        try:
            reference = load_stage_eval(args.reference)
            candidate = load_stage_eval(args.candidate)
            calibration = load_stage_noise(args.calibration)
            report = compare_stage_evals(
                reference,
                candidate,
                min_improvement_pct=args.min_improvement_pct,
                max_tail_regression_pct=args.max_tail_regression_pct,
                calibration=calibration,
            )
        except StageEvalError as exc:
            parser.error(str(exc))
        destination = write_stage_comparison(report, args.out)
        performance = report["performance"]
        print(f"decision: {report['decision']}")
        print(
            f"stage: {report['stage_id']} "
            f"p50_delta={performance['p50_delta_percent']:+.2f}% "
            f"p95_delta={performance['p95_delta_percent']:+.2f}%"
        )
        print(
            "correctness: "
            f"{'PASS' if report['correctness']['passed'] else 'FAIL'}"
        )
        print(
            "effective thresholds: "
            f"p50>={report['thresholds']['min_improvement_percent']:.2f}% "
            "p95_regression<="
            f"{report['thresholds']['max_tail_regression_percent']:.2f}%"
        )
        print(f"report: {destination}")
        return 0 if report["accepted"] else 2

    if args.command == "stage-promote":
        try:
            comparison = json.loads(
                args.comparison.read_text(encoding="utf-8")
            )
            baseline = promote_stage_eval(
                comparison,
                args.candidate,
                args.baseline,
            )
        except (OSError, json.JSONDecodeError, StageEvalError) as exc:
            parser.error(str(exc))
        print(f"baseline: {baseline}")
        return 0

    if args.command == "stage-calibrate":
        try:
            runs = [load_stage_eval(path) for path in args.runs]
            calibration = build_stage_noise_calibration(
                runs,
                minimum_runs=args.minimum_runs,
            )
        except StageEvalError as exc:
            parser.error(str(exc))
        destination = write_stage_noise(calibration, args.out)
        print(
            f"stage: {calibration['stage_id']} "
            f"runs={calibration['run_count']} "
            f"p50_noise={calibration['p50_noise_percent']:.2f}% "
            f"p95_noise={calibration['p95_noise_percent']:.2f}%"
        )
        print(
            "recommended thresholds: "
            f"p50>={calibration['recommended_min_improvement_percent']:.2f}% "
            "p95_regression<="
            f"{calibration['recommended_max_tail_regression_percent']:.2f}%"
        )
        print(f"report: {destination}")
        return 0

    try:
        workload = load_workload(args.workload)
    except WorkloadError as exc:
        parser.error(str(exc))

    if args.command == "validate":
        print(
            f"valid workload: {workload.name} "
            f"({len(workload.requests)} requests, model={workload.model})"
        )
        return 0

    if args.backend == "mock":
        clock = VirtualClock() if args.clock == "virtual" else RealClock()
    else:
        clock = RealClock()
    try:
        backend = _build_backend(args.backend, workload.model, args)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    try:
        warmup_runs = args.warmup_runs
        if warmup_runs is None:
            warmup_runs = 0 if args.backend == "mock" else 1
        result = run_workload(
            workload,
            backend,
            clock,
            concurrency=args.concurrency,
            warmup_runs=warmup_runs,
        )
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    destination = write_result(result, args.out)

    print(json.dumps(result.metrics.to_dict(), indent=2))
    print(f"result: {destination}")
    if isinstance(clock, VirtualClock):
        print("warning: virtual-clock results are synthetic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

