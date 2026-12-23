"""Summarize one or more `a10_serve_eval` manifests into Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.capability_eval import compare_capability_reports


def summarize_directory(result_root: Path, out_path: Path | None = None) -> str:
    manifests = sorted(result_root.rglob("manifest-*.json"))
    lines = [
        "# ModelScope Serve Eval Summary",
        "",
        "## Capability & Startup",
        "",
        "| label | ready (s) | capability | arithmetic | reasoning | json | code | det exact (c1 vs batch) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for path in manifests:
        doc = json.loads(path.read_text(encoding="utf-8"))
        cap = doc.get("capability", {})
        cats = cap.get("categories", {})

        def fmt_cat(name: str, category_map: dict[str, dict[str, int]] = cats) -> str:
            c = category_map.get(name, {})
            return f"{c.get('passed', '-')}/{c.get('total', '-')}"

        det = doc.get("determinism_c1_vs_batch", {})
        det_str = (
            f"{det.get('exact_token_matches')}/{det.get('items')}"
            if det
            else "-"
        )
        lines.append(
            f"| `{doc['label']}` | {doc.get('server_ready_s', '-')} "
            f"| {cap.get('total_passed', '-')}/{cap.get('total_count', '-')} "
            f"| {fmt_cat('arithmetic')} | {fmt_cat('reasoning')} "
            f"| {fmt_cat('json')} | {fmt_cat('code')} | {det_str} |"
        )

    lines.extend(
        [
            "",
            "## Concurrency Sweep",
            "",
            "| label | c | tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | running max | waiting max | KV usage max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for path in manifests:
        doc = json.loads(path.read_text(encoding="utf-8"))
        for row in doc.get("concurrency_sweep", []):
            eng = row.get("engine_delta", {})
            run = eng.get("vllm:num_requests_running", eng.get("num_requests_running", "-"))
            wait = eng.get("vllm:num_requests_waiting", eng.get("num_requests_waiting", "-"))
            kv = eng.get("vllm:kv_cache_usage_perc", eng.get("kv_cache_usage_perc", "-"))
            if isinstance(kv, float):
                kv = f"{kv:.2f}"
            lines.append(
                f"| `{doc['label']}` | {row['concurrency']} "
                f"| {row.get('output_tokens_per_second', 0):.1f} "
                f"| {row.get('ttft_p50_ms', 0):.1f} | {row.get('ttft_p95_ms', 0):.1f} "
                f"| {row.get('tpot_p50_ms', 0):.1f} | {run} | {wait} | {kv} |"
            )

    lines.extend(
        [
            "",
            "## Prefix Cache A/B (cold first pass vs warm later passes)",
            "",
            "| label | cold TTFT mean (ms) | warm TTFT mean (ms) | warm delta | later exact-to-cold |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for path in manifests:
        doc = json.loads(path.read_text(encoding="utf-8"))
        pq = doc.get("prefix_ab", {}).get("per_question", [])
        if not pq:
            continue
        cold = sum(x["cold_ttft_ms"] for x in pq) / len(pq)
        warm_vals = [x["warm_ttft_mean_ms"] for x in pq if x["warm_ttft_mean_ms"] is not None]
        warm = sum(warm_vals) / len(warm_vals) if warm_vals else 0.0
        delta = (warm - cold) / cold * 100 if cold else 0.0
        exact = sum(x["later_passes_exact_to_first"] for x in pq)
        total_later = sum(x["later_passes_count"] for x in pq)
        lines.append(
            f"| `{doc['label']}` | {cold:.1f} | {warm:.1f} | {delta:+.1f}% | {exact}/{total_later} |"
        )

    lines.extend(
        [
            "",
            "## KV Stress (preemptions & KV pressure)",
            "",
            "| label | c | requests | tok/s | TTFT p50 (ms) | preemptions delta | KV usage max |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for path in manifests:
        doc = json.loads(path.read_text(encoding="utf-8"))
        ks = doc.get("kv_stress")
        if not ks:
            continue
        s = ks["summary"]
        eng = ks["engine_metrics_delta"]
        preemp = next((v for k, v in eng.items() if "preemption" in k), 0.0)
        kv = next((v for k, v in eng.items() if "kv_cache_usage_perc" in k), None)
        kv_str = f"{kv:.2f}" if isinstance(kv, float) else "-"
        lines.append(
            f"| `{doc['label']}` | {ks['concurrency']} | {ks['requests']} "
            f"| {s.get('output_tokens_per_second', 0):.1f} | {s.get('ttft_p50_ms', 0):.1f} "
            f"| {preemp:.0f} | {kv_str} |"
        )

    caps = sorted(result_root.rglob("capability-*.json"))
    if len(caps) >= 2:
        ref = json.loads(caps[0].read_text(encoding="utf-8"))
        lines.extend(["", "## Capability Pairwise vs First Model", ""])
        for other_path in caps[1:]:
            cand = json.loads(other_path.read_text(encoding="utf-8"))
            comp = compare_capability_reports(ref, cand)
            lines.append(
                f"- `{ref['label']}` ({comp['reference_passed']}) vs `{cand['label']}` "
                f"({comp['candidate_passed']}): passed_delta={comp['passed_delta']}, "
                f"exact_tokens={comp['exact_token_matches']}/{comp['total_count']}, "
                f"regressions={len(comp['regressions'])}, improvements={len(comp['improvements'])}"
            )

    text = "\n".join(lines) + "\n"
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = summarize_directory(args.result_root, args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
