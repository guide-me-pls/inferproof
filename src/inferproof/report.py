from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

HEADLINE_METRICS = (
    ("output_tokens_per_second", "Output throughput", "tok/s"),
    ("ttft_p50_ms", "TTFT p50", "ms"),
    ("end_to_end_p50_ms", "End-to-end p50", "ms"),
    ("peak_memory_gb_max", "Peak memory", "GB"),
)

METRIC_LABELS = {
    "wall_time_ms": "Wall time",
    "output_tokens_per_second": "Output tokens/s",
    "peak_memory_gb_max": "Peak memory",
    "ttft_p50_ms": "TTFT p50",
    "ttft_p95_ms": "TTFT p95",
    "tpot_p50_ms": "TPOT p50",
    "tpot_p95_ms": "TPOT p95",
    "end_to_end_p50_ms": "End-to-end p50",
    "end_to_end_p95_ms": "End-to-end p95",
}

DIRECTION_LABELS = {
    "lower_is_better": "lower is better",
    "higher_is_better": "higher is better",
}


def render_report(comparison: dict[str, Any]) -> str:
    decision = str(comparison.get("decision", "rejected"))
    workload = comparison.get("workload") or {}
    title = f"{workload.get('name', 'workload')} · {decision}"
    headline_cards = "\n".join(
        _headline_card(comparison.get("performance", {}), key, label, unit)
        for key, label, unit in HEADLINE_METRICS
    )
    performance_rows = "\n".join(
        _performance_row(key, label, comparison.get("performance", {}).get(key))
        for key, label in METRIC_LABELS.items()
        if comparison.get("performance", {}).get(key) is not None
    )
    quality = _quality_section(comparison.get("quality"))
    correctness = comparison.get("correctness") or {}
    execution = comparison.get("execution") or {}

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #f5f3ed;
      --panel: #fffdf8;
      --text: #171915;
      --muted: #66695f;
      --line: #d9d5ca;
      --good: #13795b;
      --warn: #9b5d00;
      --bad: #a52a2a;
      --accent: #2459a9;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #121511;
        --panel: #1c201a;
        --text: #f1efe8;
        --muted: #b0b4a9;
        --line: #343a31;
        --good: #6cd7af;
        --warn: #f2bd65;
        --bad: #ff8f8f;
        --accent: #8eb8ff;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 15px/1.55 ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{ max-width: 1120px; margin: 0 auto; padding: 48px 24px 80px; }}
    .eyebrow {{ color: var(--accent); font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }}
    h1 {{ margin: 8px 0 12px; font-size: clamp(32px, 5vw, 58px); line-height: 1.02; letter-spacing: -.04em; }}
    h2 {{ margin: 0 0 16px; font-size: 22px; }}
    .hero {{ border-bottom: 1px solid var(--line); padding-bottom: 30px; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 10px; color: var(--muted); }}
    .badge {{ display: inline-flex; align-items: center; border-radius: 999px; padding: 7px 12px; font-weight: 750; }}
    .accepted_exact {{ color: var(--good); background: color-mix(in srgb, var(--good) 14%, transparent); }}
    .quality_compatible {{ color: var(--warn); background: color-mix(in srgb, var(--warn) 16%, transparent); }}
    .rejected {{ color: var(--bad); background: color-mix(in srgb, var(--bad) 14%, transparent); }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin: 30px 0; }}
    .card, section {{ background: var(--panel); border: 1px solid var(--line); border-radius: 18px; }}
    .card {{ padding: 20px; }}
    .card-label {{ color: var(--muted); font-size: 13px; font-weight: 650; }}
    .card-value {{ margin-top: 9px; font-size: 28px; font-weight: 800; letter-spacing: -.035em; }}
    .card-delta {{ margin-top: 5px; color: var(--muted); }}
    section {{ padding: 22px; margin-top: 16px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 720px; }}
    th, td {{ text-align: left; padding: 11px 10px; border-bottom: 1px solid var(--line); }}
    th {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; color: var(--muted); }}
    .quality-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
    .quality-item {{ border-left: 3px solid var(--line); padding-left: 12px; }}
    .pass {{ color: var(--good); }}
    .fail {{ color: var(--bad); }}
    footer {{ margin-top: 24px; color: var(--muted); font-size: 13px; }}
  </style>
</head>
<body>
<main>
  <header class="hero">
    <div class="eyebrow">InferProof evidence report</div>
    <h1>{html.escape(str(workload.get('name', 'Workload')))}</h1>
    <div class="meta">
      <span class="badge {html.escape(decision)}">{html.escape(decision)}</span>
      <span>{html.escape(str(workload.get('model', 'unknown model')))}</span>
      <span>{html.escape(str(comparison.get('backends', {}).get('reference', '?')))} → {html.escape(str(comparison.get('backends', {}).get('candidate', '?')))}</span>
    </div>
  </header>

  <div class="cards">
    {headline_cards}
  </div>

  <section>
    <h2>Correctness</h2>
    <div class="quality-grid">
      <div class="quality-item"><strong>{correctness.get('exact_matches', 0)}/{correctness.get('request_count', 0)}</strong><br>exact requests</div>
      <div class="quality-item"><strong>{_percent(correctness.get('token_agreement'))}</strong><br>token agreement</div>
      <div class="quality-item"><strong>{html.escape(str(execution.get('same')))}</strong><br>execution invariants match</div>
      <div class="quality-item"><strong>{html.escape(str(execution.get('identical')))}</strong><br>configuration identical</div>
    </div>
  </section>

  {quality}

  <section>
    <h2>Performance</h2>
    <table>
      <thead><tr><th>Metric</th><th class="num">Reference</th><th class="num">Candidate</th><th class="num">Delta</th><th>Direction</th></tr></thead>
      <tbody>{performance_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>Optimization diff</h2>
    <pre>{html.escape(json.dumps(execution.get('optimization_diff', {}), indent=2, ensure_ascii=False))}</pre>
  </section>

  <footer>Generated locally by InferProof. Exact token equality remains the only automatic acceptance gate.</footer>
</main>
</body>
</html>
"""


def write_report(comparison: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_report(comparison), encoding="utf-8")
    return destination


def load_comparison(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read comparison {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(document, dict):
        raise TypeError("comparison root must be an object")
    if document.get("decision") not in {
        "accepted_exact",
        "quality_compatible",
        "rejected",
    }:
        raise ValueError("comparison does not contain an InferProof decision")
    return document


def _headline_card(
    performance: dict[str, Any],
    key: str,
    label: str,
    unit: str,
) -> str:
    metric = performance.get(key)
    if not isinstance(metric, dict):
        return ""
    reference = _format_number(metric.get("reference"))
    candidate = _format_number(metric.get("candidate"))
    delta = _format_delta(metric.get("percent_delta"))
    return (
        '<div class="card">'
        f'<div class="card-label">{html.escape(label)}</div>'
        f'<div class="card-value">{candidate} {html.escape(unit)}</div>'
        f'<div class="card-delta">{reference} → {candidate} · {delta}</div>'
        "</div>"
    )


def _performance_row(
    key: str,
    label: str,
    metric: Any,
) -> str:
    if not isinstance(metric, dict):
        return ""
    direction = DIRECTION_LABELS.get(str(metric.get("direction")), "")
    return (
        "<tr>"
        f"<td>{html.escape(label)}</td>"
        f'<td class="num">{_format_number(metric.get("reference"))}</td>'
        f'<td class="num">{_format_number(metric.get("candidate"))}</td>'
        f'<td class="num">{_format_delta(metric.get("percent_delta"))}</td>'
        f"<td>{html.escape(direction)}</td>"
        "</tr>"
    )


def _quality_section(quality: Any) -> str:
    if not isinstance(quality, dict):
        return ""
    reference = quality.get("reference") or {}
    candidate = quality.get("candidate") or {}
    digest = quality.get("suite_digest")
    digest_text = f"{digest[:12]}…" if isinstance(digest, str) else "not recorded"
    return (
        "<section><h2>Task quality</h2>"
        f"<p><strong>{html.escape(str(quality.get('suite', 'suite')))}</strong>"
        f" · digest {html.escape(digest_text)}</p>"
        '<div class="quality-grid">'
        f'<div class="quality-item"><strong class="{_pass_class(reference.get("passed"))}">{reference.get("passed_count", 0)}/{reference.get("case_count", 0)}</strong><br>reference cases</div>'
        f'<div class="quality-item"><strong class="{_pass_class(candidate.get("passed"))}">{candidate.get("passed_count", 0)}/{candidate.get("case_count", 0)}</strong><br>candidate cases</div>'
        f'<div class="quality-item"><strong>{html.escape(str(quality.get("compatible")))}</strong><br>quality compatible</div>'
        "</div></section>"
    )


def _pass_class(passed: Any) -> str:
    return "pass" if passed else "fail"


def _format_number(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    absolute = abs(float(value))
    if absolute >= 100:
        return f"{value:.1f}"
    if absolute >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _format_delta(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:+.2f}%"


def _percent(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value * 100:.1f}%"
