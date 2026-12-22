# MLX chat-template renderer wiring: exact output, no end-to-end speed claim

Recorded 2026-12-22 on an Apple M5 Pro with the local
`Qwen3-0.6B-4bit` MLX model.

This experiment connects the already accepted ChatML renderer to the real
`MLXBackend._format_prompt` path. It validates exact output equivalence. It
does **not** claim a reliable end-to-end speedup from the renderer change.

## Code boundary

```text
MLXBackend._format_prompt
  -> inferproof.chat_template.format_user_prompt
     -> digest-guarded native Qwen3 ChatML path
```

The CLI records the chosen implementation in
`backend.config.chat_template_renderer`. The comparison treats it as an
optimization variable; model identity, prompt behavior, warmup, concurrency and
the token-id correctness gate remain invariants.

## Invocation

Each side used four independent runs with:

```bash
PYTHONPATH=src .venv/bin/python -m inferproof run \
  --workload workloads/mlx-qwen3-0.6b-4bit.json \
  --backend mlx \
  --model-path .models/Qwen3-0.6B-4bit \
  --warmup-runs 1 \
  --concurrency 1 \
  --chat-template-renderer <transformers|optimized> \
  --out <result.json>
```

The workload has three prompts and 56 output tokens per run. All runs used
forced output length, disabled thinking, and one unmeasured warmup.

## Exactness

All four paired comparisons were `accepted_exact`: 3/3 requests, 12/12 request
comparisons and identical output token ids. The aggregate correctness gate
also passed 4/4 on each side. Peak memory stayed at approximately 0.45 GB.

## Performance observation

| Side | Median output tok/s | Median TTFT p50 | Median end-to-end p50 |
|---|---:|---:|---:|
| `transformers` | 239.24 | 15.90 ms | 69.65 ms |
| `optimized` | 259.15 | 15.56 ms | 63.66 ms |

The per-pair throughput deltas were `+11.12%`, `+5.15%`, `+2.85%` and
`+18.97%`. That spread is much larger than the accepted renderer-stage saving
(`15.333 us -> 2.208 us` per request), and the run totals are dominated by
Metal scheduling, decode and host noise. The result is therefore **not** used
to claim an end-to-end speedup. The renderer remains valuable as a verified
CPU-stage win; the backend wiring is accepted for exact output compatibility.

## Evidence

- `benchmarks/results/2026-12-22-mlx-chat-renderer/transformers-1.json`
  through `transformers-4.json`
- `benchmarks/results/2026-12-22-mlx-chat-renderer/optimized-1.json`
  through `optimized-4.json`
- `benchmarks/results/2026-12-22-mlx-chat-renderer/transformers-aggregate.json`
- `benchmarks/results/2026-12-22-mlx-chat-renderer/optimized-aggregate.json`
- `benchmarks/results/2026-12-22-mlx-chat-renderer/comparison-1.json`
  through `comparison-4.json`
