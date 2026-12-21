# MLX 8-bit KV cache quantization: negative result

This experiment is rejected as an optimization.

## Environment

Same environment and model as the
[MLX repeatability baseline](2026-12-21-mlx-qwen3-0.6b-4bit.md).

## Change

- Reference: no KV-cache quantization.
- Candidate: 8-bit KV cache, group size 64, quantization from token 0.

Both runs used chat-template input, thinking disabled, blocked EOS, one warmup
request, concurrency 1, and greedy sampling.

## Commands

```bash
PYTHONPATH=src .venv/bin/python -m inferproof run \
  --workload workloads/mlx-qwen3-0.6b-4bit.json \
  --backend mlx \
  --model-path .models/Qwen3-0.6B-4bit \
  --out benchmarks/results/2026-12-21-mlx-qwen3-0.6b-4bit-kv8-reference.json

PYTHONPATH=src .venv/bin/python -m inferproof run \
  --workload workloads/mlx-qwen3-0.6b-4bit.json \
  --backend mlx \
  --model-path .models/Qwen3-0.6B-4bit \
  --kv-bits 8 \
  --quantized-kv-start 0 \
  --out benchmarks/results/2026-12-21-mlx-qwen3-0.6b-4bit-kv8-candidate.json

PYTHONPATH=src .venv/bin/python -m inferproof compare \
  --reference benchmarks/results/2026-12-21-mlx-qwen3-0.6b-4bit-kv8-reference.json \
  --candidate benchmarks/results/2026-12-21-mlx-qwen3-0.6b-4bit-kv8-candidate.json \
  --out benchmarks/results/2026-12-21-mlx-qwen3-0.6b-4bit-kv8-comparison.json
```

## Results

| Run | Wall time | Throughput | Peak memory | TTFT p50 | TPOT p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| reference | 190.29 ms | 294.28 tok/s | 0.453 GB | 12.26 ms | 2.88 ms |
| 8-bit KV | 336.24 ms | 166.55 tok/s | 0.453 GB | 18.41 ms | 5.30 ms |

Correctness result:

- `FAIL`, `1/3` requests had exact token-id matches;
- `medium` diverged at output token 11;
- `long` diverged at output token 5;
- the comparison recorded `kv_bits: null -> 8` as the optimization change;
- throughput delta was `-43.41%`;
- measured peak memory did not decrease.

## Decision

Do not enable 8-bit KV cache quantization for this workload. On short
generations, quantization overhead is not amortized and the output changed.
The result is not an improvement and no optimization-result entry is created.

## Reversal condition

Revisit 8-bit KV caching only with a long-context workload where KV memory
dominates, a quality check that tolerates quantization drift, and repeated runs
showing lower memory or better throughput without an unacceptable quality loss.

## Limits

- One baseline/candidate pair, not a statistical distribution.
- The 56-token smoke workload is short and may not amortize quantization setup.
- MLX's peak-memory metric may hide KV-specific memory changes.
