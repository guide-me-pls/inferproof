# MLX prefix cache with suffix recomputation

This is a narrow accepted optimization on one Apple Silicon workload. The
result is not a general guarantee that prefix caching preserves every model's
output.

## Environment

Same environment and model as the
[MLX repeatability baseline](2026-12-21-mlx-qwen3-0.6b-4bit.md).
The measurements were produced with `inferproof==0.3.1`.

## Workload

`workloads/mlx-prefix-cache.json` has three requests. Each request contains the
same long document followed by a different question. The measured output is 16
tokens per request.

## Change

- Reference: no prefix cache.
- Candidate: MLX LRU prompt cache with 4 entries and 32 cached suffix tokens
  recomputed before decode.

Both sides use chat-template input, thinking disabled, blocked EOS, one warmup
request, concurrency 1, and greedy sampling.

## Commands

```bash
PYTHONPATH=src .venv/bin/python -m inferproof run \
  --workload workloads/mlx-prefix-cache.json \
  --backend mlx \
  --model-path .models/Qwen3-0.6B-4bit \
  --out <baseline.json>

PYTHONPATH=src .venv/bin/python -m inferproof run \
  --workload workloads/mlx-prefix-cache.json \
  --backend mlx \
  --model-path .models/Qwen3-0.6B-4bit \
  --prefix-cache \
  --prefix-cache-recompute-tokens 32 \
  --out <candidate.json>

PYTHONPATH=src .venv/bin/python -m inferproof compare \
  --reference <baseline.json> \
  --candidate <candidate.json> \
  --out <comparison.json>
```

## Results

Four baseline runs and four candidate runs were collected.

| Run | Throughput | Wall time | TTFT p50 | Prefix hits |
| --- | ---: | ---: | ---: | --- |
| baseline 1 | 260.16 tok/s | 184.50 ms | 17.90 ms | `[0, 0, 0]` |
| baseline 2 | 248.09 tok/s | 193.48 ms | 18.39 ms | `[0, 0, 0]` |
| baseline 3 | 251.03 tok/s | 191.21 ms | 18.37 ms | `[0, 0, 0]` |
| baseline 4 | 242.64 tok/s | 197.83 ms | 18.95 ms | `[0, 0, 0]` |
| candidate 1 | 267.66 tok/s | 179.33 ms | 14.52 ms | `[0, 102, 103]` |
| candidate 2 | 254.81 tok/s | 188.37 ms | 15.54 ms | `[0, 102, 103]` |
| candidate 3 | 247.78 tok/s | 193.72 ms | 15.80 ms | `[0, 102, 103]` |
| candidate 4 | 258.01 tok/s | 186.04 ms | 15.74 ms | `[0, 102, 103]` |

Median comparison:

- throughput: `249.56 -> 256.41 tok/s`, about `+2.75%`, but the observed ranges
  overlap;
- TTFT p50: `18.38 -> 15.64 ms`, about `-14.9%`;
- all 4 candidate runs matched all 3 reference token sequences exactly;
- peak memory was unchanged at `0.630 GB` in the committed runs.

## Correctness guard

Without suffix recomputation, the first prefix-cache candidate passed only
`2/3` exact token comparisons even though throughput improved by `6.88%`.
Single-run tests with recompute lengths `1`, `8`, `16`, and `64` also failed
exact output. Recompute length `32` passed `4/4` runs.

The non-monotonic behavior indicates numerical and alignment sensitivity in
cached prefill. The guard is therefore validated only for this model, backend
version, and workload.

## Decision

Accept `prefix-cache + 32-token suffix recomputation` as a TTFT optimization
for this representative shared-prefix workload. The first request remains cold;
the second and third reuse 102 and 103 prompt tokens after recomputation.

The aggregate throughput improvement is small and not the basis of the claim.
The repeatable signal is lower TTFT for requests that share a long prefix.

Aggregate files:

- `benchmarks/results/2026-12-21-mlx-prefix-cache-baseline-aggregate.json`
- `benchmarks/results/2026-12-21-mlx-prefix-cache-candidate-aggregate.json`

## Reversal condition

Reject or disable the optimization if another representative workload or model
shows any exact token mismatch, if TTFT does not improve on repeated runs, or if
cache memory causes unacceptable eviction pressure.

## Limits

- One model, one device, one shared-prefix document, and a small request set.
- Exact token equality is a stronger guard than semantic or task quality, but it
  is not a broad model-quality evaluation.
- The fourth candidate run was slower than the reference median; the accepted
  claim uses the run median rather than the best sample.
- Aggregate throughput ranges overlap, so this experiment does not establish a
  throughput improvement.
