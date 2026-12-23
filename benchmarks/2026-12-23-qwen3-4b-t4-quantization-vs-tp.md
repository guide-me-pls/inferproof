# W4A16 INT4 quantization and tensor parallelism on Tesla T4

## Why test INT4 and TP=2

The full-link stage probe showed that on a single Tesla T4 running
`Qwen/Qwen3-4B-Instruct-2507` in FP16, **90.8%** of engine-step wall time is
spent in `wait_gpu_output` (waiting for GPU compute and sampling), while CPU
`Scheduler.schedule()` takes only **0.19 ms p50 (0.55%)**.

FP16 weights occupy ~7.7 GB. Tesla T4 peak memory bandwidth is 320 GB/s
(measured cuBLAS FP16 effective bandwidth ~235-246 GB/s). Reading 7.7 GB per
token at 240 GB/s sets a physical floor of ~32 ms/token. Weight quantization
(W4A16) cuts weight bytes by ~4x (measured model safetensors ~2.5 GB vs ~7.7 GB),
and tensor parallelism across two T4s (TP=2) aggregates PCIe-attached bandwidth.

## Measured throughput and latency

Model baseline: `Qwen/Qwen3-4B-Instruct-2507` (note: FP16 baseline here used
`Qwen/Qwen3-4B-Instruct-2507`; INT4 used `RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16`).
All runs: `vllm serve`, float16 KV cache, prefix caching ON, chunked prefill ON,
`max_num_seqs=64`, `max_num_batched_tokens=4096`, `VLLM_COMPILE` via the torch 2.11
FX shim, temperature=0, `max_new_tokens=32`, 2 repeats per level.

| Config | c=1 tok/s | c=1 TPOT | c=8 tok/s | c=32 tok/s | c=32 TTFT p50 |
|---|---:|---:|---:|---:|---:|
| FP16 TP=1 | 22.9 | 40.8 ms | 93.2 | 146.2 | 1262 ms |
| W4A16 INT4 TP=1 | 48.3 | 18.5 ms | 138.9 | 169.5 | 1269 ms |
| W4A16 INT4 TP=2 | **69.1** | **11.0 ms** | **211.8** | **268.7** | **1088 ms** |

Speedups (FP16 TP=1 -> INT4 TP=2):

- Concurrency 1 throughput: **3.02x** (22.9 -> 69.1 tok/s); TPOT **40.8 ms -> 11.0 ms**.
- Concurrency 8 throughput: **2.27x**.
- Concurrency 32 throughput: **1.84x**.

Stage timings confirm where time went (single T4 FP16 vs dual T4 INT4):

| Stage (p50) | FP16 TP=1 | INT4 TP=2 |
|---|---:|---:|
| `process_engine_step` | 41.57 ms | 11.11 ms |
| `wait_gpu_output` | 38.29 ms | 10.00 ms |
| `schedule()` | 0.19 ms | 0.20 ms |

## Exact-token comparison vs FP16

Compared per request (`return_token_ids` SSE deltas concatenated per request)
against FP16 on identical prompts at temperature=0:

- INT4 TP=1 vs FP16: `6/32` exact at c=1, `11/64` exact at c=32.
- INT4 TP=2 vs FP16: `6/32` exact at c=1, `8-11/64` exact at c=32.
- **Non-exact does not by itself mean wrong answers**: semantic review of the
  8 shared-prefix questions showed all 8 answers remained factually correct and
  concise, in several cases cleaner than FP16's tail continuation.

## Strict capability check: small-model INT4 DOES regress arithmetic/reasoning

Because non-exact tokens can hide real capability loss, we ran a separate
26-item strict grader (10 integer arithmetic, 8 reasoning, 4 JSON extraction,
4 Python functions tested via AST + assertions, temperature=0, `enforce-eager`
to isolate numerical kernels from compile-cache effects).

| Model | Math | Reasoning | JSON | Code | Total | Delta vs FP16 |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 7/10 | 6/8 | 4/4 | 4/4 | **21/26 (80.77%)** | baseline |
| INT4 W4A16 TP=1 | 6/10 | 4/8 | 4/4 | 4/4 | **18/26 (69.23%)** | **-11.54 pp** |
| INT4 W4A16 TP=2 | 6/10 | 4/8 | 4/4 | 4/4 | **18/26 (69.23%)** | **-11.54 pp** |

Inspected failure outputs confirm genuine wrong numbers, not parser artifacts:
on items FP16 got right, INT4 answered `5` for `315 % 7` (expected `0`), `10` for
the apple-count problem (expected `16`), `16` for the 5th serial number (expected
`22`), and `100` for the worker-rate problem (expected `20`). Identical INT4
scores on TP=1 and TP=2 confirm this is weight quantization error, not TP noise.

## Decision

- **INT4 W4A16 on Qwen3-4B is a throughput win and a capability regression** on
  small-model arithmetic/reasoning. It is NOT recorded as an accepted
  `optimization-results.md` item.
- Reversal / follow-up condition: revisit W4A16 only with a calibrated QAT/AWQ
  recipe or a larger model whose baseline arithmetic accuracy is robust, and
  gate promotion on a held-out capability suite regression limit (e.g., <= 1 pp).
- For throughput on bandwidth-bound GPUs without accuracy loss, test
  **lossless speculative decoding** (draft model verified by target logits) next.

Raw JSON evidence is in `benchmarks/results/2026-12-23-kaggle-t4-fp16-int4/`.
