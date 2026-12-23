# Negative result: draft-model speculative decoding on Tesla T4

## Hypothesis

On a bandwidth-bound single T4 where FP16 Qwen3-4B decode takes ~40 ms/token
(weight-bandwidth floor ~32 ms/token), a small draft model (`Qwen/Qwen3-0.6B`,
~1 GB weights) could propose tokens cheaply and let the 4B target verify them
in parallel, increasing single-user tokens/s without retraining.

## Setup

- Target: `Qwen/Qwen3-4B-Instruct-2507` (float16, `max_model_len=2048`, prefix caching ON)
- Draft: `Qwen/Qwen3-0.6B`, `method="draft_model"`, `num_speculative_tokens=3`
- `vllm serve` with `VLLM_COMPILE` via the torch 2.11 FX shim; 2 repeats per level
- Greedy decoding (`temperature=0`), `ignore_eos=True`, `max_new_tokens=32`
- Exactness compared request-by-request via `return_token_ids` against the
  target-only FP16 baseline on identical prompts.

## Measured results

| Concurrency | FP16 target-only tok/s | Speculative (draft 0.5B, k=3) tok/s | Delta | Exact token matches vs target-only |
|---|---:|---:|---:|---:|
| 1 | 23.2 | 24.3 | **+5%** (TTFT p50: 103 ms -> 154 ms, **slower**) | 30/32 |
| 8 | 93.3 | 72.1 | **-22.7%** | 30-31/32 |
| 32 | 145.3 | 100.6 | **-30.7%** | 58-59/64 |

Native InferProof quality suite (`quality/capability-gate.json`): baseline
11/22 (with `ignore_eos=True`, an evaluation-mode artifact; corrected native
`--respect-eos` scoring is recorded in the follow-up same-weight study), speculative
10/22.

## Why it regressed

1. **Compute overhead beats saved bandwidth on T4**: SM75 has relatively weak
   tensor-core throughput compared with bandwidth. Running a 0.5B draft model
   plus verifying a `(batch * (1 + k))` shaped matrix on the 4B target increases
   FLOPs per step more than it reduces per-token weight-read stalls, especially
   once concurrency >= 8 saturates the GPU.
2. **Greedy outputs were NOT bit-identical to baseline**: 30/32 at c=1 and
   58/64 at c=32. Speculative verification changes the target forward batch
   shape (from `1` to `1 + accepted_draft_tokens`), which alters GEMM reduction
   order in FP16 and can flip tokens whose top-2 logits are nearly tied.
   "Theoretically lossless speculative decoding" is not a substitute for
   measured `token_ids` comparison on a given kernel build.

## Decision

Rejected (`negative` result; not added to `docs/optimization-results.md`).

Reversal condition: retest on hardware with much higher compute-to-bandwidth
ratio (e.g., H100/H200/B200 where draft and verification compute are cheap
relative to HBM bandwidth) or with `ngram` prompt-lookup drafting when prompts
contain long repeated spans and acceptance rate can exceed 70% at concurrency <= 4.
