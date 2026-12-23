# Negative result: FP16 scheduler-parameter tuning on a bandwidth-bound T4

Hypothesis: enabling explicit async scheduling (`--async-scheduling`) or raising
the chunked-prefill token budget (`max_num_batched_tokens` 2048 -> 8192) could
overlap host work with GPU decode and improve throughput at higher concurrency
without changing model weights.

Model: `Qwen/Qwen3-4B-Instruct-2507` (float16, CUDA graphs enabled via `VLLM_COMPILE` shim).
Workload: 2 repeats per level, `max_new_tokens=32`, `ignore_eos=True`, temperature=0.

| Config | c=1 tok/s | c=8 tok/s | c=32 tok/s | c=1 exact | c=32 exact |
|---|---:|---:|---:|---:|---:|
| Default (`b2048`) | 23.0 | 92.9 | 146.6 | 32/32 | self |
| `--async-scheduling` | 22.65 (-1.5%) | 93.4 (+0.5%) | 145.1 (-1.0%) | 32/32 | 58-60/64 |
| `max_num_batched_tokens=8192` | 22.6 (-1.7%) | 93.6 (+0.8%) | 145.6 (-0.7%) | 32/32 | 60-62/64 |

Why nothing improved: the stage probe measured `Scheduler.schedule()` at
0.19 ms p50 and `update_from_output()` at 0.07 ms p50 out of a ~41.6 ms engine
step (~0.76% combined). Hiding 0.5-2 ms of host submission behind a ~38 ms GPU
step cannot increase throughput when the GPU step itself is saturated by weight
memory bandwidth. Changing batch sizes also alters cuBLAS kernel selection and
floating-point reduction order, so non-baseline concurrency levels do not keep
bit-identical `token_ids`.

Decision: rejected as an optimization; vLLM's defaults (`b2048`) are already
well-tuned for this regime. Not listed in `docs/optimization-results.md`.
