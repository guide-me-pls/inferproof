# batch_build: persistent scheduler state versus per-step dictionaries

Recorded 2026-12-22 on the local Apple Silicon host.

This is a host scheduler-stage result. It measures the work needed to build a
continuous-batching plan for each model step. It is not an end-to-end model
throughput claim.

## Code boundary

Reference:

```text
src/inferproof/batch_schedule.py::ReferenceBatchBuilder.run
  -> scan request objects
  -> allocate candidate dictionaries
  -> sort every step
  -> look up mutable state by request id
```

Candidate:

```text
src/inferproof/batch_schedule.py::PersistentBatchBuilder.run
  -> stable request order computed once
  -> persistent arrays for arrival, priority, progress and liveness
  -> direct index updates
```

Both implementations use the same scheduling policy: priority first, then
arrival step and request id, bounded by `max_num_seqs`, `max_batch_tokens` and
`prefill_chunk_tokens`. A plan records every scheduled request index and its
prefill/decode token count.

## Workload

- 128 requests;
- 512 model steps;
- arrivals within the first 64 steps;
- prompt lengths 64-1,087 tokens;
- output lengths 8-135 tokens;
- `max_batch_tokens=512`;
- `max_num_seqs=32`;
- `prefill_chunk_tokens=128`;
- 9 measured whole-trace samples per run;
- 3 warmup traces;
- Python 3.12.10 on `macOS-27.0.1-arm64`.

The workload digest includes the request arrivals, priorities, prompt/output
lengths, step count and batch limits, so a plan-changing input is rejected
rather than silently compared.

## Correctness

Both implementations produce the same normalized 512-step plan, including
request order and prefill/decode token counts. The artifact is identical:

```text
7ccae8de8edad0f35572921781c447bd362b17743d15e7f7338f1ed71e3361ea
```

All 9 sample ids and 4,608 scheduled-token units are identical.

## Performance

| Metric | Dictionary/sort baseline | Persistent builder | Change |
|---|---:|---:|---:|
| p50 per 512-step trace | 8.727 ms | 2.221 ms | -74.55%, 3.93x |
| p95 per 512-step trace | 8.819 ms | 2.252 ms | -74.47% |
| step throughput | 58.6 K steps/s | 230.7 K steps/s | +293.6% |
| plan artifact | reference | identical | pass |

Four baseline runs had 3.27% p50 noise and required a 4.90% gain. The
candidate clears that threshold. The unchanged-run negative control was
`unchanged` (`+1.46%` p50). The persistent builder is promoted to the
`batch_build` self-baseline.

## Scope and reversal

This result does not include:

- tokenization, prefix-cache lookup or KV allocation;
- Python/GIL contention from the model runner;
- GPU kernel execution or launch overhead;
- dynamic cancellation, swapping or backend-specific graph buckets.

Reject or disable the candidate if a scheduler with dynamic preemption,
priority changes, cancellation or prefix-aware routing changes the resulting
plan, or if the host saving disappears under the full engine loop.

## Evidence

- `benchmarks/stage-runs/2026-12-22-batch-build/baseline-1.json` through
  `baseline-4.json`
- `benchmarks/stage-runs/2026-12-22-batch-build/candidate-1.json` through
  `candidate-4.json`
- `benchmarks/stage-noise/batch_build.json`
- `benchmarks/stage-comparisons/batch-build-persistent.json`
- `benchmarks/stage-comparisons/batch-build-negative-control.json`
- `benchmarks/stage-baselines/batch_build.json`
