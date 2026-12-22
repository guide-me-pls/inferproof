# Tokenization architecture experiments: two rejected candidates

Recorded 2026-12-22 on the local Apple Silicon host.

Two tokenization changes were measured against their own baselines. Both
preserved token ids exactly, and both were rejected on performance.

## Batched Rust tokenization

Workload: six fixed prompts encoded as one batch, batch size six, nine repeats.

- reference: sequential calls to `_tokenize_prompt`;
- candidate: `backend_tokenizer.encode_batch`;
- correctness artifact: identical
  `650e6b6bac7fc6053dfa31e9523f7c7cc4a7aa81beb005294d2ab23bdec678fc`;
- sequential self-noise: 2.54% p50;
- candidate p50: **+13.20% slower**;
- decision: `regressed`.

The Rust batch API does not provide parallel speedup for this six-prompt
workload in Tokenizers 0.23.3; Python and thread scheduling overhead dominates.

## Direct single-request backend encode

Workload: 300 samples from six prompts, 50 measured repetitions per task.

- reference: tokenizer `__call__`;
- candidate: `backend_tokenizer.encode(..., add_special_tokens=False).ids`;
- correctness artifact: identical;
- reference self-noise: 9.65% p50;
- candidate p50: **10.61% faster**;
- candidate p95: 1.16% slower;
- calibrated minimum gain: 14.48%;
- decision: `unchanged`.

The backend path is directionally faster, but the evidence is not strong enough
to clear the self-noise gate. It remains a probe mode, not an accepted
production path.

## Decision

The production tokenizer call path stays unchanged for now. A future candidate
must either reduce measurement variance with a paired/interleaved design or
produce a larger architectural gain, such as exact shared-prefix token reuse.

## Evidence

- `benchmarks/stage-noise/tokenize-batch.json`
- `benchmarks/stage-comparisons/tokenize-batch-rejected.json`
- `benchmarks/stage-noise/tokenize-call-50.json`
- `benchmarks/stage-comparisons/tokenize-backend-within-noise.json`
