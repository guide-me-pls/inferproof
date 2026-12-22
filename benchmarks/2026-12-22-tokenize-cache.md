# Exact tokenization cache: hit-path architecture result

Recorded 2026-12-22 on the local Apple Silicon host.

This experiment measures the tokenization stage only. It does not claim an
end-to-end TTFT change, and it does not claim a benefit for first-seen prompts.
The workload is repeated identical rendered prompts, which is the workload
where an exact prompt cache can remove tokenizer work.

## Code boundary

```text
benchmarks/stage-runs/.../baseline-*.json
  -> eval/stage_probe.py::_tokenize_cached
     -> eval/stage_probe.py::_tokenize_prompt
        -> transformers.PreTrainedTokenizerBase.__call__

benchmarks/stage-runs/.../candidate-*.json
  -> eval/stage_probe.py::_tokenize_cached
     -> src/inferproof/tokenize_cache.py::ExactTokenizationCache.get_or_compute
        -> eval/stage_probe.py::_tokenize_prompt
           -> transformers.PreTrainedTokenizerBase.__call__   # miss only
```

The cache key is the exact rendered prompt string. Each cache instance is
namespaced by `tokenizer_fingerprint`, which hashes the model identity and the
serialized backend tokenizer (normalizer, pre-tokenizer, vocabulary,
post-processor, decoder and added-token table). There is no lossy prompt hash:
different prompt strings cannot alias each other. The cache is a bounded,
thread-safe LRU and stores immutable token-id tuples.

The disabled path calls the tokenizer every time. The enabled path performs
the same call only on a miss; a hit returns the previously computed token ids.

## Workload

- model/tokenizer: `Qwen/Qwen3-0.6B`;
- fixed six-task prompt file;
- 9 measured samples per task, 54 samples total;
- 3 warmups per task;
- exact rendered prompt bytes from the optimized ChatML renderer;
- `tokenize_cache` workload digest
  `ed0c688d223af829c7bb4bab2ae103224fd6e29c879e74f21ec813e0c893b049`;
- Transformers 5.22.0 / Tokenizers 0.23.3;
- Python 3.12.10 on `macOS-27.0.1-arm64`.

The candidate recorded 6 cache entries, 6 misses and 66 hits across warmup and
measurement. The extra hits are the three warmup passes plus the measured
repeats; no measured sample called the tokenizer after the six entries were
populated.

## Correctness

Both sides hash the ordered token-id lists for all six tasks. The artifact is
identical:

```text
650e6b6bac7fc6053dfa31e9523f7c7cc4a7aa81beb005294d2ab23bdec678fc
```

All 54 sample ids are identical. The candidate passes the same artifact and
invariant gate as the uncached reference.

## Performance

Reference and candidate were each run four times with unchanged code. The
reported comparison uses the first reference run and the first candidate run.

| Metric | No cache | Exact cache | Change |
|---|---:|---:|---:|
| p50 | 40.917 us | 0.375 us | -99.08%, 109.11x |
| p95 | 160.375 us | 0.875 us | -99.45% |
| tokenizer-stage throughput | 0.892 M tokens/s | 118.450 M tokens/s | +13,186% |
| correctness artifact | reference | identical | pass |

The reference self-noise across four runs was 34.48% p50 and 52.90% p95,
requiring a 51.72% p50 gain. The candidate's 99.08% gain clears that gate. The
four candidate runs had p50 values `0.375, 0.375, 0.375, 0.417 us`, while the
reference p50 values were `40.917, 38.916, 52.333, 42.292 us`.

The comparison therefore promotes the cached candidate to the new
`tokenize_cache` self-baseline. The negative control compared two unchanged
uncached runs and remained `unchanged` under the same calibration.

## Scope and reversal

This is a **steady-state exact-hit** result. A first occurrence, a prompt with
one changed byte, a different tokenizer revision, a different tokenizer
serialization, or a cache eviction takes the normal tokenizer path. The cache
does not replace shared-prefix KV reuse and does not by itself make GPU decode
faster.

Reject or disable the cache if:

- any token-id list differs from the uncached reference;
- the tokenizer identity cannot be computed deterministically;
- miss-path overhead on a representative unique-prompt workload approaches or
  exceeds the saved tokenizer time;
- the hit rate does not justify the bounded memory footprint;
- a later baseline run falls inside the calibrated noise band.

## Evidence

- `benchmarks/stage-runs/2026-12-22-tokenize-cache/baseline-1.json` through
  `baseline-4.json`
- `benchmarks/stage-runs/2026-12-22-tokenize-cache/candidate-1.json` through
  `candidate-4.json`
- `benchmarks/stage-noise/tokenize_cache.json`
- `benchmarks/stage-comparisons/tokenize-cache-exact.json`
- `benchmarks/stage-comparisons/tokenize-cache-negative-control.json`
- `benchmarks/stage-baselines/tokenize_cache.json`
