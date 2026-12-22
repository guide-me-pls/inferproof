# prefix_cache_lookup: trie baseline versus fast-block

Recorded 2026-12-22 on the local Apple Silicon host.

This note supersedes the earlier comparison against a linear scanner. The
linear comparison remains useful as a first implementation baseline, but it is
not the baseline used by the relevant upstream MLX code. `mlx-lm` uses a token
trie-like prompt cache search, so the trie is the stricter reference for this
stage.

## Code boundary

Reference (`prefix_index_impl=trie`):

```text
eval/stage_probe.py::_measure_prefix_stage
  -> src/inferproof/prefix_index.py::TriePrefixIndex.lookup
```

Candidate (`prefix_index_impl=fast-block`):

```text
eval/stage_probe.py::_measure_prefix_stage
  -> src/inferproof/prefix_index.py::FastBlockPrefixIndex.lookup
     -> a two-64-bit parent-content hash chain
     -> exact matched-prefix verification before returning a hit
```

The candidate uses Python's native hash for the hot path. It keeps the exact
token blocks in the index, verifies the returned matched prefix against the
stored sequence, and falls back to the linear reference if the verification
ever fails. Thus a hash collision changes which implementation completes the
lookup, not the token-prefix result.

The cryptographic BLAKE2b block candidate is retained as a negative result. Its
stronger digest was slower than the trie at this block size.

## Workload

- model/tokenizer: `Qwen/Qwen3-0.6B`;
- 16 cached sequences and 16 query sequences;
- each sequence uses a 1,296-1,536-token shared prefix, followed by a unique
  suffix;
- block size: 16 tokens;
- 9 measured repetitions per query, 144 samples total;
- 3 warmups;
- `prefix_cache_lookup` workload digest
  `083f994e67535fac531e5b8dfe4c1e9d184b5537fd6978322d6f0e0c280925e9`;
- Python 3.12.10 on `macOS-27.0.1-arm64`.

## Correctness

The trie and fast-block reference artifacts are identical:

```text
337f5f2fba9bea3bc63b208e0aa704ea298bbd6373c1d4c604b35886f916e226
```

All 144 sample ids and matched-token units are identical. The comparison passes
the exact artifact and invariant gate.

## Performance

| Metric | Trie baseline | Fast block | Change |
|---|---:|---:|---:|
| p50 | 30.750 us | 26.667 us | -13.28%, 1.153x |
| p95 | 33.083 us | 29.750 us | -10.07% |
| matched-token throughput | 45.831 M/s | 51.669 M/s | +12.74% |
| correctness artifact | reference | identical | pass |

Four trie runs varied by 1.90% p50 and 4.91% p95, requiring a 2.84% p50 gain.
The candidate clears the gate. The BLAKE2b block candidate uses the same
workload and code-path set but is `+68.84%` slower than the trie, so it is
rejected and is not promoted.

The four trie p50 values were `30.750, 30.750, 31.250, 31.333 us`; the four
fast-block p50 values were `26.667, 26.333, 26.667, 26.709 us`.

## Scope and reversal

This is a host lookup-stage result only. It does not include KV materialization,
prefill kernels or end-to-end TTFT. The gain is also workload-dependent: a
small number of short prefixes may be faster under the trie, and a larger or
more branchy cache may change the crossover.

Reject or disable the candidate if:

- any matched-prefix token or length differs from the trie reference;
- exact verification has to fall back on a representative workload;
- the block size or cache shape makes the hash-chain cost exceed the trie;
- a larger concurrency/cache test loses the calibrated gain;
- a later baseline run falls inside the calibrated noise band.

## Evidence

- `benchmarks/stage-runs/2026-12-22-prefix-cache-lookup-trie/baseline-1.json`
  through `baseline-4.json`
- `benchmarks/stage-runs/2026-12-22-prefix-cache-lookup-trie/candidate-1.json`
  through `candidate-4.json`
- `benchmarks/stage-runs/2026-12-22-prefix-cache-lookup-trie/blake2b-1.json`
  through `blake2b-2.json`
- `benchmarks/stage-noise/prefix_cache_lookup.json`
- `benchmarks/stage-comparisons/prefix-cache-fast-block-vs-trie.json`
- `benchmarks/stage-comparisons/prefix-cache-blake2b-vs-trie.json`
- `benchmarks/stage-baselines/prefix_cache_lookup.json`
