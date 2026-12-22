# prefix_cache_lookup: block parent-chain index

Recorded 2026-12-22 on the local Apple Silicon host.

> **Superseded measurement scope:** the result below compares against a linear
> scanner. The stricter trie baseline and the retained fast-block candidate are
> recorded in
> [`2026-12-22-prefix-cache-lookup-trie-fast-block.md`](2026-12-22-prefix-cache-lookup-trie-fast-block.md).
> The BLAKE2b block path is a negative result against that trie baseline.

This is a CPU lookup-stage result. It does not claim a GPU prefill or KV-copy
improvement. It measures the host work that decides how many cached prompt
tokens can be reused before prefill begins.

## Code boundary

Reference:

```text
eval/stage_probe.py::_measure_prefix_stage
  -> src/inferproof/prefix_index.py::LinearPrefixIndex.lookup
```

Candidate:

```text
eval/stage_probe.py::_measure_prefix_stage
  -> src/inferproof/prefix_index.py::BlockPrefixIndex.lookup
```

The reference scans cached sequences token by token and rounds the common
prefix down to the cache block size. The candidate builds a parent-linked
content index over fixed 16-token blocks. Each block key is a BLAKE2b digest of
the previous block key and the current token block. A query walks the same
parent chain and stops at the first block that is not in the index. Both
implementations return the same full-block prefix length; any artifact change
rejects the comparison.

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
- Transformers 5.22.0 / Tokenizers 0.23.3;
- Python 3.12.10 on `macOS-27.0.1-arm64`.

The query set is deliberately hard for the linear reference: no cached
sequence matches the query's full block limit, so the reference scans the
cached set rather than exiting on the first full match.

## Correctness

Both sides hash the query token ids and the matched prefix token ids for every
query. The artifact is identical:

```text
337f5f2fba9bea3bc63b208e0aa704ea298bbd6373c1d4c604b35886f916e226
```

All 144 sample ids and `units` (matched tokens) are identical. The comparison
therefore passes its exact artifact/invariant gate.

## Performance

Reference and candidate were each run four times with unchanged code. The
comparison uses the first reference run and first candidate run.

| Metric | Linear scan | Block index | Change |
|---|---:|---:|---:|
| p50 | 231.083 us | 52.750 us | -77.17%, 4.38x |
| p95 | 453.125 us | 57.833 us | -87.24% |
| matched-token throughput | 5.986 M/s | 26.787 M/s | +347.5% |
| correctness artifact | reference | identical | pass |

The four-run reference noise was 6.36% p50 and 0.52% p95, requiring a 9.54%
p50 gain. The candidate clears that gate. The unchanged-run negative control
was `unchanged` (`+4.92%` p50, `-0.51%` p95). The cached candidate is now the
`prefix_cache_lookup` self-baseline.

## Scope and reversal

This result is for exact block-aligned prefix lookup with a bounded cached set.
It does not include:

- tokenization or prompt rendering;
- the cost of materializing or copying KV blocks;
- GPU prefill;
- cache eviction, offload or cross-replica routing.

It reduces the host lookup decision before prefill, so an end-to-end TTFT gain
depends on how much of the request budget that lookup consumes.

Reject or disable the candidate if:

- any matched prefix token or matched length differs from the linear reference;
- the block digest implementation changes its canonical block boundaries;
- a larger cached set or higher query concurrency turns the digest/index cost
  into a regression;
- the host is already so fast that lookup is below the calibrated noise floor;
- a later baseline run loses the calibrated gain or regresses tail latency.

## Evidence

- `benchmarks/stage-runs/2026-12-22-prefix-cache-lookup/baseline-1.json`
  through `baseline-4.json`
- `benchmarks/stage-runs/2026-12-22-prefix-cache-lookup/candidate-1.json`
  through `candidate-4.json`
- `benchmarks/stage-noise/prefix_cache_lookup.json`
- `benchmarks/stage-comparisons/prefix-cache-block-index.json`
- `benchmarks/stage-comparisons/prefix-cache-negative-control.json`
- `benchmarks/stage-baselines/prefix_cache_lookup.json`
