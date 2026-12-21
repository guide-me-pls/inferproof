# MLX prefix cache on a long shared context: conditional result

This experiment produced a large TTFT reduction but failed the project's exact
output gate, so the optimization is not accepted for exact mode.

## Workload

`workloads/mlx-long-prefix-cache.json` uses one top-level document of roughly
500 tokens and three different questions. After rendering, requests contain
514-516 prompt tokens.

## Change

- Reference: no prefix cache.
- Candidate: prefix cache with 32 cached suffix tokens recomputed.

## Results

| Run | Throughput | TTFT p50 | Prefix hits |
| --- | ---: | ---: | --- |
| baseline 1 | 207.63 tok/s | 33.21 ms | `[0, 0, 0]` |
| baseline 2 | 209.73 tok/s | 32.92 ms | `[0, 0, 0]` |
| candidate 1 | 237.31 tok/s | 17.57 ms | `[0, 457, 457]` |
| candidate 2 | 245.64 tok/s | 16.82 ms | `[0, 457, 457]` |

Median comparison:

- throughput: `208.68 -> 241.47 tok/s`, about `+15.71%`;
- TTFT p50: `33.07 -> 17.20 ms`, about `-48.0%`;
- candidate runs were deterministic with respect to each other;
- only `2/3` requests matched the uncached reference token ids exactly.
- token agreement was `45/48`, or `93.75%`.

The third request diverged at output token 13. Increasing suffix recomputation
to 64, 128, or 256 tokens still produced `2/3` exact matches.

## Task-quality check

The deterministic suite `quality/long-prefix-quality.json` checks required
answer concepts, answer length, and absence of error text. Both the uncached
baseline and the prefix-cache candidate pass `3/3` cases.

This supports the interpretation that the divergence changed the final wording
rather than the core answer. It does not change the exact-output decision.
The combined report classifies this candidate as `quality_compatible`, not
`accepted_exact`.

## Decision

Do not enable this long-prefix configuration under the exact-output policy. The
result demonstrates a potentially valuable approximate optimization, but the
project cannot call it an accepted speedup without a quality gate that measures
the output change.

## Reversal condition

Revisit if an independent task-quality evaluator shows that the changed output
is acceptable, or if a new cache-alignment method recovers exact token ids while
retaining a meaningful TTFT reduction.

## Limits

- Two runs per side and one long document.
- Exact token equality is stronger than task-level quality and may reject a
  practically useful optimization.
- The measured memory difference was not material on this 24 GB device.
