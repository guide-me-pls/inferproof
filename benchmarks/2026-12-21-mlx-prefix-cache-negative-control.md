# MLX prefix cache: unique-prefix negative control

This experiment verifies that the prefix-cache gain is specific to shared
prefixes.

## Workload

`workloads/mlx-unique-prefix.json` contains three long requests with distinct
first tokens and no shared request prefix after the chat-template header.

## Change

- Reference: no prefix cache.
- Candidate: prefix cache with the validated 32-token suffix recomputation.

Both sides use the same model, chat template, warmup, concurrency, fixed output
length, and greedy sampling.

## Results

| Run | Throughput | TTFT p50 | Prefix hits |
| --- | ---: | ---: | --- |
| baseline 1 | 259.81 tok/s | 16.42 ms | `[0, 0, 0]` |
| baseline 2 | 276.12 tok/s | 16.16 ms | `[0, 0, 0]` |
| candidate 1 | 257.40 tok/s | 16.21 ms | `[0, 0, 0]` |
| candidate 2 | 273.54 tok/s | 16.41 ms | `[0, 0, 0]` |

Median comparison:

- throughput: `267.96 -> 265.47 tok/s`, about `-0.93%`;
- TTFT p50: `16.29 -> 16.31 ms`, effectively unchanged;
- both candidate runs matched all reference token ids exactly;
- no request reused a cached prompt token.

## Decision

This negative control supports the interpretation of the shared-prefix
experiment: the TTFT reduction comes from prefix reuse, not from enabling the
cache implementation in general.

## Reversal condition

Treat this control as failed if a uniquely prefixed request reports nonzero cache
hits, a substantial TTFT reduction, or a token mismatch.
