# Optimization results

Only optimizations that passed the project's correctness gate are listed here.
Rejected experiments remain in the benchmark notes and result files.

## 2026-12-21: MLX prefix cache with suffix recomputation

Claim: on a shared-prefix Apple Silicon workload, MLX LRU prefix caching with a
32-token suffix recomputation reduced median TTFT p50 by about 14.9%, while all
four candidate runs matched all reference token ids exactly.

Aggregate throughput improved by about 2.75% at the median, but baseline and
candidate ranges overlap. Throughput improvement is not claimed.

Evidence:

- [Experiment note](../benchmarks/2026-12-21-mlx-prefix-cache.md)
- [Raw results](../benchmarks/results/)

Reversal: any token mismatch on a representative workload, no repeated TTFT
benefit, or unacceptable prompt-cache memory pressure.
