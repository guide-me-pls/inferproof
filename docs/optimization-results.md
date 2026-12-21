# Optimization results

Only optimizations that passed the project's correctness gate are listed here.
Rejected experiments remain in the benchmark notes and result files.

## 2026-12-21: MLX prefix cache with suffix recomputation

Claim: on a shared-prefix Apple Silicon workload, MLX LRU prefix caching with a
32-token suffix recomputation improved median output throughput by about 5.02%
and reduced median TTFT p50 by about 18.06%, while all four candidate runs
matched all reference token ids exactly.

Evidence:

- [Experiment note](../benchmarks/2026-12-21-mlx-prefix-cache.md)
- [Raw results](../benchmarks/results/)

Reversal: any token mismatch on a representative workload, no repeated TTFT
benefit, or unacceptable prompt-cache memory pressure.
