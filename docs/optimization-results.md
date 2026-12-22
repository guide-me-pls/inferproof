# Optimization results

Only optimizations that passed the project's correctness gate are listed here.
Rejected experiments remain in the benchmark notes and result files.

## 2026-12-22: vLLM prefix cache for Qwen3.8-27B INT4 on T4 x2

Claim: on `RedHatAI/Qwen3.8-27B-INT4` with TP=2, six requests
sharing a 1,045-token prefix reported a median of 832 cached prompt tokens.
Median TTFT after the first request fell from 4.1803 s to 1.0922 s (3.83x,
73.9% lower), and all six output token-id sequences matched the no-cache run
exactly. Median end-to-end latency fell from 6.7234 s to 3.7624 s.

This is a prefill/prefix-reuse result. Decode TPOT was 0.1702 s without cache
and 0.1772 s with cache, so no decode-speed improvement is claimed.

Evidence:

- [Capability and speed note](../benchmarks/2026-12-22-qwen3.8-27b-int4-capability-speed.md)
- [Raw result](../benchmarks/results/2026-12-22-kaggle-t4-27b-prefix/prefix-cache-qwen3.8-27b-int4.json)

Reversal: reject if any output token ids diverge, if a repeat loses the TTFT
reduction, or if prefix-cache memory pressure removes required context headroom.

## 2026-12-21: vLLM prefix cache on a Kaggle T4

Claim: on a Tesla T4 running vLLM 0.35 with `Qwen3-4B-Instruct-2507` in FP16,
enabling prefix caching for six requests that share a 1,540-token prefix reduced
median TTFT after the first request from 1.4746 s to 0.1137 s (12.97×), while
all six requests matched the no-cache reference token ids exactly and produced
the same 32 output tokens. Cache-hit requests report 1,536 cached prompt tokens.
A second independent run reproduced the result at 1.4791 s → 0.1126 s (13.13×)
with 6/6 exact matches.

Evidence:

- [Experiment note](../benchmarks/2026-12-21-kaggle-t4-vllm-prefix-cache.md)
- [Raw result](../benchmarks/results/2026-12-21-kaggle-t4/prefix-cache-qwen3-4b.json)
- [Repeat result](../benchmarks/results/2026-12-21-kaggle-t4/prefix-cache-qwen3-4b-rep2.json)

Reversal: less than 2× TTFT reduction on a repeat, any token-id divergence, or
insufficient KV-cache headroom after enabling the cache.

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
