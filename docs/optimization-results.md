# Optimization results

Only optimizations that passed the project's correctness gate are listed here.
Rejected experiments remain in the benchmark notes and result files.

## 2026-12-22: Persistent batch construction

Claim: on 128 requests over 512 continuous-batching steps, replacing per-step
candidate dictionaries, sorting and request-id lookups with a stable order and
persistent arrays reduced `batch_build` p50 from 8.727 ms to 2.221 ms (3.93x,
74.55% lower) and p95 from 8.819 ms to 2.252 ms. All 512 scheduled steps,
request order and prefill/decode token counts were identical.

The four-run baseline noise required a 4.90% gain; the candidate cleared it
and the unchanged-run negative control remained `unchanged`. This is a host
scheduler-stage result, not an end-to-end model throughput claim.

Evidence:

- [Experiment note](../benchmarks/2026-12-22-batch-build-persistent.md)
- [Self-comparison](../benchmarks/stage-comparisons/batch-build-persistent.json)
- [Self-noise calibration](../benchmarks/stage-noise/batch_build.json)
- [Accepted self-baseline](../benchmarks/stage-baselines/batch_build.json)

Reversal: any plan divergence under dynamic arrivals, priorities,
cancellation, preemption or prefix-aware routing, or loss of the calibrated
host saving under the full engine loop.

## 2026-12-22: Fast block index against the trie baseline

Claim: on 16 cached sequences and 16 queries with 1,296-1,536-token shared
prefixes, a parent-linked block index using a two-64-bit native hash chain
reduced `prefix_cache_lookup` p50 from 30.750 us to 26.667 us (1.153x, 13.28%
lower) and p95 from 33.083 us to 29.750 us (10.07% lower) against the MLX-style
token-trie reference. All 144 sample ids and matched-prefix token artifacts
were identical.

The four-run trie self-noise required a 2.84% p50 gain. The candidate cleared
it. The BLAKE2b block candidate, measured against the same trie baseline, was
`+68.84%` p50 slower and remains rejected; the earlier linear-scan comparison
is preserved as a historical scope note, not the current upstream-relevant
claim.

Evidence:

- [Experiment note](../benchmarks/2026-12-22-prefix-cache-lookup-trie-fast-block.md)
- [Self-comparison](../benchmarks/stage-comparisons/prefix-cache-fast-block-vs-trie.json)
- [Rejected BLAKE2b control](../benchmarks/stage-comparisons/prefix-cache-blake2b-vs-trie.json)
- [Self-noise calibration](../benchmarks/stage-noise/prefix_cache_lookup.json)
- [Accepted self-baseline](../benchmarks/stage-baselines/prefix_cache_lookup.json)

Reversal: any matched-prefix mismatch, a verification fallback on the
representative workload, a regression under a larger cache/concurrency shape,
loss of the calibrated gain, or tail regression beyond the calibrated band.

This is a host lookup-stage result; it does not include KV materialization,
prefill kernels or end-to-end TTFT.

## 2026-12-22: Exact tokenization cache hit path

Claim: for repeated, byte-identical rendered prompts, a bounded cache keyed by
the exact prompt and a tokenizer-identity fingerprint reduced the
`tokenize_cache` stage p50 from 40.917 us to 0.375 us (109.11x, 99.08% lower)
and p95 from 160.375 us to 0.875 us (99.45% lower). All 54 sample ids and the
ordered token-id artifact matched the uncached reference exactly.

The four-run cache-disabled self-noise required a 51.72% p50 gain. The
candidate cleared it, while the unchanged-run negative control remained
`unchanged`. This is a steady-state exact-hit result: first-seen prompts,
evictions, changed prompts and tokenizer revision changes take the normal
tokenizer path. It does not yet claim an end-to-end TTFT improvement.

Evidence:

- [Experiment note](../benchmarks/2026-12-22-tokenize-cache.md)
- [Self-comparison](../benchmarks/stage-comparisons/tokenize-cache-exact.json)
- [Self-noise calibration](../benchmarks/stage-noise/tokenize_cache.json)
- [Accepted self-baseline](../benchmarks/stage-baselines/tokenize_cache.json)

Reversal: any token mismatch, non-deterministic tokenizer fingerprint, miss
overhead that negates the hit saving, insufficient hit rate, or a later
calibrated baseline run that falls inside the noise band.

## 2026-12-22: Native Qwen3 ChatML template rendering

Claim: at the `eval/kaggle_eval.py::_format_prompt` stage, a SHA-256-guarded
native Qwen3 ChatML path reduced p50 from 15.333 us to 2.208 us (6.94x,
85.60% lower) and p95 from 22.959 us to 2.667 us (88.38% lower). All 54
rendered-prompt samples produced the identical correctness artifact
`f96ce695...ad833d`.

The pre-optimization self-noise gate required at least a 16.27% p50 gain; the
candidate passed. This is a CPU stage-local result and does not yet claim a
fixed end-to-end TTFT improvement.

The renderer is now wired into the real MLX backend. Four paired real-model
runs produced 12/12 exact request matches and identical output token ids.
Their throughput deltas ranged from `+2.85%` to `+18.97%`, far wider than the
renderer-stage saving, so no end-to-end speedup is claimed from this wiring.

Evidence:

- [Experiment note](../benchmarks/2026-12-22-chat-template-native.md)
- [Real MLX wiring evidence](../benchmarks/2026-12-22-mlx-chat-renderer-wiring.md)
- [Self-comparison](../benchmarks/stage-comparisons/chat-template-native.json)
- [Accepted self-baseline](../benchmarks/stage-baselines/chat_template.json)

Reversal: any template digest mismatch, rendered-byte mismatch, unsupported
message/tool/thinking mode, loss of the calibrated p50 gain, or p95 regression
beyond the calibrated noise band.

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
