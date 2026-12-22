# Request-to-token lifecycle

This document defines the optimization map for a single LLM request from the
client payload to the final streamed token. The machine-readable stage catalog
is [`request-lifecycle.json`](request-lifecycle.json). The CLI can audit a
measured stage budget with `inferproof lifecycle-audit`.

The goal is **SLO-qualified goodput while the accelerator is genuinely busy**,
not a GPU utilization number with unbounded queue delay. A saturated GPU can
still be the wrong bottleneck if it is saturated with memory stalls while host
work leaves gaps between steps.

## Three clocks

Keep three timelines for every request:

1. **Client clock**: send, first byte, inter-token receipt, final byte.
2. **Engine clock**: admission, queue, scheduler, prefill, decode, detokenize.
3. **GPU clock**: kernel start/end, HBM traffic, collective time, idle gaps.

The first optimization target is the largest gap on the relevant critical path,
not the most familiar kernel.

Useful decompositions:

```text
TTFT = ingress + parse/auth + template + tokenize + admission + queue
     + prefix lookup + prefill + first sample + first detokenize + first write

ITL  = scheduler + decode kernels + collectives + sample
     + detokenize + stream write

goodput = tokens that meet TTFT/ITL/error SLOs per second
```

Host and GPU work can overlap. A sum of stage times is therefore a **stage
budget**, not automatically the critical path. The audit reports shares and
asks for the GPU timeline so the next action can distinguish host gaps from
accelerator work.

## Stage map

The catalog contains 32 stages in 13 layers:

| Layer | Stage | Primary metric | First optimization |
|---|---|---|---|
| client | `client_request_build` | client prep p95 | persistent connection and preassembled prompt |
| edge | `network_ingress` | RTT and proxy delay | nearest TLS termination, no proxy buffering |
| edge | `request_parse_auth` | handler CPU | fast parser and short-lived auth cache |
| cpu_input | `chat_template` | template CPU | precompiled template and cached system prefix |
| cpu_input | `tokenize` | prompt tokens/s | fast tokenizer and shared-prefix token cache |
| cpu_gpu_input | `multimodal_preprocess` | media decode time | GPU decode and duplicate-media cache |
| cpu_input | `admission_limit` | admission CPU | O(1) limits and credit-based admission |
| scheduler | `scheduler_queue` | queue p95 | continuous batching and length-aware priorities |
| scheduler | `routing_dispatch` | per-replica imbalance | least-outstanding-tokens and prefix-affinity routing |
| scheduler | `batch_build` | step host CPU | persistent batch metadata and graph bucket matching |
| kv_cache | `prefix_cache_lookup` | cached prompt tokens | block hashes/radix tree and prefix-aware routing |
| kv_cache | `kv_block_allocate` | allocator time | paged slab and block-size tuning |
| kv_cache | `kv_evict_offload` | evictions and copy stalls | hot-prefix retention and recompute-versus-copy choice |
| gpu_prefill | `prefill_embedding` | HBM bytes and launches | fused embedding/normalization |
| gpu_prefill | `prefill_qkv_projection` | GEMM TFLOPs | tensor-core kernels and fused QKV |
| gpu_prefill | `prefill_attention` | attention TFLOPs | FlashAttention/FlashInfer and chunked prefill |
| gpu_prefill | `prefill_mlp_moe_gdn` | kernel time | grouped GEMM, fused activation, measured GDN config |
| interconnect | `prefill_collectives` | collective time | NVLink and fused all-reduce |
| gpu_prefill | `prefill_lm_head` | vocabulary GEMM | vocabulary sharding and fused sampling |
| gpu_sampling | `first_token_sample` | sampling and sync | fused GPU sampling and greedy fast path |
| cpu_output | `first_token_detokenize` | CPU microseconds | incremental detokenizer off the scheduler thread |
| network_output | `first_token_stream` | flush latency | immediate unbuffered framed event |
| scheduler | `decode_step_schedule` | host step time | persistent batch and host/GPU overlap |
| gpu_decode | `decode_qkv_attention` | ITL, HBM BW | paged decode attention and graph-captured shapes |
| gpu_decode | `decode_mlp_moe_gdn` | kernel time | fused residual/norm/activation and persistent kernels |
| interconnect | `decode_collectives` | communication/ITL | NVLink, overlap, and narrower TP |
| gpu_sampling | `decode_lm_head_sample` | logits and sampling | fused LM head/sample and vocabulary sharding |
| cpu_output | `decode_detokenize` | CPU/token | bounded incremental decode worker |
| network_output | `decode_stream` | bytes/token and backlog | compact framing and bounded backpressure |
| runtime | `finish_cleanup` | cleanup latency | asynchronous block release and idempotent cancellation |
| runtime | `observability_overhead` | observer overhead | sampled traces and async ring-buffer export |
| client | `client_receive_render` | client ITL | incremental DOM/UI updates |

The JSON file contains the diagnostic and guardrail for every row. Read it as
the executable contract, not as a static diagram.

## Optimization order

### 1. Define the saturation target

Record a request mix, input/output distributions, concurrency, TTFT SLO, ITL
SLO, error target and context limit. Without these, “GPU full” has no meaning:
the scheduler can always increase latency by admitting more work.

Suggested initial acceptance metrics:

- `gpu_idle_gap_ms_per_s` measured from a GPU timeline, not just NVML
  utilization;
- queue-delay p95 as a fraction of the TTFT SLO slack;
- SLO-qualified tokens/second at the target concurrency;
- exact or declared-tolerance output correctness;
- stable memory headroom with no OOM retries.

### 2. Remove host and queue gaps before tuning kernels

If GPU busy ratio is below the target, optimize in this order:

1. queue delay and admission policy;
2. tokenizer and template CPU time;
3. batch metadata construction and Python/GIL overhead;
4. allocator/prefix-cache lock contention;
5. detokenizer and stream backpressure.

An optimized GEMM cannot recover a GPU that is idle waiting for the next batch.

### 3. Saturate device memory and batch size

When the GPU is busy but throughput is low:

- raise continuous-batch width until either HBM, tensor-core issue or the ITL
  SLO becomes binding;
- balance prefill and decode tokens instead of maximizing one in isolation;
- tune KV block size against prefix hit rate and attention-kernel efficiency;
- preserve a decode reserve so long prefill chunks do not starve active decode.

GPU memory is a throughput resource, but reserving zero headroom turns a burst
into OOM retries and tail-latency collapse.

### 4. Optimize prefill

For TTFT-sensitive traffic:

- reuse shared prefixes before recomputing them;
- use chunked prefill to avoid blocking decode;
- use tensor-core kernels with the measured head layout and shape buckets;
- fuse QKV, residual, norm and activation where the numerical gate passes;
- use tensor/expert-parallel collectives only when the communication share is
  below the compute benefit.

### 5. Optimize decode

Decode is usually bandwidth-bound. The highest-value checks are:

- decode batch size and KV-cache utilization;
- paged-attention/decode kernel selection;
- KV precision and GQA/MQA layout;
- CUDA graph coverage and launch count;
- LM-head/sampling fusion;
- collective overhead per token;
- speculative decoding only if verification preserves the output contract.

Do not claim a decode speedup from lower TTFT alone.

### 6. Optimize output delivery

Detokenization and SSE writes can cap observed ITL even when the GPU is fast.
Use an incremental detokenizer, framed token-id events, a dedicated output
worker and bounded queues. The scheduler thread must never block on a slow
client or a synchronous log flush.

## Fine-grained internal execution

The GPU stages should be split further for a real kernel audit:

- embedding/gather;
- QKV projection;
- attention prefill or decode;
- output projection;
- MLP or routed experts;
- GDN/linear-attention recurrent update;
- residual, norm, RoPE and activation fusions;
- all-reduce/all-to-all;
- LM head;
- logits filters and sampling;
- CUDA graph replay overhead.

For each kernel record: shape, dtype, batch, context length, time, HBM bytes,
achieved TFLOPs, launch count and overlap. A kernel is only “optimized” relative
to a roofline or a measured before/after with identical outputs.

## Audit command

Provide a measured stage budget:

```json
{
  "request_id": "req-123",
  "gpu_busy_ns": 70000000,
  "stage_ns": {
    "tokenize": 8000000,
    "scheduler_queue": 10000000,
    "prefill_attention": 20000000,
    "decode_qkv_attention": 20000000
  }
}
```

Run:

```bash
PYTHONPATH=src python3 -m inferproof lifecycle-audit \
  --timings workloads/lifecycle-smoke-timings.json \
  --out results/lifecycle-audit.json
```

The report ranks stages, computes the 80% Pareto set and flags whether the
measured budget is host/queue-limited or already accelerator-budgeted. The
included smoke file is synthetic and exists only to exercise the tool.

## The extreme-optimization loop

For each candidate optimization:

1. Fix the workload, model revision, tokenizer, output-length policy and SLO.
2. Capture client, engine and GPU timelines with a request id.
3. Find the top stages that cover at least 80% of the budget.
4. Change one stage or one explicit pipeline boundary.
5. Re-run the same workload; compare token ids or declared quality.
6. Report SLO-qualified goodput, queue delay and GPU idle gaps.
7. Revert if correctness, tail latency or memory headroom regresses.

“Every stage optimized separately” is not a proof of end-to-end speedup. The
acceptance condition is the end-to-end critical path at the declared SLO.

## Reversal conditions

Reject a stage optimization if it:

- changes exact token ids without a declared quality-compatible decision;
- reduces GPU idle gaps but worsens SLO-qualified goodput;
- increases p95 queue or ITL beyond the target;
- increases memory pressure until OOM retries or context truncation appear;
- moves work across a trust or tenant boundary;
- makes the result unreproducible because the command, config or revision is
  missing.
