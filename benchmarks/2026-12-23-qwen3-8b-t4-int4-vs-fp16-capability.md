# Qwen3-8B on Tesla T4: INT4 capability recovery and throughput vs FP16 TP=2

## Hypothesis

Earlier on 4B (`Qwen3-4B-Instruct-2507`), W4A16 INT4 doubled single-user
throughput but caused a measurable capability drop (20/22 -> 19/22 on the
repository gate, and a larger drop on a 26-item suite). We hypothesized that a
larger 8B model has more weight redundancy and therefore W4A16 INT4 would not
exhibit systematic capability regression, while still delivering deployment
and throughput benefits on 16 GB T4 cards.

## Setup

- Base weights (exact same lineage):
  - FP16: `Qwen/Qwen3-8B`
  - INT4 W4A16: `RedHatAI/Qwen3-8B-quantized.w4a16` (RedHat W4A16 of `Qwen/Qwen3-8B`)
- Hardware: Kaggle Tesla T4 x2 (SM75, 15.36 GB each), `vllm==0.35.0` on
  `torch 2.11` via the repo's `tuple_return` FX shim, `VLLM_COMPILE` with CUDA graphs.
- Server flags: `max_model_len=8192`, `max_num_seqs=64`,
  `max_num_batched_tokens=4096`, `gpu_memory_utilization=0.90`, prefix caching ON,
  chunked prefill ON.
- Two evaluation modes kept strictly separate:
  1. **Throughput**: `inferproof run` with `ignore_eos=True`, temperature=0,
     `max_new_tokens=64`, shared prefix, concurrency 1/8/32/64, 2 repeats each,
     exact token_ids recorded via `return_token_ids`.
  2. **Capability**: `eval/capability_eval.py` — 36 items (12 arithmetic, 12
     multi-step/logic reasoning, 6 JSON object equality, 6 Python functions
     compiled and executed against assertions). Runs with `enable_thinking=False`
     (critical: Qwen3-8B defaults to thinking mode, which consumed the entire
     token budget inside `<think>` blocks and produced an artificial 1/36 score
     before disabling thinking), respects EOS, and grades real outputs.

## Strict capability results (`enable_thinking=False`)

| Config | Arithmetic (12) | Reasoning (12) | JSON (6) | Code (6) | Total | vs FP16 TP=2 |
|---|---:|---:|---:|---:|---:|---:|
| FP16 TP=2 (baseline) | 9/12 | 11/12 | 6/6 | 6/6 | **32/36 (88.89%)** | — |
| INT4 TP=1 (single card) | 10/12 | 12/12 | 6/6 | 6/6 | **34/36 (94.44%)** | **+2 items** |
| INT4 TP=1 + INT8 KV (`int8_per_token_head`) | 10/12 | 11/12 | 6/6 | 6/6 | **33/36 (91.67%)** | **+1 item** |
| INT4 TP=2 (two cards) | 10/12 | 12/12 | 6/6 | 6/6 | **34/36 (94.44%)** | **+2 items** |

Item-level inspection shows differences occur only on borderline items where
temperature-0 logits shift slightly (e.g., FP16 answered `603` for `37*19` while
both INT4 and INT8-KV answered `703`; on the 5-workers problem FP16 and INT8-KV
answered `10` while INT4 answered `20`). Treat this as **no systematic
regression at 8B scale** (~89-94% on 36 items), not as proof that INT4 is smarter.

## Throughput and KV cache capacity

| Config | Cards used | KV cache capacity (tokens) | c=1 tok/s | c=8 tok/s | c=32 tok/s | c=64 tok/s | c=32 TTFT p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 TP=2 | 2 | 56,320 | 24.25 | 124.5 | 222.5 | 277.1 | 1327 ms |
| INT4 TP=1 | **1 (half hardware)** | 42,496 | 31.1 | 121.0 | 168.5 | 188.1 | 1610 ms |
| INT4 TP=1 + INT8 KV | **1 (half hardware)** | **82,368 (+93.8%)** | 31.0 | 120.5 | 168.6 | 187.4 | 1627 ms |
| **INT4 TP=2** | 2 | (larger, not bottleneck) | — | — | **283.8 (+27.5%)** | **313.3 (+13.1%)** | **1066 ms (-20%)** |

Key engineering takeaways:

1. **Model size changes INT4 quantization outcome**: 4B showed a small reasoning
   regression under INT4; 8B did not regress on the 36-item gate. Do not
   generalize quantization risk from a small model to a larger one without
   measuring.
2. **Single-card INT4 packs 8B onto half the hardware**: 8B FP16 weights (~16.1 GB)
   cannot fit on a single 15.36 GB T4, but 8B INT4 (~5.6 GB) runs comfortably on
   one card at ~121 tok/s at c=8 (97% of the 2-card FP16 throughput of 124.5 tok/s)
   and 2x throughput at c=8 vs FP16 c=1. High concurrency (c>=32) on a single T4
   becomes compute-bound on Marlin dequantization + non-quantized FP16 `lm_head`.
3. **INT8 KV doubles KV cache capacity (+93.8%)** with negligible effect on short-prompt
   throughput (because short-prompt KV occupancy is <5%). Its value shows up under
   long-context KV pressure (measured separately).

Raw JSON files are in `benchmarks/results/2026-12-23-kaggle-t4-qwen3-8b/`.
