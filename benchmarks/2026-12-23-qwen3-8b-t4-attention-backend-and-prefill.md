# Attention backends on SM75 (Tesla T4) and the long-prompt prefill bottleneck

## Findings from full-link profiling

### 1. Why Qwen3-8B prefill TTFT degrades with long prompts on T4

Profiling pure prefill of a ~1.8k-token prompt on `RedHatAI/Qwen3-8B-quantized.w4a16` (T4, 36 layers)
with PyTorch Profiler (`ProfilerActivity.CPU + CUDA`):

| Kernel family | Share of GPU time | Total GPU time | Calls | Mean per call |
|---|---:|---:|---:|---:|
| `kernel_unified_attention` (`TRITON_ATTN`) | **70.2%** | **2494 ms** | 36 | **69.3 ms / layer** |
| Marlin W4A16 GEMM (`marlin_gemm`) | 27.5% | 976 ms | 144 | 6.8 ms / layer |
| Activation + norm + RoPE + KV cache write | ~1.5% | ~68 ms | — | <1 ms / layer |

Conclusion: **prefill slowness is dominated by `TRITON_ATTN`, not Marlin dequantization
and not CPU scheduling.** T4 (SM75) does not support FlashAttention 2/3 (`FLASH_ATTN`
rejected with `compute capability not supported`), so vLLM falls back to
`TRITON_ATTN` which packs GQA heads into tiny `BLOCK_Q` tiles designed primarily
for decode workloads.

### 2. Attention backend comparison on identical weights (Qwen/Qwen3-8B FP16, TP=2)

Both runs: `--max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096`
`--enable-prefix-caching`, isolated `VLLM_CACHE_ROOT`, same workload, temperature=0.

| Backend | c=1 tok/s (TPOT) | c=8 tok/s (TTFT p50) | c=32 tok/s (TPOT) | Capability (36 items) | Exact vs Triton |
|---|---:|---:|---:|---:|---:|
| `TRITON_ATTN` (default) | 24.2 (39.0 ms) | 119.9 (271 ms) | 204.7 (123 ms) | 32/36 | 64/64 (self) |
| `FLEX_ATTENTION` | 20.6 (46.5 ms) | 111.8 (349 ms) | **236.7 (-30 ms TPOT)** | **32/36** | 127/128 |

Trade-off: `FLEX_ATTENTION` wins at concurrency 32 (**+15.6% throughput**, TPOT
123 ms -> 93.6 ms, **32/36 capability identical**) but loses ~15% at low concurrency
(c=1 TPOT 39 -> 46.5 ms). Not a blanket improvement, so recorded in benchmark notes
rather than `optimization-results.md`.

Rejected other backends on T4:
- `FLASH_ATTN`: rejected (`compute capability not supported` on SM75).
- `TORCH_SDPA`: rejected by vLLM 0.35 config validation (`TORCH_SDPA is only supported for multi-modal encoder attention`).
- `int8_per_token_head` KV quantization: doubles KV capacity (42,496 -> 82,368 tokens,
  +93.8%), preserves capability score at the same level as INT4, and maintains short-prompt
  throughput, but KV capacity was not a binding constraint in short-prompt workloads.

## Harness improvements added in 0.3.28

- `--kv-cache-dtype` CLI flag on `eval.vllm_serve_bench`.
- `--fresh-compile-cache` flag isolates `VLLM_CACHE_ROOT` and sets `compilation_config.cache_dir`
  per run to prevent stale AOT graph artifacts from a previous model/shape from being
  deserialized (observed as `mat1 and mat2 shapes cannot be multiplied (1x32 and 4096x...)`).
- `fetch_engine_stats()` samples vLLM's Prometheus `/metrics` (KV cache usage, running/waiting
  requests, preemptions) after each run.
- `VLLMBackend` reuses thread-local HTTP keep-alive clients.

Raw JSON files: `benchmarks/results/2026-12-23-kaggle-t4-attn-backend/`.
