# vLLM 0.35 `vllm serve` on Kaggle T4 with pre-installed torch 2.11

## Summary

Kaggle's pinned GPU image ships `torch 2.11.0+cu130`. Installing
`vllm==0.35.0` with `--no-deps` lets `import vllm` succeed, but `vllm serve`
crashes during `determine_available_memory()` -> `profile_run()` -> `torch.compile`
AOT compilation:

```text
TypeError: split_module() got an unexpected keyword argument 'tuple_return'
  File ".../vllm/compilation/backends.py", line 584, in split_graph
    split_gm = torch.fx.passes.split_module.split_module(..., tuple_return=True)
```

Two apparent workarounds were tested on real Tesla T4 hardware and **both are
wrong for production throughput**:

1. `--enforce-eager`: disables both compilation and CUDA graphs. Measured
   TPOT ~41 ms and TTFT p50 ~1045 ms.
2. `--compilation-config '{"mode":1,"cudagraph_mode":"FULL_DECODE_ONLY"}'`
   (`STOCK_TORCH_COMPILE`): avoids `split_graph`, but vLLM 0.35 explicitly logs
   `CUDA graphs are not supported with stock torch.compile. Overriding
   cudagraph_mode FULL_DECODE_ONLY to NONE.` Decode then falls back to eager
   kernel launches. Measured c=1 throughput 13.68 tok/s, c=8 throughput
   25.0 tok/s, TTFT p50 3983 ms at c=8.

## Root cause of `tuple_return`

vLLM 0.35 calls `split_module(..., tuple_return=True)`. PyTorch 2.14's
`split_module` supports `tuple_return`: a single-output subgraph returns
`(value,)` instead of `value`, and the parent graph unpacks it with
`operator.getitem(submod_call, 0)`. PyTorch 2.11's `split_module` lacks this
keyword.

## Fix in this repo: FX-level compatibility shim

`eval/torch_compat/sitecustomize.py` is placed on `PYTHONPATH` only for the
benchmark server process. It intercepts `split_module`:

- delegates directly to upstream `split_module` when `tuple_return` is
  natively supported (PyTorch >= 2.14) or `tuple_return=False`;
- when `tuple_return=True` on PyTorch 2.11, runs upstream `split_module`
  unchanged first, then rewrites each single-output `GraphModule` output
  to `(out,)` and inserts a parent `getitem(node, 0)` node for its users;
- leaves already-tuple subgraph outputs untouched;
- sets `VLLM_CACHE_ROOT` to a dedicated `tuple-return-shim` subdirectory so
  AOT-serialized graphs produced under the shim never collide with AOT caches
  compiled without the shim (vLLM's AOT cache key hashes `backends.py`, not
  external monkeypatches of `torch.fx.passes.split_module`).

`eval/vllm_serve_bench.py` adds `eval/torch_compat` to the child server
`PYTHONPATH` automatically and leaves `--compilation-config` unset by default,
so vLLM 0.35 runs its native default `VLLM_COMPILE` (mode 3) with
`FULL_AND_PIECEWISE` CUDA graphs.

## Measured before/after (Qwen3-4B-Instruct-2507, float16, Tesla T4, prefix caching ON)

Same prompts, same max_tokens=32, `--enable-prefix-caching --enable-chunked-prefill`:

| Mode | CUDA graph | Startup ready | c=1 tok/s | c=1 TTFT p50 | c=8 tok/s | c=8 TTFT p50 | c=16 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| mode=1 stock compile | NONE (overridden by vLLM) | ~270 s | 13.68 | 1045 ms | 25.05 | 3983 ms | 25.0* |
| shim + native VLLM_COMPILE | PIECEWISE + FULL captured | 61.1 s engine init | **23.0** | **104 ms** | **91.5** | **443 ms** | **118.4** |

*The 25.0 tok/s c=16 number in the early run used only 16 requests per cell, so
c=16 and c=32 saturated at 16 active requests. Later matrices use at least
32 requests for every concurrency level.

Improvement from fixing deployment mode (CUDA graphs on vs off):

- TTFT p50 at concurrency 1: `1045.2 ms -> 103.6 ms` (**10.1x lower**)
- Throughput at concurrency 4: `22.0 -> 62.9 tok/s` (**2.86x higher**)
- Throughput at concurrency 8: `25.0 -> 91.5 tok/s` (**3.66x higher**)

Engine init with warm compile cache once populated drops further; the first
cold run spent `25.30 s` in `torch.compile` and `4 s` capturing CUDA graphs.

## Full request-to-token pipeline breakdown (CPU side)

Measured with `eval/vllm_scheduler_probe.py` inside `EngineCoreProc` over
6112 engine steps (concurrency 1..64 mixed) on FP16 T4:

| Stage | Share of engine-step wall time | p50 | Notes |
|---|---:|---:|---|
| `wait_gpu_output` (waiting for GPU + sampler) | 90.8% | 38.29 ms | dominated by weight-memory bandwidth |
| `execute_model_submit` (RPC dispatch) | 5.8% | 1.74 ms | host-to-worker dispatch |
| `sample_tokens_submit` (sampler RPC dispatch) | 2.0% | 1.01 ms | host-to-worker dispatch |
| `schedule()` | **0.55%** | **0.19 ms** | not the bottleneck on single T4 |
| `update_from_output()` | **0.21%** | **0.07 ms** | not the bottleneck |
| `KVCacheManager.allocate_slots` | 0.14% | 0.02 ms | not the bottleneck |

FP16 Qwen3-4B has ~7.7 GB of weights. T4 peak memory bandwidth is 320 GB/s
(measured cuBLAS FP16 effective bandwidth ~235-246 GB/s). Reading 7.7 GB per
token at 240 GB/s gives a theoretical floor of **~32 ms/token**, which explains
the measured single-request TPOT of **40.5 ms**. This motivates testing W4A16
INT4 weight quantization to shrink weight bytes per token.

## Raw evidence

Raw summaries are stored in `benchmarks/results/2026-12-23-kaggle-t4-fp16-int4/`.
