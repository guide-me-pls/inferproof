# Homologous Qwen3-4B on Tesla T4: speed vs capability for quantization and speculative decoding

All three configurations below run on the **same weight lineage**:
`Qwen/Qwen3-4B-Instruct-2507` (FP16) and
`RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16` (W4A16 INT4 of that same model),
plus speculative decoding of that FP16 target with `Qwen/Qwen3-0.6B` (`k=3`).

Hardware: Kaggle Tesla T4 (SM75, 15.6 GB), `vllm==0.35.0` with the repo's
`tuple_return` FX shim on `torch 2.11`, native `VLLM_COMPILE` (piecewise + full CUDA graphs).

## Two separate evaluation modes (never mix them)

1. **Throughput / latency**: `inferproof run` with `ignore_eos=True` (default) to
   force fixed 32-token outputs, temperature=0, shared system prefix, prefix caching ON.
   `exact` compares per-request `token_ids` returned via `return_token_ids` SSE.
2. **Capability**: the repository's native `workloads/capability-gate.json` +
   `quality/capability-gate.json` (22 items across integer math, multi-step
   reasoning, JSON extraction, and Python code), run with **`--respect-eos`**
   so generation stops at the model's EOS token instead of continuing into
   hallucinated multi-turn text.

> Lesson from this run: an earlier capability pass left `ignore_eos=True` enabled,
> which dropped the baseline score from 20/22 to 11/22 because the model appended
> synthetic `"Human:"` turns after its correct answer. Capability evals must always
> respect EOS; throughput evals should ignore EOS to fix output length.

## Results

| Config | Native quality (`--respect-eos`) | Quality delta vs FP16 | c=1 tok/s | c=1 TPOT | c=1 TTFT p50 | c=8 tok/s | c=32 tok/s | c=32 exact tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 baseline | **20/22 (90.9%)** | — | 22.8 | 41.6 ms | 104 ms | 92.3 | **144.3** | 64/64 (self) |
| + 0.5B draft speculative (`k=3`) | **20/22 (90.9%)** | **0 pp** (identical misses) | 24.2 | 37.7 ms | **154 ms (+48%)** | **71.8 (-22%)** | **101.3 (-30%)** | 59-61/64 |
| W4A16 INT4 | **19/22 (86.4%)** | **-4.5 pp** (1 extra item) | **47.3 (+108%)** | **19.0 ms** | **77 ms (-26%)** | **136.0 (+47%)** | **170.2 (+18%)** | 10-11/64 |

For completeness, W4A16 INT4 on **two T4s (`tensor_parallel_size=2`)** reached
**69.1 tok/s at c=1 (3.02x over FP16 TP=1)** and **268.7 tok/s at c=32 (+86%)**,
with c=1 TTFT p50 down to ~118 ms. INT4's two failures vs FP16 differ by exactly
one item (`reason-5`: `$50 - 6*$3` change). At temperature=0 on 22 items, a
single-item difference is a directional signal, not a statistically tight
benchmark score.

## Conclusions for deployment decisions

- **`accepted_exact` vs `quality_compatible`**: none of the quantization or
  speculative runs are `accepted_exact` against the FP16 baseline. Speculative
  decoding is *capability-equivalent on this suite* (`quality_compatible`) but
  non-exact in tokens because target verification runs at different batch shapes,
  altering FP16 reduction order for near-tied logits.
- **Speculative decoding on T4 is rejected on performance**: `quality` did not
  regress (20/22 vs 20/22), but throughput dropped 22-30% at concurrency 8-32 and
  TTFT worsened at concurrency 1.
- **INT4 W4A16 is a throughput/single-user latency win with a small measurable
  capability trade-off** on 4B models: 2.08x single-user throughput and 26% lower
  TTFT, at -4.5 pp on a 22-item suite (and -11.5 pp on a separate 26-item suite
  where cross-version base difference was not controlled). It must not be
  labeled "lossless"; ship it only when the workload's tolerance accepts it.

## Reproducible commands

```bash
# Baseline (FP16, native VLLM_COMPILE via shim; sitecustomize auto-applied by harness)
python -m eval.vllm_serve_bench \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --dtype float16 --max-model-len 2048 \
  --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --enable-prefix-caching --enable-chunked-prefill \
  --concurrency-levels 1 8 32 --requests-per-cell 64 \
  --max-new-tokens 32 --repeats 2 --label fp16 --out-dir results/fp16

# Native capability gate against a running vLLM server (respect EOS!)
python -m inferproof run --workload workloads/capability-gate.json \
  --backend vllm --base-url http://127.0.0.1:8000 --model "$MODEL" \
  --concurrency 8 --warmup-runs 0 --respect-eos --out results/cap-run.json
python -m inferproof quality --result results/cap-run.json \
  --suite quality/capability-gate.json
```

Raw JSON: `benchmarks/results/2026-12-23-kaggle-t4-fp16-int4/homologous-*.json`.
