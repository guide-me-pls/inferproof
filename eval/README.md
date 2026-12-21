# Kaggle model evaluation

This directory is a small, reproducible evaluation matrix for the free
`kaggle-t4x2` notebook profile. It is intentionally narrower than InferProof's
full backend harness:

- it runs a small set of representative text tasks;
- it tolerates the Kaggle T4 environment and missing packages;
- it records TTFT, TPOT, output throughput, peak memory, and deterministic
  quality checks;
- it leaves the exact-token acceptance rules to the main InferProof commands.

## Recommended models

See [`model_matrix.json`](model_matrix.json):

| Tier | Model | Why |
|---|---|---|
| smoke | `Qwen/Qwen3-0.6B` | fastest way to validate the notebook |
| core | `Qwen/Qwen3-4B-Instruct-2507` | strong small dense model |
| core | `Qwen/Qwen3.5-4B` | newer Qwen release |
| quantization | `Qwen/Qwen3-8B-AWQ` | 4-bit memory/throughput experiment |

Do not use `Qwen3.8-27B` or `Qwen4-35B-A3B` on a 16 GB T4 as the first
experiment. They require a different hardware profile.

`Qwen3.5-4B` is multimodal: vLLM 0.35 completes a
90 s multimodal warmup and then stalls in vision-encoder profiling on a T4, so
the text-only models are the usable T4 targets. See
[`../benchmarks/2026-12-21-kaggle-t4-vllm-prefix-cache.md`](../benchmarks/2026-12-21-kaggle-t4-vllm-prefix-cache.md).

### Larger models and tensor parallelism

Kaggle's free GPU menu is T4 x2 (2 x 16 GB) or a single P100 (16 GB). vLLM only
uses one device unless tensor parallelism is requested, so `GPU T4 x2` can run
models that do not fit on one card:

```bash
# largest dense AWQ that fits one 16 GB T4 at 2k context
!python -m eval.kaggle_eval \
    --model qwen3-14b-awq \
    --engine vllm \
    --max-model-len 2048 \
    --out-dir /kaggle/working/results/qwen3-14b-awq

# 32B AWQ across both T4s over PCIe
!python -m eval.kaggle_eval \
    --model qwen3-32b-awq \
    --engine vllm \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --out-dir /kaggle/working/results/qwen3-32b-awq
```

FP4 is different: NVFP4 kernels require Blackwell (SM100/SM120). A T4 is SM75,
so an NVFP4 checkpoint cannot execute natively. Use AWQ/GPTQ 4-bit on T4, and
rent a Blackwell GPU when the exercise is specifically about FP4.

## Run from a Kaggle notebook

Enable **Phone verification** first. Kaggle disables GPU/TPU and Internet until
that is complete.

```bash
!nvidia-smi
!git clone https://github.com/guide-me-pls/inferproof.git
%cd inferproof
!python -m eval.kaggle_eval --list-models
!python -m eval.kaggle_eval \
    --model qwen3-4b-instruct-2507 \
    --engine vllm \
    --out-dir /kaggle/working/results
```

The first time, use the smoke model:

```bash
!python -m eval.kaggle_eval \
    --model qwen3-0.6b \
    --engine transformers \
    --out-dir /kaggle/working/results
```

Then compare the same tasks with vLLM and prefix caching:

```bash
!python -m eval.kaggle_eval \
    --model qwen3-4b-instruct-2507 \
    --engine vllm \
    --enable-prefix-caching \
    --out-dir /kaggle/working/results/prefix
```

## Prefix-cache experiment

The task matrix above has almost no shared prefix, so it cannot show what a
prefix cache is for. `prefix_eval.py` builds a long shared system document and
asks different questions about it, then runs the same six requests twice:
once with `enable_prefix_caching=False`, once with it enabled.

```bash
!python -m eval.prefix_eval \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --prefix-tokens 1536 \
    --max-new-tokens 32 \
    --out-dir /kaggle/working/results/prefix-cache
```

The run records, per request, TTFT, TPOT, end-to-end latency, output tokens,
`num_cached_tokens`, and device memory sampled through NVML. Correctness is an
exact token-id comparison against the no-cache run; a faster run with different
tokens is rejected as a regression, not reported as a win.

## Checking a vLLM upgrade

vLLM moves its timing hooks between releases. Before trusting a new release,
run the import-only probe and confirm the APIs the runner uses still exist:

```bash
!python -m eval.vllm_api_probe
```

InferProof times TTFT from the first `LLMEngine.step()` that returns a token,
not from vendor metrics; `RequestOutput.metrics` is `None` in vLLM 0.35.

## Output

Each run writes a JSON file containing:

- model, engine, dtype, and device;
- package versions;
- per-task text and token ids;
- TTFT, TPOT, total latency, output tokens, and peak memory when available;
- quality rule failures;
- aggregate medians and success count.

The script does not claim an optimization is accepted. Use the main
`inferproof compare` command with exact token ids or a declared quality suite
before making that claim.
