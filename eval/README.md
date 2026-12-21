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
