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
| large-multimodal | `RedHatAI/Qwen3.8-27B-INT4` | 27B VLM with near-lossless W4A16; T4 x2 needs `--triton-force-first-config` on a cold vLLM 0.35 start |

Do not use `Qwen3.8-27B` or `Qwen4-35B-A3B` in BF16 on a 16 GB T4 as the
first experiment. The BF16 27B checkpoint is 55.6 GB, so it cannot fit even
across both 16 GB T4s. A 4-bit W4A16 checkpoint is required; the 27B section
below gives the exact memory arithmetic and the measured quality trade-off.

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

### Qwen3.8-27B without damaging model capability

The 27.8B checkpoint has three relevant weight sizes:

| Format | Weights | Fits T4 x2 (30.7 GB total)? |
|---|---:|---|
| BF16 | 55.6 GB | no |
| FP8 | 30.9 GB | no: weights alone exceed both cards, and T4 has no FP8 compute |
| W4A16 INT4 | 19.5 GB | yes, with TP=2 and the cold-start Triton workaround below |

There is therefore no bit-exact or FP8 deployment of the 27B model on free
T4s. The least damaging option is `RedHatAI/Qwen3.8-27B-INT4`, which quantizes
only transformer linear weights to INT4 and keeps activations, the vision
tower, `linear_attn.in_proj_a/b`, embeddings, `lm_head`, and the MTP head in
their original precision. Red Hat reports the following recovery against the
BF16 model (3 seeds; AIME 8 seeds):

| Benchmark | BF16 | INT4 | Recovery |
|---|---:|---:|---:|
| IFEval | 92.24% | 91.93% | 99.67% |
| MMLU-Pro | 84.46% | 83.45% | 98.81% |
| GSM8K Platinum | 95.75% | 96.77% | 101.07% |
| MATH-500 | 83.73% | 83.33% | 99.52% |
| GPQA Diamond | 89.23% | 87.88% | 98.49% |
| AIME 2025 | 95.42% | 94.17% | 98.69% |

That is a 98.5%-101.1% recovery on the published suite, not a claim that the
weights are identical.

#### T4 x2 initialization: Triton autotune, not a deadlock

InferProof 0.3.19 reported this path as an SM75 initialization deadlock based on
vLLM's `shm_broadcast` timeout. That attribution was wrong. Captured stacks
from both TP workers show each worker inside Triton `do_bench` while autotuning
`chunk_fwd_kernel_o` in vLLM's GDN prefill warmup. The parent process is only
waiting for those workers, so the broadcast warning is a symptom rather than the
fault.

vLLM 0.35 has a built-in escape hatch: set
`VLLM_TRITON_FORCE_FIRST_CONFIG=1` **before importing vLLM**. It skips the
autotune sweep and runs the first valid Triton config. The evaluation runner
now exposes this as `--triton-force-first-config` and records the effective
value in the result JSON. The measured T4 x2 command is:

```bash
python -m eval.kaggle_eval \
    --model qwen3.8-27b-int4 \
    --engine vllm \
    --tensor-parallel-size 2 \
    --skip-mm-profiling \
    --kv-cache-dtype float16 \
    --max-model-len 2048 \
    --enforce-eager \
    --triton-force-first-config \
    --out-dir results/qwen3.8-27b-int4
```

The force-first run completed engine initialization in 129.0 s, all six tasks,
and the same 5/6 quality checks. Relative to a default-autotune run with a warm
Triton disk cache, every output token id was identical. TTFT was 0.4430 s vs
0.4471 s and output throughput was 5.022 vs 5.083 tok/s; those differences are
measurement noise, not a speedup claim.

This is a deployability workaround, not a general performance recommendation.
It deliberately gives up autotuning and should be enabled only when a cold
hybrid-model start is stuck in this GDN sweep. The cold default-autotune run did
not reach engine-ready after six minutes, while the force-first run did; the
baseline's 114.8 s load measurement was taken only after the Triton cache was
warm, so it must not be presented as a cold-start comparison. Raw evidence is in
[`../benchmarks/2026-12-22-qwen3.8-27b-t4-triton-autotune.md`](../benchmarks/2026-12-22-qwen3.8-27b-t4-triton-autotune.md).

#### Alternative deployment: one 24 GB GPU

A single 24 GB card (A10, L4, or better) avoids tensor parallelism and the
cold-start workaround:

```bash
python -m eval.kaggle_eval \
    --model qwen3.8-27b-int4 \
    --engine vllm \
    --tensor-parallel-size 1 \
    --skip-mm-profiling \
    --kv-cache-dtype float16 \
    --max-model-len 2048 \
    --enforce-eager \
    --out-dir results/qwen3.8-27b-int4
```

The 19.5 GB weights leave roughly 3-4 GB for KV cache and activations. If that
runs out of memory, lower `--max-model-len` to 1024 or
`--gpu-memory-utilization` to 0.90. `--kv-cache-dtype float16` is mandatory:
the checkpoint requests FP8 KV cache, which T4 cannot execute. The vision tower,
GDN `linear_attn` projections, embeddings, `lm_head`, and MTP head stay in their
original precision, which is why this is the least capability-damaging option;
the recovery table above is Red Hat's published BF16 comparison, not a local
bit-exact claim.

#### 27B prefix-cache A/B on T4 x2

After the model initializes, test the optimization that helps repeated
system-prompt or RAG workloads:

```bash
python -m eval.prefix_eval \
    --model RedHatAI/Qwen3.8-27B-INT4 \
    --prefix-tokens 1024 \
    --max-new-tokens 16 \
    --max-model-len 2048 \
    --tensor-parallel-size 2 \
    --kv-cache-dtype float16 \
    --skip-mm-profiling \
    --triton-force-first-config \
    --enforce-eager \
    --output-name prefix-cache-qwen3.8-27b-int4.json \
    --out-dir results/qwen3.8-27b-int4-prefix
```

The committed T4 x2 result reduced median TTFT after the first request from
4.1803 s to 1.0922 s (3.83x) with 6/6 exact token-id matches. Decode TPOT was
not improved. See
[`../benchmarks/2026-12-22-qwen3.8-27b-int4-capability-speed.md`](../benchmarks/2026-12-22-qwen3.8-27b-int4-capability-speed.md).

## Run from a Kaggle notebook

Enable **Phone verification** first. Kaggle disables GPU/TPU and Internet until
that is complete.

For a clean vLLM 0.35 environment, the pinned setup used for the committed T4
results is:

```bash
!pip install --no-cache-dir --no-deps vllm==0.35.0
!pip install --no-cache-dir -r eval/kaggle_requirements.txt
```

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
