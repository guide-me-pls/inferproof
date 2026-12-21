# Kaggle T4: vLLM prefix cache on a shared 1.5k-token runbook

Recorded 2026-12-21 on a free Kaggle Notebook (`GPU T4 x2`), GPU 0 only.

## Environment

| Field | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 15,360 MiB, compute capability 7.5 |
| Driver | 580.178.04 (CUDA 13.0) |
| PyTorch | 2.14.0+cu130 |
| vLLM | 0.35.0 (V1 engine) |
| Model | `Qwen/Qwen3-4B-Instruct-2507` |
| dtype | `float16` (T4 has no BF16) |
| Max model length | 4096 |
| `gpu_memory_utilization` | 0.85 |
| CUDA graphs | enabled (not `--enforce-eager`) |
| Chunked prefill | enabled by vLLM default |

## Command

```bash
python -m eval.prefix_eval \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --prefix-tokens 1536 \
  --max-new-tokens 32 \
  --out-dir /kaggle/working/results/prefix-cache
```

## Workload

Six requests share a 1,540-token system document and differ only in the final
question. Each request runs sequentially with `temperature=0`, 32 output tokens,
and `ignore_eos=True`. The run repeats twice: once with
`enable_prefix_caching=False`, once with it enabled. Each run is a fresh engine
plus one warmup request that does not contain the shared prefix.

raw: [`results/2026-12-21-kaggle-t4/prefix-cache-qwen3-4b.json`](results/2026-12-21-kaggle-t4/prefix-cache-qwen3-4b.json)

## Results

Per-request TTFT, seconds:

| Request | No prefix cache | Prefix cache | Cached prompt tokens |
|---:|---:|---:|---:|
| 1 | 1.4795 | 1.4861 | 0 |
| 2 | 1.4694 | 0.1144 | 1536 |
| 3 | 1.4683 | 0.1121 | 1536 |
| 4 | 1.4837 | 0.1139 | 1536 |
| 5 | 1.4790 | 0.1137 | 1536 |
| 6 | 1.4746 | 0.1131 | 1536 |

Median TTFT after the first request: **1.4746 s → 0.1137 s (12.97×)**.
The first request is a cache miss and pays the full prefill, as expected.
Peak device memory sampled through NVML was 13.47 GB in both runs.

The experiment was repeated once in the same session
(`prefix-cache-rep2`): **1.4791 s → 0.1126 s (13.13×)**, again with 6/6 exact
token matches. The two independent runs therefore land at 12.97× and 13.13×.

raw repeat: [`results/2026-12-21-kaggle-t4/prefix-cache-qwen3-4b-rep2.json`](results/2026-12-21-kaggle-t4/prefix-cache-qwen3-4b-rep2.json)

## Correctness

- all 6 requests produced exactly the same token ids in both runs;
- all 6 requests produced 32 output tokens in both runs;
- the cache-hit requests report `num_cached_tokens = 1536`.

Correctness is an exact token-id comparison against the no-cache reference, not
a text similarity score.

## Baseline task matrix

The same environment also ran the six-task matrix used by `eval/kaggle_eval.py`:

```bash
python -m eval.kaggle_eval \
  --model qwen3-4b-instruct-2507 \
  --engine vllm \
  --out-dir /kaggle/working/results/qwen3-4b-step
```

| Metric | Value |
|---|---|
| Quality checks | 5 / 6 |
| TTFT median | 86.9 ms |
| TPOT median | 35.6 ms |
| Output throughput median | 25.4 tok/s (per request, sequential) |
| Peak device memory | 13.10 GB |

The failing task is `code`: the model wrapped its answer in Markdown fences,
which the task forbids. The failure is reported, not hidden.

raw: [`results/2026-12-21-kaggle-t4/qwen3-4b-instruct-2507-vllm.json`](results/2026-12-21-kaggle-t4/qwen3-4b-instruct-2507-vllm.json)

## Quantization: Qwen3-8B-AWQ on the same T4

```bash
python -m eval.kaggle_eval \
  --model qwen3-8b-awq \
  --engine vllm \
  --out-dir /kaggle/working/results/qwen3-8b-awq
```

| Model | Weights | TTFT median | TPOT median | Output tok/s | Peak device memory | Quality |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-4B-Instruct-2507` | FP16 | 86.9 ms | 35.6 ms | 25.4 | 13.10 GB | 5 / 6 |
| `Qwen3-8B-AWQ` | AWQ 4-bit | 72.5 ms | 24.2 ms | 35.9 | 12.65 GB | 5 / 6 |

AWQ runs on Turing (SM 7.5) with vLLM 0.35 and leaves headroom on a 16 GB
card. The 8B AWQ model decodes about 1.41× faster than the 4B FP16 model on
this workload and uses slightly less device memory.

This is a deployment-choice comparison, not an acceleration claim for one
model: the two rows are different models. Both fail the same `code` task
because both wrap the answer in Markdown fences.

raw: [`results/2026-12-21-kaggle-t4/qwen3-8b-awq-vllm.json`](results/2026-12-21-kaggle-t4/qwen3-8b-awq-vllm.json)

## Not measured: Qwen3.5-4B

`Qwen3.5-4B` is a hybrid Qwen GDN model with a vision tower.
vLLM 0.35 loaded the weights and completed a 90.5 s multimodal warmup, then
stalled for more than five minutes while profiling the vision encoder / CUDA
graphs on the T4 (encoder cache raised to 16,384 tokens, 0.08 GiB taken from
the KV cache). The run was stopped before any task completed, so no metrics
are reported for it. On this host the multimodal warmup path is not practical;
the text-only 4B and 8B-AWQ models are the usable targets.

## Limits

- one T4, one repetition, six requests; this is a mechanism check, not a
  capacity benchmark;
- TTFT is measured from `add_request` to the first `LLMEngine.step()` token,
  so it includes scheduler queueing and is not a pure prefill kernel timer;
- the shared document is synthetic, so absolute TTFT values do not transfer to
  production prompts;
- vLLM 0.35 returns `RequestOutput.metrics = None`; earlier releases with
  populated metrics are not directly comparable at the field level.

## Reversal

Reject or revert if a repeated run shows less than 2× median TTFT reduction on
the same workload, if any request diverges in token ids, or if the cache forces
the engine below the required KV-cache headroom.
