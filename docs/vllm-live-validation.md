# vLLM live validation runbook

Use this checklist on a host with a working NVIDIA GPU and vLLM installation.

## 1. Start the server

Pin the model revision and server version when practical:

```bash
vllm serve Qwen/Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name Qwen/Qwen3-0.6B
```

Record the GPU model, driver, CUDA version, vLLM version, command-line flags, and
model revision.

## 2. Probe compatibility

From the InferProof checkout:

```bash
PYTHONPATH=src python3 -m inferproof probe-vllm \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-0.6B \
  --out benchmarks/results/vllm-probe.json
```

Do not continue unless the probe passes. It verifies `/v1/models`, model
presence, chat streaming, and vLLM's `return_token_ids` extension.

## 3. Run reference and candidate configurations

Use the same workload, warmup, concurrency, prompt mode, output-length policy,
and model identity:

```bash
PYTHONPATH=src python3 -m inferproof run \
  --workload workloads/smoke.json \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --out benchmarks/results/vllm-reference.json

PYTHONPATH=src python3 -m inferproof run \
  --workload workloads/smoke.json \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --out benchmarks/results/vllm-candidate.json
```

The candidate command should differ only in the optimization under test.

## 4. Decide

```bash
PYTHONPATH=src python3 -m inferproof compare \
  --reference benchmarks/results/vllm-reference.json \
  --candidate benchmarks/results/vllm-candidate.json \
  --quality-suite quality/long-prefix-quality.json \
  --out benchmarks/results/vllm-comparison.json
```

Only `accepted_exact` is a successful exact optimization. A
`quality_compatible` result must be reported as approximate.

## 5. Repeat

Collect at least four accepted runs per side and aggregate them:

```bash
PYTHONPATH=src python3 -m inferproof aggregate \
  --results benchmarks/results/vllm-run-1.json \
            benchmarks/results/vllm-run-2.json \
            benchmarks/results/vllm-run-3.json \
            benchmarks/results/vllm-run-4.json \
  --out benchmarks/results/vllm-aggregate.json
```

Do not claim a throughput improvement when the baseline and candidate ranges
overlap and the difference is within observed run-to-run variability.

## 6. Publish

Commit the probe, raw results, aggregate, comparison, and a short benchmark note
containing:

- hardware and software environment;
- exact commands and flags;
- correctness and quality decision;
- median and range for TTFT, TPOT, throughput, wall time, and memory;
- the reversal condition.
