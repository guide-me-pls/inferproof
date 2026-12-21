# Contributing to InferProof

InferProof measures inference-time acceleration. Training, fine-tuning, dataset
pipelines, and model-architecture research are out of scope.

## Setup

```bash
uv venv --python 3.12
uv pip install -e '.[vllm-client,dev]'
```

On Apple Silicon, add the MLX extra:

```bash
uv pip install -e '.[mlx,dev]'
```

## Required checks

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
ruff check .
uv build
```

The local vLLM HTTP tests require permission to bind a loopback socket. They skip
automatically in restricted sandboxes and run in GitHub Actions.

## Experiment requirements

An optimization change must include:

- a fixed, versioned workload;
- the exact reproduction command;
- model, backend, device, dtype, and dependency versions;
- a reference run and a candidate run;
- exact token-id comparison;
- a quality suite when approximate output is intentional;
- repeated runs and aggregate evidence for microbenchmark claims;
- raw result JSON;
- a reversal condition.

Do not call a result an improvement when:

- token ids differ under the exact policy;
- output lengths differ without a documented quality decision;
- only the best sample is reported;
- warmup, concurrency, or prompt behavior differs between sides;
- the result is synthetic but presented as a real benchmark.

## Backend contract

Backends must emit a `RequestTrace` with timestamps for every generated token.
Token counts must come from token ids, never from network chunk counts.

Backend-specific settings belong under `inferproof.backends`. Shared metric,
comparison, aggregation, and quality behavior belongs in the core package.

## Pull requests

Keep changes scoped. Include the tests or committed evidence that distinguish
before from after, and state what evidence is still missing.
