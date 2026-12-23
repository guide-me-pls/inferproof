# InferProof

[![CI](https://github.com/guide-me-pls/inferproof/actions/workflows/ci.yml/badge.svg)](https://github.com/guide-me-pls/inferproof/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

InferProof is an evidence-first lab for learning and validating **LLM inference
acceleration** techniques across Apple Silicon and NVIDIA backends.

MIT licensed.

It is intentionally not a training framework. Training, fine-tuning, dataset
pipelines, and model-architecture research are out of scope.

> Status: `v0.3` includes the cross-backend trace and metrics contract,
> deterministic mock, MLX and vLLM streaming backends, warmup and concurrency
> controls, repeated-run aggregation, exact and task-quality decisions, and a
> vLLM readiness probe.

## Why

Inference optimizations are easy to benchmark badly:

- TTFT is confused with total request latency.
- Batched throughput is reported as per-request latency.
- Output lengths differ between runs because EOS is ignored.
- A speedup is claimed without checking that generated output stayed correct.
- Results omit the exact workload, backend, model, and device.

InferProof makes the evidence part of the repository. Every optimization must
produce the same things:

1. a fixed, versioned workload;
2. a correctness comparison against a reference;
3. a before/after performance result;
4. a machine-readable result file;
5. a note explaining when the optimization should be reverted.

## Scope

In scope:

- KV cache and attention-memory behavior;
- continuous and static batching;
- prefill/decode scheduling;
- prefix reuse and paged KV allocation;
- quantization and speculative decoding;
- cross-backend latency and throughput measurement.

Out of scope:

- pretraining, post-training, or fine-tuning;
- data curation and training pipelines;
- model-architecture research;
- an application gateway or agent runtime.

## v0.1 contract

All backends emit the same `RequestTrace`:

```text
request_started
token[0]
token[1]
...
token[n-1]
request_finished
```

The core metrics are derived only from these timestamps:

- **TTFT**: first token time minus request start time.
- **TPOT**: mean interval between generated tokens.
- **End-to-end latency**: request finish time minus request start time.
- **Output throughput**: generated tokens divided by wall-clock run time.
- **Peak memory**: backend peak when exposed, currently by MLX.

The metric layer does not trust backend-reported totals. It derives values from
the event trace so every backend is measured consistently.
Results also record Python, OS, CPU architecture, backend library versions, and
MLX device metadata when available.

A workload may define one top-level `shared_prefix` string. InferProof renders
that prefix once per request as:

```text
<shared_prefix>\n\n<request.prompt>
```

The stored workload keeps the prefix separate, so comparisons reject runs that
change it and long shared-context experiments do not duplicate the document in
every request.

## Quick start

The mock backend validates the harness without a model or accelerator:

```bash
PYTHONPATH=src python3 -m inferproof run \
  --workload workloads/smoke.json \
  --backend mock \
  --out results/smoke.json
```

Run the tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The quick-start result is synthetic and must never be presented as a real
inference benchmark.

Run against a local MLX model:

```bash
pip install -e '.[mlx]'
PYTHONPATH=src python3 -m inferproof run \
  --workload workloads/mlx-qwen3-0.6b-4bit.json \
  --backend mlx \
  --model-path /path/to/local/model \
  --out results/mlx-smoke.json
```

Run against an OpenAI-compatible vLLM server:

```bash
pip install -e '.[vllm-client]'
PYTHONPATH=src python3 -m inferproof run \
  --workload workloads/smoke.json \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --concurrency 4 \
  --out results/vllm-smoke.json
```

The vLLM adapter requires the server to support vLLM's
`return_token_ids` extension. This is deliberate: one SSE chunk can contain
multiple tokens, so chunk count is not a valid token count. TTFT is measured
when the first token-bearing chunk reaches the client. For the cleanest TPOT
measurement, configure the server to stream every token instead of coalescing
them.

The test suite includes an optional real HTTP integration test using a local
OpenAI-compatible SSE server. It exercises the chat payload, concurrent
requests, `return_token_ids`, chunk coalescing, and trace construction. The test
skips automatically when the sandbox forbids local socket binding.

Before benchmarking a new server, run the readiness probe:

```bash
PYTHONPATH=src python3 -m inferproof probe-vllm \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-0.6B \
  --out results/vllm-probe.json
```

The probe checks `/v1/models`, model presence, chat streaming, and
`return_token_ids`.
For authenticated servers, set `INFERPROOF_API_KEY` instead of passing the token
on the command line.

Both real backends apply the model chat template by default and disable model
thinking for reproducible benchmark outputs. Use `--raw-prompt` for raw
completion input or `--enable-thinking` to preserve thinking behavior.

For MLX KV-cache experiments, `--kv-bits 4|8`, `--kv-group-size`,
`--quantized-kv-start`, and `--max-kv-size` are recorded in the result and must
match between repeatability runs. During an optimization comparison these are
reported as explicit `optimization_diff` entries, while concurrency, warmup,
clock, model identity, and prompt behavior remain mandatory invariants.

`--prefix-cache` enables MLX's LRU prompt cache for repeated prefixes.
`--prefix-cache-size` controls the number of retained entries. Cache-hit token
counts are recorded per request, and the cache setting is reported as an
optimization variable.
`--prefix-cache-recompute-tokens` trims cached suffix tokens and recomputes them
to test whether exact output can be recovered without discarding the full
prefix benefit. It defaults to `32` because zero-token recomputation changed
greedy outputs on the project's Apple Silicon workload.

## Compare an optimization

Every performance comparison must first pass correctness:

```bash
PYTHONPATH=src python3 -m inferproof run \
  --workload workloads/smoke.json \
  --backend vllm \
  --out results/baseline.json

PYTHONPATH=src python3 -m inferproof run \
  --workload workloads/smoke.json \
  --backend vllm \
  --out results/candidate.json

PYTHONPATH=src python3 -m inferproof compare \
  --reference results/baseline.json \
  --candidate results/candidate.json \
  --quality-suite quality/long-prefix-quality.json \
  --out results/comparison.json
```

The comparison passes only when:

- both results use the same versioned workload;
- both runs use the same concurrency, warmup count, and clock;
- every request exists and succeeded in both runs;
- both runs expose token ids for every request;
- candidate token ids match the reference exactly.

`compare` exits with status `2` when correctness fails. A faster run with
different tokens is not an acceleration result.
For approximate optimizations, the report also includes token agreement
(`matching_token_positions / compared_token_positions`) as a diagnostic. Token
agreement never changes the exact-output acceptance gate.
With `--quality-suite`, the report also emits one of three decisions:
`accepted_exact`, `quality_compatible`, or `rejected`. Only
`accepted_exact` exits successfully; `quality_compatible` means the token change
still satisfies the declared task rules but is not an exact replacement.
Backends also retain decoded output text alongside token ids so future
task-quality evaluators can inspect the actual completion rather than only its
token sequence.

Deterministic task-quality rules can be applied with a separate suite:

```bash
PYTHONPATH=src python3 -m inferproof quality \
  --result results/candidate.json \
  --suite quality/long-prefix-quality.json \
  --out results/quality.json
```

Supported rules are required text, any-of text, forbidden text, length bounds,
and regular expressions. The quality report is independent of exact token
equality and exits with status `2` when any case fails.
Quality reports record a SHA-256 digest of the suite file.

For noisy microbenchmarks, aggregate multiple runs:

```bash
PYTHONPATH=src python3 -m inferproof aggregate \
  --results results/run-1.json results/run-2.json results/run-3.json \
  --out results/aggregate.json
```

Aggregation rejects inputs whose workload, execution, optimization
configuration, or token ids differ. Accepted inputs produce median, mean, min,
max, and raw values for latency, throughput, wall time, and peak memory.

Render a self-contained HTML report:

```bash
PYTHONPATH=src python3 -m inferproof report \
  --comparison results/comparison.json \
  --out results/report.html
```

The report requires no server or external assets and includes the decision,
correctness, token agreement, task quality, performance deltas, and optimization
configuration changes.
Published releases include installable wheel and source-distribution assets.

## Evidence

The first real Apple Silicon baseline and its raw result files are recorded in
[`benchmarks/2026-12-21-mlx-qwen3-0.6b-4bit.md`](benchmarks/2026-12-21-mlx-qwen3-0.6b-4bit.md).
The first rejected optimization, 8-bit KV-cache quantization, is recorded in
[`benchmarks/2026-12-21-mlx-kv8-negative.md`](benchmarks/2026-12-21-mlx-kv8-negative.md).
The first accepted optimization, guarded MLX prefix caching, is recorded in
[`benchmarks/2026-12-21-mlx-prefix-cache.md`](benchmarks/2026-12-21-mlx-prefix-cache.md)
and summarized in [`docs/optimization-results.md`](docs/optimization-results.md).
Its unique-prefix negative control is recorded in
[`benchmarks/2026-12-21-mlx-prefix-cache-negative-control.md`](benchmarks/2026-12-21-mlx-prefix-cache-negative-control.md).
A long-context experiment showing a large TTFT reduction but an exact-output
failure is recorded in
[`benchmarks/2026-12-21-mlx-long-prefix-cache.md`](benchmarks/2026-12-21-mlx-long-prefix-cache.md).

For a GPU host, follow
[`docs/vllm-live-validation.md`](docs/vllm-live-validation.md) to probe the
endpoint, collect repeated runs, and publish comparable evidence. Contribution
rules are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
A real generated report is available at
[`benchmarks/reports/2026-12-21-mlx-long-prefix-cache-quality-decision.html`](benchmarks/reports/2026-12-21-mlx-long-prefix-cache-quality-decision.html).
Its baseline and candidate both pass the deterministic
[`quality/long-prefix-quality.json`](quality/long-prefix-quality.json) rubric,
but the candidate remains rejected by the exact gate.
The Kaggle T4 model matrix and runner are documented in
[`eval/README.md`](eval/README.md).
That includes a corrected 27B result: the apparent SM75 "deadlock" was a cold
GDN Triton autotune sweep. vLLM 0.35's force-first-config switch makes the
INT4 checkpoint initialize on two T4s with output-identical tokens to the
default-autotune run.
The same host also showed that prefix caching a 1,045-token shared prompt cut
median TTFT from 4.1803 s to 1.0922 s (3.83x) with 6/6 exact token-id matches;
decode TPOT did not improve.
The first real NVIDIA result, a 12.97× TTFT reduction from vLLM prefix caching
on a shared 1.5k-token prefix with 6/6 exact token matches, is recorded in
[`benchmarks/2026-12-21-kaggle-t4-vllm-prefix-cache.md`](benchmarks/2026-12-21-kaggle-t4-vllm-prefix-cache.md).
The request-to-token pipeline, including the per-stage optimization map and
`lifecycle-audit` command, is documented in
[`docs/request-lifecycle.md`](docs/request-lifecycle.md).
The self-baseline rule for accepting a stage optimization is documented in
[`docs/stage-self-eval.md`](docs/stage-self-eval.md).
The first accepted stage-local architecture result, a 6.94x native Qwen3 ChatML
renderer with an identical rendered-prompt digest, is recorded in
[`benchmarks/2026-12-22-chat-template-native.md`](benchmarks/2026-12-22-chat-template-native.md).
The renderer is wired into the real MLX backend with 12/12 exact request
matches across four paired runs; the noisy end-to-end deltas are explicitly
not claimed as a speedup in
[`benchmarks/2026-12-22-mlx-chat-renderer-wiring.md`](benchmarks/2026-12-22-mlx-chat-renderer-wiring.md).
The next accepted stage-local result removes steady-state repeated-prompt
tokenization with an exact prompt/tokenizer cache: p50 falls from 40.917 us to
0.375 us (109.11x) while the token-id artifact remains identical. Its scope and
the first-seen-prompt limitation are recorded in
[`benchmarks/2026-12-22-tokenize-cache.md`](benchmarks/2026-12-22-tokenize-cache.md).

## Production `vllm serve` on Tesla T4 (torch 2.11 + vLLM 0.35)

Running `vllm serve` (real OpenAI HTTP server + EngineCore process) on Kaggle's
pre-installed `torch 2.11` fails in vLLM 0.35's `split_module(tuple_return=True)`.
Switching to `mode=1` avoids the crash but silently disables CUDA graphs. The
repo's `eval/torch_compat/sitecustomize.py` supplies an exact FX-level
`tuple_return` shim so vLLM's native `VLLM_COMPILE` and piecewise + full CUDA
graphs run unchanged on `torch 2.11`.

Full-link EngineCore probes show that on a single T4 with FP16 Qwen3-4B,
`schedule()` accounts for **0.19 ms p50 (0.55% of engine-step wall time)** and
`update_from_output()` for **0.07 ms (0.21%)**, while **90.8%** is spent waiting
on GPU execution (`wait_gpu_output`). This is a weight-bandwidth-bound regime
(7.7 GB weights read per token against ~240 GB/s effective T4 bandwidth), so CPU
scheduler micro-tweaks cannot yield large end-to-end gains.

Measured options on that bottleneck (homologous Qwen3-4B-Instruct-2507 lineage):

| Technique | c=1 tok/s | c=32 tok/s | Capability gate (22 items, `--respect-eos`) | Verdict |
|---|---:|---:|---|---|
| FP16 baseline (shim + CUDA graphs) | 22.8 | 144.3 | 20/22 | baseline |
| `mode=1` workaround (CUDA graphs disabled) | 13.7 | ~25 (c=8) | — | broken deployment mode |
| + 0.5B draft speculative decoding (`k=3`) | 24.2 | 101.3 (-30%) | 20/22 (quality-neutral, non-exact tokens) | rejected on T4 throughput |
| W4A16 INT4 (TP=1) | 47.3 (2.08x) | 170.2 (+18%) | 19/22 (-4.5 pp) | throughput win, not lossless |
| W4A16 INT4 (TP=2 across T4 x2) | 69.1 (3.02x) | 268.7 (+86%) | 19/22 (same as TP=1) | fastest on Kaggle T4 x2, non-exact |

Detailed evidence, stage timings, exact-token ratios, and why `ignore_eos` must
never be used for capability scoring are in:

- [`benchmarks/2026-12-23-vllm-serve-t4-torch211-compile.md`](benchmarks/2026-12-23-vllm-serve-t4-torch211-compile.md)
- [`benchmarks/2026-12-23-qwen3-4b-t4-homologous-speed-accuracy.md`](benchmarks/2026-12-23-qwen3-4b-t4-homologous-speed-accuracy.md)
- [`benchmarks/2026-12-23-qwen3-4b-t4-speculative-decoding-negative.md`](benchmarks/2026-12-23-qwen3-4b-t4-speculative-decoding-negative.md)
The prefix-cache lookup stage is measured against an MLX-style token trie, not
only a toy linear scan. A two-hash fast block index cuts p50 from 30.750 us to
26.667 us (1.153x) with an identical matched-prefix artifact; a BLAKE2b
block variant was 68.84% slower and is retained as a rejected control. This is
host lookup only; KV materialization and prefill are separate stages. Evidence:
[`benchmarks/2026-12-22-prefix-cache-lookup-trie-fast-block.md`](benchmarks/2026-12-22-prefix-cache-lookup-trie-fast-block.md).
The scheduler `batch_build` stage now uses persistent arrays and a stable
request order instead of rebuilding dictionaries and sorting every step:
`8.727 ms -> 2.221 ms` per 512-step trace (3.93x), with an identical complete
plan. Evidence:
[`benchmarks/2026-12-22-batch-build-persistent.md`](benchmarks/2026-12-22-batch-build-persistent.md).

## Known limits

- TTFT is client-observed and includes scheduler delay, network delay, and
  server-side stream buffering. It is not an engine-internal prefill timer.
- When a stream coalesces multiple tokens into one chunk, those tokens share an
  arrival timestamp. Aggregate decode time remains measurable, but per-token
  interval percentiles do not.
- The MLX backend is intentionally limited to one in-flight request until
  mlx-lm concurrency semantics are validated.
- Real backends default to one unmeasured warmup request so Metal compilation
  and connection setup do not masquerade as inference speedups.
- When a backend exposes runtime cache state, warmup state is discarded before
  the measured interval; loaded weights and compiled kernels remain warm.
- Real backends force the requested output length by default. Use
  `--respect-eos` to measure natural stopping behavior instead.
- Default benchmark prompts are chat-template formatted with thinking disabled;
  raw and thinking-enabled modes are explicit opt-outs.
- Exact comparison requires `metadata.token_ids`. Text-only runs are reported
  as unverifiable rather than silently accepted.

## Repository layout

```text
src/inferproof/       core event, workload, metric, and runner contracts
src/inferproof/backends/
tests/                contract and metric tests
workloads/            versioned request workloads
docs/                 experiment and measurement rules
```

## Roadmap

1. Validate the MLX adapter against a local Qwen model.
2. Validate the vLLM adapter against a live NVIDIA server.
3. Add a fixed-output correctness mode for MLX.
4. Add baseline and KV-cache experiments.
5. Add batching, prefix-cache, and scheduling experiments.
6. Generate a static report containing the before/after evidence.

New backends must implement the common trace contract. No backend-specific
benchmark formulas are allowed in experiments.

