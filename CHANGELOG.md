# Changelog

## 0.3.28

- Add `eval/capability_eval.py`: a strict 36-item capability grader covering
  integer arithmetic, reasoning, exact JSON object equality, and Python code
  compiled and tested against assertions. Disables Qwen3 thinking mode via
  `chat_template_kwargs` and strips `<think>` blocks so evaluation measures the
  final answer, not unfinished chain-of-thought.
- Add `--kv-cache-dtype` passthrough and manifest recording to
  `eval/vllm_serve_bench.py` so FP16, INT8, and FP8 KV cache configurations are
  first-class recorded parameters.
- Reuse thread-local HTTP keep-alive `httpx.Client` connections in
  `VLLMBackend` (recorded as `http_connection_pool: thread_local_keepalive`) so
  TTFT measurements no longer pay per-request TCP handshake overhead.
- Add `--fresh-compile-cache` isolation and `fetch_engine_stats()` Prometheus sampling to `eval/vllm_serve_bench.py`.
- Add homologous `Qwen3-8B` vs `Qwen3-8B` W4A16 results on Tesla T4:
  on a 36-item strict gate (`enable_thinking=False`), FP16 TP=2 scored 32/36
  while W4A16 INT4 scored 34/36 (TP=1 and TP=2) and INT4 + `int8_per_token_head`
  KV scored 33/36, indicating no systematic INT4 regression at 8B scale.
  Two-card INT4 TP=2 achieved 283.8 tok/s (+27.5%) at c=32 over FP16 TP=2's
  222.5 tok/s, while single-card INT4 reached 121 tok/s at c=8 on one card
  (97% of two-card FP16 throughput on half the hardware). Evidence in
  `benchmarks/2026-12-23-qwen3-8b-t4-int4-vs-fp16-capability.md`.
## 0.3.27

- Fix `vllm serve` startup on Kaggle's pre-installed `torch 2.11.0` with
  `vllm==0.35.0`. vLLM 0.35 calls `split_module(..., tuple_return=True)` during
  AOT `torch.compile`, which fails on `torch < 2.14`.
- Add `eval/torch_compat/sitecustomize.py`: an exact FX-level `tuple_return`
  shim that wraps single-output subgraph outputs in 1-tuples and unpacks them
  via `operator.getitem` in the parent graph. It activates automatically via
  `PYTHONPATH` in `eval/vllm_serve_bench.py` and isolates its `VLLM_CACHE_ROOT`
  to prevent cross-shim AOT cache collisions.
- Document measured deployment evidence on Tesla T4: switching from
  `mode=1` (where vLLM disables CUDA graphs, yielding 13.68 tok/s at c=1 and
  25.0 tok/s at c=8) to shim-enabled native `VLLM_COMPILE` (piecewise + full
  CUDA graphs) improves TTFT p50 at c=1 from 1045.2 ms to 103.6 ms (10.1x) and
  c=8 throughput from 25.0 to 91.5 tok/s (3.66x).
- Expand `eval/vllm_scheduler_probe.py` to instrument EngineCore / EngineCoreProc
  stages (`execute_model_submit`, `sample_tokens_submit`, `wait_gpu_output`,
  `process_input_queue`) in addition to `Scheduler`, and capture clean,
  non-overlapping steady-state cProfile windows via a flag file so timing
  baselines are never contaminated by cProfile overhead.
- Fix warmup in `eval/vllm_serve_bench.py` to send the unmodified prompt so
  prefix-cache warmup retains shared KV blocks instead of prepending a
  `[warmup i]` tag that invalidates the first cache block. Surface server log
  tails in startup failures. Add `eval/vllm_patch.py` for exact-text reversible
  upstream patches. See `benchmarks/2026-12-23-vllm-serve-t4-torch211-compile.md`.
## 0.3.26

- Add a `batch_build` stage covering continuous-batching plan construction.
  The reference allocates candidate dictionaries and sorts every step; the
  persistent candidate reuses a stable request order and progress arrays.
- Accept the stage comparison: p50 falls from 8.727 ms to 2.221 ms per
  512-step trace (74.55%, 3.93x), and all scheduled request indices and
  prefill/decode token counts match exactly. The 4.90% noise gate and unchanged
  negative control pass.
- Add deterministic scheduler tests, stage-probe workload/digest plumbing and
  four raw baseline plus four candidate traces.
- Document that this is host batch-construction evidence, not an end-to-end
  model throughput claim.

## 0.3.25

- Wire the digest-guarded ChatML renderer into `MLXBackend` and expose
  `--chat-template-renderer {optimized,native,compiled,transformers}`. The
  renderer choice is recorded as an optimization variable, not a prompt
  behavior invariant.
- Record four real MLX Qwen3-0.6B-4bit runs per side: all four paired
  comparisons are `accepted_exact` (12/12 requests, identical output token
  ids). The throughput delta ranges from `+2.85%` to `+18.97%`, so no
  end-to-end speedup is claimed; the accepted renderer result remains
  stage-local.
- Add committed regression coverage for the real MLX wiring and its
  optimization-config diff.

## 0.3.24

- Correct the 0.3.23 prefix-cache attribution. The 4.38x result used a linear
  scanner, but the relevant `mlx-lm` implementation uses a token-trie-like
  prompt cache. The linear comparison remains preserved as a historical scope
  note, not the current upstream-relevant baseline.
- Add `TriePrefixIndex` as the stricter reference. Against it, the BLAKE2b block
  candidate is 68.84% slower and remains rejected.
- Add `FastBlockPrefixIndex`: a two-64-bit native hash chain with exact
  matched-prefix verification and a linear fallback. It reduces trie p50 from
  30.750 us to 26.667 us (13.28%, 1.153x) with an identical 144-sample artifact
  and clears the 2.84% trie self-noise gate.
- Preserve the linear and BLAKE2b baselines/calibrations under `history/` and
  add four trie runs, four fast-block runs and two BLAKE2b negative-control
  runs.

## 0.3.23

- Add `prefix_cache_lookup` as a code-anchored CPU stage. The reference scans
  cached token sequences; the candidate indexes 16-token blocks by
  parent-linked BLAKE2b digests while preserving exact block-aligned matches.
- Accept the prefix-index self-comparison: p50 falls from 231.083 us to
  52.750 us (77.17%, 4.38x) and p95 from 453.125 us to 57.833 us, with all 144
  sample ids, matched lengths and matched-prefix token artifacts identical.
- Record four reference runs and four candidate runs for self-noise
  calibration. The linear-scan noise gate requires a 9.54% gain; the
  unchanged-run negative control remains `unchanged`.
- Document the scope boundary: this result covers the host lookup decision
  only, not KV materialization, prefill kernels or end-to-end TTFT.

## 0.3.22

- Add `tokenize_cache` as a code-anchored stage. The bounded LRU is keyed by
  the exact rendered prompt and a SHA-256 fingerprint of the serialized
  tokenizer; disabled mode calls the tokenizer every time, while enabled mode
  returns immutable token ids on an exact hit.
- Accept the exact-cache self-comparison: p50 falls from 40.917 us to 0.375 us
  (99.08%, 109.11x) and p95 falls from 160.375 us to 0.875 us, with all 54
  sample ids and the ordered token-id artifact identical. The cache-disabled
  four-run noise gate required a 51.72% gain; the unchanged-run negative
  control remained inside the gate.
- Add persistent `diagnostics` to stage eval documents so cache hits, misses
  and bounded-entry counts remain attached to promoted evidence.
- Correct the `chat_template` measurement scope by recording both
  `eval/kaggle_eval.py::_format_prompt` and
  `src/inferproof/chat_template.py::format_user_prompt`. Preserve the old
  baseline/calibration under `history/`, then re-baseline and show an unchanged
  negative control rather than presenting the scope migration as a new win.
- Record four raw runs for each side of the exact-cache experiment and four
  runs for the ChatML instrumentation migration.

## 0.3.21

- Extend `eval/prefix_eval.py` to tensor-parallel hybrid models with
  `--tensor-parallel-size`, `--skip-mm-profiling`, `--kv-cache-dtype`,
  `--triton-force-first-config`, and a configurable result filename.
- Add `eval/kaggle_requirements.txt` so the pinned Kaggle vLLM setup is a single
  reproducible install after the `--no-deps` vLLM wheel.
- Record a 27B INT4 prefix-cache A/B on T4 x2: median TTFT after the first
  request falls from 4.1803 s to 1.0922 s (3.83x), with 6/6 exact token-id
  matches. Decode TPOT does not improve.
- Add a capability comparison for the INT4 checkpoint using Red Hat's published
  BF16-versus-INT4 results: 99.375% mean recovery, -0.55 percentage points mean
  difference, and a worst regression of -1.35 points on GPQA Diamond. This is
  reference evidence because the 55.6 GB BF16 model does not fit T4 x2.
- Add a 32-stage request-to-token lifecycle catalog with per-stage metrics,
  diagnostics, optimization levers and guardrails.
- Add `inferproof lifecycle-audit` to rank stage budgets, identify the Pareto
  set covering 80% of time and distinguish host/queue limits from an
  accelerator-budgeted workload.
- Add `stage_eval` documents and `stage-compare`/`stage-promote` commands that
  compare a stage's changed code only against its own previous baseline on an
  identical workload, environment and correctness artifact.
- Add code-anchored `chat_template` and `tokenize` probes with fixed sample ids,
  token units and deterministic artifact hashes.
- Add self-noise calibration from unchanged-code runs. The first calibration
  rejected apparent 7.34% and 12.90% "improvements" because both were inside
  the measured stage noise.
- Add a digest-guarded native Qwen3 ChatML renderer. For a single user message,
  it bypasses Jinja only when the tokenizer template SHA-256 matches the pinned
  template; otherwise it falls back to a compiled template or the public
  Transformers API. Unit tests cover the guard and fallback behavior.
- Accept the `chat_template` self-comparison: p50 falls from 15.333 us to
  2.208 us (6.94x) and p95 falls by 88.38%, with an identical rendered-prompt
  SHA-256 across all 54 samples. The calibrated pre-optimization noise floor
  required a 16.27% gain.
- Add `backend` and batched tokenization probe modes. Batched `encode_batch`
  regressed by 35.93% on the six-prompt workload and was rejected; the
  single-request backend path preserves token ids while reducing the measured
  tokenizer stage.
- Re-run the tokenizer experiments with higher repetition and self-noise gates:
  batched encoding remained faster only in the wrong direction (+13.20%), and
  direct backend encoding's 10.61% p50 gain stayed inside its 14.48% noise
  floor. Neither candidate was promoted.

## 0.3.20

- Correct the 0.3.19 Qwen3.8-27B attribution: the T4 x2 run was not stuck in an
  SM75 initialization deadlock. Worker stacks show Triton `do_bench` autotuning
  the GDN `chunk_fwd_kernel_o` prefill kernel; `shm_broadcast` timeouts were a
  symptom of the waiting parent process.
- Add `--triton-force-first-config` to `eval/kaggle_eval.py`. It sets
  `VLLM_TRITON_FORCE_FIRST_CONFIG=1` before vLLM is imported, records the
  effective value in the result, and provides a cold-start deployment path for
  hybrid models on SM75.
- Record `RedHatAI/Qwen3.8-27B-INT4` on Kaggle T4 x2: engine-ready in 129.0 s,
  5/6 quality checks, 12.456 GB peak device memory, and all six output token-id
  sequences identical to a default-autotune run with a warm Triton cache.
- Validate the new CLI on the same T4 x2 host: the result records
  `triton_force_first_config=true`, completes all six tasks with 5/6 quality,
  and preserves all six token-id sequences.
- Replace the incorrect 27B deadlock note with a root-cause and deployment
  correction. Mark the T4 x2 INT4 path runnable in the model matrix, and mark
  the NVFP4 entry as Blackwell-only rather than a T4 target.

## 0.3.19

> Superseded: the Qwen3.8-27B SM75 attribution below was corrected in 0.3.20.

- Record that `RedHatAI/Qwen3.8-27B-INT4` fits two T4s in memory but vLLM 0.35
  cannot initialize it on SM75: TP=2, PP=2, and text-only all stall at
  `Using LBNHC KV cache layout` with `shm_broadcast` timeouts. The symptom
  family matches upstream vLLM #36589; the repository records the negative
  result instead of filing a duplicate issue.
- Document the capability-preserving 27B path: one 24 GB GPU with the W4A16
  INT4 checkpoint, `tensor_parallel_size=1`, and `kv_cache_dtype=float16`.
- Add the minimal Kaggle vLLM install recipe (`--no-deps` wheel plus pinned
  Transformers/FlashInfer) because `pip install -U vllm` spent minutes in
  dependency resolution and the base image's FlashInfer was incomplete.
- Surface worker-thread generation exceptions in `eval/kaggle_eval.py` instead
  of failing later with `KeyError: output`, and print stage progress from the
  transformers and vLLM runners.
- Record `Qwen3-8B-AWQ` on the same Kaggle T4: 35.9 output tok/s and 12.65 GB
  peak device memory versus 25.4 tok/s and 13.10 GB for
  `Qwen3-4B-Instruct-2507` in FP16, with the same 5/6 quality result.
- Record that `Qwen3.5-4B` stalls in vLLM 0.35
  vision-encoder profiling on a T4 after a 90 s multimodal warmup; no metrics
  are reported for it.
- Reproduce the T4 prefix-cache result in a second run: 1.4791 s → 0.1126 s
  (13.13×) with 6/6 exact token matches, alongside the first run's 12.97×.

## 0.3.18

- Time vLLM TTFT from `LLMEngine.step()` token events instead of
  `RequestOutput.metrics`, which is `None` in vLLM 0.35.
- Add `eval/prefix_eval.py`: a shared-prefix A/B with exact token-id
  correctness, `num_cached_tokens`, and NVML device-memory sampling.
- Add `eval/vllm_api_probe.py` to check the vLLM API surface after upgrades.
- Record the first real NVIDIA T4 result: vLLM prefix caching cut median TTFT
  from 1.4746 s to 0.1137 s (12.97×) with 6/6 exact token matches on a
  1,540-token shared prefix.

## 0.3.17

- Add a Kaggle-oriented model evaluation matrix and runner for T4-class GPUs.
- Cover Qwen3-0.6B, Qwen3-4B, Qwen3.5-4B, and Qwen3-8B-AWQ with
  latency, throughput, memory, and quality checks.
- Add a ready-to-run Kaggle notebook for the evaluation workflow.
- Add a release workflow that builds, validates, and attaches wheel/sdist
  assets whenever a GitHub Release is published.

## 0.3.16

- Add self-contained HTML evidence reports for comparison and quality decisions.
- Add contributor setup, experiment requirements, and backend contracts.
- Add a step-by-step NVIDIA vLLM live-validation runbook.
- Add bug, benchmark-proposal, and pull-request templates.
- Verify the vLLM probe sends authorization headers without writing the token
  into its report.

## 0.3.15

- Record a SHA-256 digest for every quality suite.
- Support `INFERPROOF_API_KEY` to avoid exposing bearer tokens in process arguments.

## 0.3.14

- Add Ruff linting, fix import/style issues, and run lint in CI.

## 0.3.13

- Fix stale README release status.
- Add a CI package job that builds wheel/sdist, runs `twine check`, installs the
  wheel in a non-editable environment, and runs the installed CLI.

## 0.3.12

- Add `inferproof probe-vllm` for endpoint, model, chat streaming, and
  `return_token_ids` readiness checks.
- Add a real local-HTTP probe test alongside the existing vLLM integration test.

## 0.3.11

- Add exact/quality/rejected experiment decisions to `inferproof compare`.
- Accept an optional quality suite and evaluate both reference and candidate.
- Keep `accepted_exact` as the only successful compare exit state.

## 0.3.10

- Add deterministic task-quality suites and an `inferproof quality` command.
- Support required, any-of, forbidden, length, and regex checks over decoded
  output text.
- Keep task-quality evaluation independent from exact token-id acceptance.

## 0.3.9

- Record decoded output text alongside token ids for MLX and vLLM results.
- Cover text accumulation in MLX unit tests, vLLM SSE tests, and the real HTTP
  integration test.

## 0.3.8

- Add per-request and aggregate token-agreement diagnostics for approximate
  optimization experiments.
- Keep exact token-id equality as the only automatic acceptance gate.

## 0.3.7

- Add a long shared-context prefix-cache experiment with about 500 prompt tokens.
- Record the large TTFT reduction and the exact-output failure that keeps the
  optimization out of exact mode.
- Add a regression check that the long-prefix candidate remains rejected.

## 0.3.6

- Add top-level workload `shared_prefix` rendering for compact long-context
  experiments.

## 0.3.5

- Add a unique-prefix negative control for MLX prefix caching.
- Commit two baseline and two candidate runs plus aggregate evidence showing
  zero cache hits, unchanged TTFT, and exact token-id matches.

## 0.3.4

- Record Python, OS, architecture, backend library versions, and MLX device
  metadata in every result and aggregate.

## 0.3.3

- Add a real HTTP integration test for the vLLM chat/SSE adapter, including
  concurrent requests and token-id accounting.

## 0.3.2

- Add `inferproof aggregate` for correctness-checked repeated-run summaries.
- Reject aggregation when workload, backend configuration, execution settings,
  optimization settings, or token ids differ.
- Commit machine-readable aggregate summaries for the baseline and
  prefix-cache experiments.

## 0.3.1

- Reset backend runtime cache state after warmup so warmup prompts cannot
  create measured prefix-cache hits.
- Re-run the Apple Silicon baseline and prefix-cache experiments with the clean
  warmup boundary.
- Correct the prefix-cache result: the repeatable gain is lower TTFT, not higher
  aggregate throughput. Four baseline and four candidate runs are recorded.

## 0.3.0

- Add optional MLX LRU prefix caching with per-request reused-token counts.
- Add configurable prefix-cache suffix recomputation for correctness protection.
- Default prefix-cache suffix recomputation to 32 tokens after 0/1/8/16 failed
  exact-output checks on the reference workload.
- Reset backend prefix-cache state after warmup so warmup prompts cannot inflate
  measured cache-hit counts.
- Allow optimization variables to differ in comparisons while reporting the
  exact configuration diff; execution and prompt invariants must still match.

## 0.2.0

- Add exact token-id comparison between reference and candidate runs.
- Report correctness failures, first divergence, and performance deltas.
- Make `compare` fail with exit code 2 when output correctness is not proven.
- Require matching concurrency, warmup, and clock configuration for acceptance.
- Add unmeasured warmup runs for real backends.
- Record the requested model id alongside the local MLX model path.
- Force fixed output lengths by default across MLX and vLLM; add opt-out
  `--respect-eos`.
- Add chat-template input by default with thinking disabled; add
  `--raw-prompt` and `--enable-thinking`.
- Record MLX prompt tokens, generation throughput, finish reason, and peak
  memory; include peak memory in before/after comparisons.
- Expose MLX KV-cache quantization and size controls with strict comparison
  configuration matching.
- Exercise the comparison path in CI.

## 0.1.0

- Add the cross-backend request trace and metric contract.
- Add mock, MLX, and vLLM streaming backends.
- Add concurrent workload execution and reproducible result JSON.
- Add experiment evidence rules and CI.
