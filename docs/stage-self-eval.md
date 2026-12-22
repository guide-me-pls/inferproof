# Per-stage self-evaluation

An inference optimization only counts when a specific stage's code changes and
that same stage beats its own previous measured baseline on the same workload.
The 32-stage lifecycle catalog is a debugging map, not proof. A stage has no
eval evidence until it has:

1. a stable stage id;
2. one or more code paths that own the behavior;
3. a probe that measures only that stage boundary;
4. a fixed workload digest and fixed sample ids;
5. a correctness artifact that must remain identical;
6. a previous self-baseline;
7. a self-noise calibration made from unchanged-code runs.

## Stage eval document

```json
{
  "schema_version": "0.1",
  "kind": "stage_eval",
  "stage_id": "chat_template",
  "run_id": "chat_template-...",
  "code": {
    "revision": "git commit",
    "paths": ["eval/kaggle_eval.py::_format_prompt"]
  },
  "workload": {
    "id": "chat_template:qwen3-0.6b:fixed-v1",
    "digest": "sha256"
  },
  "config": {},
  "correctness": {
    "passed": true,
    "artifact_sha256": "sha256"
  },
  "environment": {},
  "samples": [
    {
      "sample_id": "arithmetic:000",
      "duration_ns": 12345,
      "units": 1
    }
  ]
}
```

The candidate is allowed to change:

- `run_id`;
- `code.revision`;
- `config`;
- sample durations.

The candidate is rejected if it changes:

- `stage_id`;
- `workload`;
- the set of code paths;
- the set of sample ids;
- `environment`;
- the correctness artifact digest;
- either side's correctness status.

## Self-comparison

First measure the stage's own noise floor with at least three runs of the same
code revision, workload and environment:

```bash
PYTHONPATH=src python3 -m inferproof stage-calibrate \
  --runs baseline-1.json baseline-2.json baseline-3.json \
  --out benchmarks/stage-noise/chat_template.json
```

The calibration reports the maximum pairwise p50/p95 variation and recommends
conservative thresholds. A stage whose unchanged code varies by 12% cannot
claim a 5% win.

```bash
PYTHONPATH=src python3 -m inferproof stage-compare \
  --reference benchmarks/stage-baselines/chat_template.json \
  --candidate results/stage-candidate.json \
  --calibration benchmarks/stage-noise/chat_template.json \
  --out results/stage-comparison.json
```

The comparison computes p50, p95, total time and optional units/second for the
same stage. A candidate is `improved` only when:

- the correctness artifact is identical;
- the workload, environment, code paths and sample ids are identical;
- p50 improves beyond both `--min-improvement-pct` and the calibration's
  recommended threshold;
- p95 does not regress beyond both `--max-tail-regression-pct` and the
  calibration's recommended tail threshold.

`mixed` means p50 improved but the tail regressed. `rejected` means the
comparison itself is invalid. `uncalibrated` means the apparent improvement has
no self-noise calibration and cannot be accepted. Only `improved` is eligible
for baseline promotion.

## Promote only a win

```bash
PYTHONPATH=src python3 -m inferproof stage-promote \
  --comparison results/stage-comparison.json \
  --candidate results/stage-candidate.json \
  --baseline benchmarks/stage-baselines/chat_template.json
```

`stage-promote` refuses to update the baseline unless the comparison is
`improved` and accepted. The next run then measures itself against this new
self-baseline. That is the continuous loop: code changes stage, stage eval
compares to previous stage, only a correctness-preserving win becomes the next
baseline.

## Available probes

The first code-anchored probe covers four CPU stages:

```bash
PYTHONPATH=src python3 -m eval.stage_probe \
  --stage chat_template \
  --model Qwen/Qwen3-0.6B \
  --out results/stage-chat-template.json

PYTHONPATH=src python3 -m eval.stage_probe \
  --stage tokenize \
  --model Qwen/Qwen3-0.6B \
  --out results/stage-tokenize.json

PYTHONPATH=src python3 -m eval.stage_probe \
  --stage tokenize_cache \
  --model Qwen/Qwen3-0.6B \
  --exact-cache \
  --out results/stage-tokenize-cache.json

PYTHONPATH=src python3 -m eval.stage_probe \
  --stage prefix_cache_lookup \
  --model Qwen/Qwen3-0.6B \
  --prefix-index-impl block \
  --out results/stage-prefix-cache-lookup.json

PYTHONPATH=src python3 -m eval.stage_probe \
  --stage batch_build \
  --batch-impl persistent \
  --out results/stage-batch-build.json
```

The probe:

- loads a fixed task file;
- runs unmeasured warmup;
- records per-sample nanoseconds and token units;
- hashes the rendered prompt or token ids as the correctness artifact;
- records code revision and package environment.

`tokenize_cache` compares a cache-disabled run with a cache-enabled run on the
same repeated rendered prompts. The cache key includes the exact prompt and a
serialized tokenizer fingerprint, so a model revision or tokenizer change
misses instead of silently reusing stale ids. The result is a steady-state
hit-path measurement, not a unique-prompt or end-to-end TTFT claim.

`prefix_cache_lookup` compares a token-trie reference with a parent-linked
block index. The BLAKE2b-only block candidate remains a rejected control; the
fast-block candidate uses native hashes plus exact matched-prefix verification.
The correctness artifact includes every matched prefix token. It measures only
the host lookup decision, not KV materialization or GPU prefill.

`batch_build` compares a per-step dictionary/sort scheduler with a persistent
array builder. The artifact contains every scheduled request index and
prefill/decode token count for the fixed 512-step trace. It measures host
batch construction only, not GPU execution.

The committed first calibration and negative control are recorded in
[`../benchmarks/2026-12-22-cpu-stage-self-baseline.md`](../benchmarks/2026-12-22-cpu-stage-self-baseline.md).
It rejected two apparent wins that were smaller than each stage's measured
self-noise.

More stages must be added the same way. Do not attach a metric to a stage until
its probe actually crosses that stage's code boundary.

## Suggested rollout

1. `chat_template`, `tokenize` and `tokenize_cache` - CPU input probes, no GPU
   needed.
2. `prefix_cache_lookup` - CPU block-hash microbenchmark plus exact cached
   tokens.
3. `batch_build` - persistent scheduler state with an exact plan trace;
   `decode_step_schedule` remains the next host step-time probe.
4. `prefill_qkv_projection`, `prefill_attention`, `decode_qkv_attention` -
   GPU kernel probes using backend profiling hooks.
5. `prefill_collectives` and `decode_collectives` - communication probes.
6. `decode_detokenize` and `decode_stream` - output pipeline probes.
7. End-to-end SLO goodput - only after the per-stage budget improves.

The end-to-end result is a consequence of stage-local wins, not a substitute
for them. At the same time, a local win is not accepted if it regresses the
measured end-to-end SLO.
