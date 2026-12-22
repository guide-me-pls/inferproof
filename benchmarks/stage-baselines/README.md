# Stage self-baselines

Store the last accepted `stage_eval` for each code-anchored stage here.

Before comparing a code change, create a noise calibration from at least three
unchanged-code runs. The candidate threshold is raised above the observed
self-noise:

```bash
inferproof stage-calibrate \
  --runs run-1.json run-2.json run-3.json \
  --out benchmarks/stage-noise/<stage_id>.json
```

Promotion is manual and gated:

```bash
inferproof stage-promote \
  --comparison results/stage-comparison.json \
  --candidate results/stage-candidate.json \
  --baseline benchmarks/stage-baselines/<stage_id>.json
```

The command refuses to overwrite a baseline unless the candidate has identical
correctness, workload, environment, code paths and sample ids, and its p50
improves without exceeding the configured p95 regression limit.

A baseline is not a vendor claim and not an inter-model comparison. It is the
same stage's last accepted self-measurement.

When the measured code-path set changes, preserve the old document under
`history/`, re-run the unchanged code, and record the scope migration. Do not
rewrite old evidence or compare across the two path sets.
