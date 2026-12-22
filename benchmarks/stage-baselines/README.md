# Stage self-baselines

Store the last accepted `stage_eval` for each code-anchored stage here.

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
