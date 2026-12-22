# Stage self-noise calibrations

These files are generated from at least three unchanged-code stage eval runs.
They record the observed p50/p95 variation and the conservative thresholds used
by `inferproof stage-compare`.

Current calibrations:

| Stage | p50 noise | p95 noise | Minimum accepted p50 gain |
|---|---:|---:|---:|
| `chat_template` | 1.94% | 6.47% | 2.91% |
| `tokenize` | 18.74% | 21.80% | 28.11% |
| `tokenize-call-50` | 9.65% | 5.67% | 14.48% |
| `tokenize-batch` | 2.54% | 22.17% | 3.81% |

The `chat_template` calibration is for revision `51673ef` and the accepted
native path. The earlier 10.84% noise calibration and its negative control are
recorded in `benchmarks/2026-12-22-cpu-stage-self-baseline.md`.

They were measured with Transformers 5.22.0 and Tokenizers 0.23.3.
Re-calibrate after changing host, runtime, model/tokenizer revision or probe
code.
