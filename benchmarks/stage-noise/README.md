# Stage self-noise calibrations

These files are generated from at least three unchanged-code stage eval runs.
They record the observed p50/p95 variation and the conservative thresholds used
by `inferproof stage-compare`.

Current calibrations:

| Stage | p50 noise | p95 noise | Minimum accepted p50 gain |
|---|---:|---:|---:|
| `chat_template` | 10.84% | 59.37% | 16.27% |
| `tokenize` | 18.74% | 21.80% | 28.11% |

They were measured on `dc6d82a` with Transformers 5.22.0 and Tokenizers 0.23.3.
Re-calibrate after changing host, runtime, model/tokenizer revision or probe
code.
