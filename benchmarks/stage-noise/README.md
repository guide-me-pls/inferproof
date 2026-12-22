# Stage self-noise calibrations

These files are generated from at least three unchanged-code stage eval runs.
They record the observed p50/p95 variation and the conservative thresholds used
by `inferproof stage-compare`.

Current calibrations:

| Stage | p50 noise | p95 noise | Minimum accepted p50 gain |
|---|---:|---:|---:|
| `chat_template` | 5.77% | 42.02% | 8.66% |
| `prefix_cache_lookup` | 6.36% | 0.52% | 9.54% |
| `tokenize` | 18.74% | 21.80% | 28.11% |
| `tokenize_cache` | 34.48% | 52.90% | 51.72% |
| `tokenize-call-50` | 9.65% | 5.67% | 14.48% |
| `tokenize-batch` | 2.54% | 22.17% | 3.81% |

The current `chat_template` calibration is for revision `40c7196` and includes
both `eval/kaggle_eval.py::_format_prompt` and
`src/inferproof/chat_template.py::format_user_prompt` in the measured scope.
The pre-migration calibration is preserved as `chat_template-v1.json`; the
earlier 10.84% noise calibration and its negative control are recorded in
`benchmarks/2026-12-22-cpu-stage-self-baseline.md`.

`tokenize_cache` is calibrated on the cache-disabled path. Its high CPU
self-noise is why a candidate must clear a 51.72% p50 gain, not merely look
faster in one run.

They were measured with Transformers 5.22.0 and Tokenizers 0.23.3.
Re-calibrate after changing host, runtime, model/tokenizer revision or probe
code.
