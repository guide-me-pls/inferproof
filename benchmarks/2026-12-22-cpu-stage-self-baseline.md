# CPU stage self-baselines and noise rejection

Recorded 2026-12-22 on the local Apple Silicon host. These are real stage-local
measurements, not synthetic results.

This note records the **pre-optimization** calibration and negative control.
After the accepted native ChatML optimization, the current `chat_template`
baseline and noise profile are recorded in
[`2026-12-22-chat-template-native.md`](2026-12-22-chat-template-native.md).
The current baseline also adds
`src/inferproof/chat_template.py::format_user_prompt` to the measured code-path
set; the pre-migration files are retained under
`benchmarks/stage-baselines/history/` and `benchmarks/stage-noise/`.

## Purpose

The first code-anchored stage eval probes cover:

- `chat_template`: `eval/kaggle_eval.py::_format_prompt`;
- `tokenize`: `eval/stage_probe.py::_tokenize_prompt`.

Each run uses the fixed six-task workload, nine measured repetitions per task
and three warmups. The correctness artifact is a SHA-256 over the rendered
prompts or token ids.

## Unchanged-code runs

Four runs used code revision `dc6d82a`.

| Stage | Run p50 values | Max pairwise p50 noise | Calibrated min gain |
|---|---|---:|---:|
| `chat_template` | 15.333, 14.208, 14.208, 13.833 us | 10.84% | 16.27% |
| `tokenize` | 46.209, 40.250, 39.750, 38.917 us | 18.74% | 28.11% |

The spread is real CPU frequency and scheduling noise. A single comparison
against the first run is not trustworthy.

## Negative control

A later unchanged run appeared to improve both stages:

| Stage | Apparent p50 delta | Self-noise gate | Decision |
|---|---:|---:|---|
| `chat_template` | -7.34% | 16.27% | unchanged |
| `tokenize` | -12.90% | 28.11% | unchanged |

Correctness passed because the stage artifacts were identical, but the
performance change stayed inside the stage's measured self-noise. Neither
candidate was promoted.

This is the required behavior: **same code cannot become an optimization just
because one run was faster.**

## Evidence

- `benchmarks/stage-baselines/history/chat_template-v1.json`
- `benchmarks/stage-baselines/tokenize.json`
- `benchmarks/stage-noise/chat_template-v1.json`
- `benchmarks/stage-noise/tokenize.json`
- `benchmarks/stage-comparisons/chat_template-negative-control.json`
- `benchmarks/stage-comparisons/tokenize-negative-control.json`

## Reversal

Re-run calibration when the CPU, Python, tokenizer or tokenizer revision
changes. A future stage probe should use enough warmup and interleaving to
reduce this noise; until then, the calibrated threshold remains conservative.
