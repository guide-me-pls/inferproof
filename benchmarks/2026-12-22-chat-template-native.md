# chat_template architecture: native Qwen3 ChatML renderer

Recorded 2026-12-22 on the local Apple Silicon host.

## Code boundary

The measured stage is:

```text
eval/kaggle_eval.py::_format_prompt
  -> src/inferproof/chat_template.py::format_user_prompt
```

The reference path called `tokenizer.apply_chat_template(...)` for every
request. The candidate path recognizes the pinned Qwen3 template by SHA-256:

```text
a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8
```

For one user message, `add_generation_prompt=True`, and
`enable_thinking=False`, it emits the equivalent ChatML bytes directly:

```text
<|im_start|>user
<prompt><|im_end|>
<|im_start|>assistant
<think>

</think>
```

Any other template, system messages, tools, or thinking mode use the compiled
Jinja path or the public Transformers API. The native fast path fails closed
when the template digest does not match.

## Workload

- model/tokenizer: `Qwen/Qwen3-0.6B`;
- fixed six-task prompt file;
- 9 measured samples per task, 54 samples total;
- 3 warmups per task;
- Transformers 5.22.0 / Tokenizers 0.23.3;
- `chat_template` workload digest
  `cdedb36fa1d2dac34546bbb4a798e266049a3e8ffa140a70f09cf786e0e035a4`.

## Correctness

The rendered-prompt artifact SHA-256 is identical before and after:

```text
f96ce695315bfa0b8dbcdea5358f186975be4a6fc577d7fa1cf357c819ad833d
```

The stage comparison therefore passes its exact artifact gate.

## Performance

| Metric | Transformers path | Native path | Change |
|---|---:|---:|---:|
| p50 | 15.333 us | 2.208 us | -85.60%, 6.94x |
| p95 | 22.959 us | 2.667 us | -88.38% |
| rendered prompts/s | 58,221 | 442,772 | +660.5% |
| correctness artifact | reference | identical | pass |

The pre-optimization self-noise calibration measured 10.84% p50 noise and
recommended a 16.27% minimum gain. The candidate clears that threshold by a
wide margin.

The optimized four-run calibration is much tighter:

| Metric | Optimized path |
|---|---:|
| p50 values | 2.208, 2.166, 2.208, 2.208 us |
| p50 noise | 1.94% |
| p95 noise | 6.47% |
| calibrated min gain | 2.91% |

## Instrumentation migration

The original accepted baseline listed only
`eval/kaggle_eval.py::_format_prompt` as its code path. The implementation
actually owns `src/inferproof/chat_template.py::format_user_prompt`, so the
baseline path set was incomplete. Adding the missing path after the accepted
comparison changes the measurement scope; it must not be silently mixed with
the old baseline.

The pre-migration files are preserved as:

- `benchmarks/stage-baselines/history/chat_template-v1.json`
- `benchmarks/stage-noise/chat_template-v1.json`

The current baseline was re-measured at revision `40c7196` with both code paths
listed. Its four p50 values were `2.250, 2.291, 2.166, 2.167 us`; the resulting
noise was 5.77% p50 and 42.02% p95, with an 8.66% minimum gain. A comparison of
two unchanged runs under that calibration was `unchanged` (`+1.82%` p50,
`-1.03%` p95), confirming that the re-baseline did not create an artificial
win. The rendered-prompt artifact remained identical.

This migration is an instrumentation correction, not a new performance claim.
The original 6.94x comparison remains the historical before/after evidence.

## Scope

This is a **stage-local** improvement of chat-template string construction. It
does not yet claim a fixed end-to-end TTFT improvement; that depends on the
prompt length distribution, tokenizer cost, queueing and model prefill share.

## Evidence

- `benchmarks/stage-comparisons/chat-template-native.json`
- `benchmarks/stage-baselines/chat_template.json`
- `benchmarks/stage-noise/chat_template.json`
- `benchmarks/stage-comparisons/chat-template-instrumentation-negative-control.json`

## Reversal

Reject or disable the native path if:

- the tokenizer template digest differs;
- any rendered prompt SHA differs;
- system messages, tools, or thinking mode are requested;
- a repeat loses the calibrated p50 gain or regresses p95 beyond the noise
  threshold.
