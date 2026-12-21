# Rules for this repository

InferProof exists to produce evidence about inference acceleration.

## Scope

- Work only on inference-time behavior and measurement.
- Do not add pretraining, post-training, fine-tuning, dataset, or training-loop
  features.
- Keep model-quality work out of scope unless it is a correctness guard for an
  inference optimization.

## Evidence

- Every optimization needs a fixed workload and a reproducible command.
- Every performance comparison needs a correctness check against a reference.
- Report TTFT, TPOT, end-to-end latency, output-token throughput, and wall time.
- Preserve raw per-request traces. Do not replace them with backend summaries.
- Record model, revision, backend, device, dtype, workload, and output length.
- Mark synthetic or simulated results as synthetic.

## Measurement

- Derive metrics from timestamped token events, not from vendor averages.
- Count tokens from token ids. Never infer token count from SSE chunk count.
- Use `ignore_eos` or an equivalent fixed-output mode when comparing throughput.
- State whether throughput is per-request, per-batch, or aggregate wall time.
- A faster result with different output tokens is not an acceleration result.
- No optimization is accepted without a reversal condition.

## Code

- Keep the core metric and trace contracts backend-independent.
- Put backend-specific behavior behind `inferproof.backends`.
- Tests must run without a GPU, network, or downloaded model unless explicitly
  marked as an integration test.

