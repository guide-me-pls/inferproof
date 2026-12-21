# Changelog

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
