# Qwen3.8-27B INT4 prefix-cache comparison

Raw Kaggle T4 x2 result downloaded 2026-12-22.

- File: `prefix-cache-qwen3.8-27b-int4.json`
- SHA-256: `38ffc4f0a217b6d88586cd57f5f038b44abb2017d65d1579de91ae11a8029e9c`
- Model: `RedHatAI/Qwen3.8-27B-INT4`
- Backend: vLLM 0.35.0, TP=2, FP16 KV cache, eager mode
- Workload: 1,045-token shared prefix, six questions, 16 forced output tokens
- Result: TTFT p50 after the first request 4.1803 s -> 1.0922 s (3.83x),
  6/6 exact token-id matches

See
[`../../2026-12-22-qwen3.8-27b-int4-capability-speed.md`](../../2026-12-22-qwen3.8-27b-int4-capability-speed.md).
