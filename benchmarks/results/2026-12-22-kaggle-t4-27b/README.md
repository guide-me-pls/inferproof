# Qwen3.8-27B INT4 on Kaggle T4 x2

Raw runner output downloaded from the Kaggle notebook on 2026-12-22.

| File | Configuration | SHA-256 |
|---|---|---|
| `qwen3.8-27b-int4-force-first.json` | TP=2, `VLLM_TRITON_FORCE_FIRST_CONFIG=1` | `450ce90215f282f2f52ad873eaf4cd34cf4abede28389de7798aa2705d4956a5` |
| `qwen3.8-27b-int4-default-autotune-warm-cache.json` | TP=2, default autotune after the force-first run warmed Triton's disk cache | `eac5348704a9df23d12fd5412c37f497b9324692d05a8128f360a90b8b7c8d5a` |

The default-autotune file is not a cold-start measurement. All six output
token-id sequences match the force-first file; both runs pass 5/6 deterministic
quality checks. See
[`../../2026-12-22-qwen3.8-27b-t4-triton-autotune.md`](../../2026-12-22-qwen3.8-27b-t4-triton-autotune.md).
