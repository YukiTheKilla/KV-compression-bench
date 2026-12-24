# KV-compression-bench

This project benchmarks KV-cache formats and attention backends for `Qwen/Qwen3.5-0.8B` on vLLM 0.34.0. It examines how context length and configuration affect GPU memory use, latency, and answer quality.

## Configurations

Use one row per run.

| Configuration | vLLM server flags |
| --- | --- |
| FlashInfer | `--attention-backend FLASHINFER` |
| FP8 KV-cache | `--attention-backend FLASHINFER --kv-cache-dtype fp8` |
| Per-token-head INT4 KV-cache | `--attention-backend FLASHINFER --kv-cache-dtype int4_per_token_head` |
| TurboQuant K3/V4 | `--attention-backend FLASHINFER --kv-cache-dtype turboquant_k3v4_nc` |
| FlashAttention-3 | `--attention-backend FLASH_ATTN --attention-config.flash_attn_version=3` |
| FlashAttention-4 | `--attention-backend FLASH_ATTN --attention-config.flash_attn_version=4` |