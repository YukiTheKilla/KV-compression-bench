# KV-compression-bench

This project benchmarks KV-cache formats and attention backends for `Qwen/Qwen3.5-0.8B` on vLLM 0.34

## Things to do:
Descriptive statistics. Hypotheses about reducing VRAM without compromising quality. Correlation between cache size, VRAM, and quality. VRAM regression ~ length/compression. Degradation classification. VRAM/latency dynamics.

## Used configurations list

| Configuration | vLLM server flags |
| --- | --- |
| TA | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=bfloat16` |
| --- | --- |
| TA_fp8 | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=fp8` |
| TA_fp8_pth | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=fp8_per_token_head` |
| TA_int8_pth | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=int8_per_token_head` |
| TA_int4_pth | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=int4_per_token_head` |
| --- | --- |
| TQ_K8V4 | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_k8v4` |
| TQ_K3V4 | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_k3v4_nc` |
| TQ_4bit | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_4bit_nc` |
| TQ_3bit | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_3bit_nc` |