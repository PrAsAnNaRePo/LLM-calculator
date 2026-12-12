# Catalog snapshot

- **Source:** https://apxml.com/tools/vram-calculator (archived HTML / model directory payload)
- **Snapshot date:** 2026-07-09
- **Models:** 178 entries (177 ApX snapshot + `lfm2-5-8b-a1b`)
- **GPUs:** 118 profiles (NVIDIA consumer/pro/datacenter, AMD, Apple Silicon) + `custom_discrete` / `custom_apple_silicon`
- **Formulas:** https://apxml.com/posts/how-to-calculate-vram-requirements-for-an-llm and API docs at https://apxml.com/docs/calculator

Closed-source WASM engine was not extractable (Cloudflare). Weight / KV / PEFT math follows the published ApX blog examples and API response shape.

## Architecture fills (incomplete rows)

| Slug | Fill | Basis |
|------|------|--------|
| `codestral-2501` | `num_of_params=22.20` | Codestral 25.01 public size |
| `gemma-3n-e2b-it` | 20 heads / 20 KV / d=128, SWA 1024 | ApX model page + Google 3n docs (30L, h=2560) |
| `glm-130b` | 96 heads / 1 KV (MQA) / d=128 | THUDM GLM-130B multi-query convention |
| `sarvam-105b` | `num_key_value_heads=1` | MLA (sizing uses latent dim) |
| `command-a` | layers/hidden/heads filled earlier | Dense GQA-style defaults when raw fields null |
| `lfm2-5-8b-a1b` | Full LFM2.5 MoE hybrid from HF `config.json` | 8.3B/1.5B active, 24L (18 conv + 6 GQA), GQA 32/8/d=64, 32 experts top-4, `num_attention_layers=6` for KV, context 128K |

Normalize rule: if heads missing, **never** use `head_dim = hidden` with `n_q=1` (KV blow-up). Default `head_dim=128`, `n_q = hidden // 128`.
Hybrid attention-only layers: optional catalog field `num_attention_layers` → calculator KV uses that instead of full `num_of_layers`.

## Hardware stats (device panel)

Enriched fields for UI under Device / GPU:

- **NVIDIA:** architecture, compute capability (CUDA GPU table), CUDA cores, tensor cores, mem type, bus width, bandwidth, TDP, FP16 TFLOPS
- **AMD:** architecture (RDNA/CDNA), compute units, stream processors, mem type, bus, bandwidth, TDP
- **Apple:** GPU cores, Neural Engine cores, unified mem type, bandwidth, process

Sources: NVIDIA CUDA GPUs list, TechPowerUp GPU DB / product pages, AMD Instinct/Radeon specs, Apple M-series product pages. Blackwell datacenter SKUs may omit CUDA-core marketing counts (shown as N/A in UI when null).

## Inference activation model (post-fix)

Inference VRAM activations are **workspace only** (decode O(n_seqs·H) + chunked prefill),
not the training form B·S·H·L·K. Full sequence history is accounted in **KV cache**.
GGUF q4_* effective bytes/param slightly above pure bit-width to match real file sizes.
Qwen3 dense small/medium configs refreshed from HuggingFace `config.json` (2026-07).
