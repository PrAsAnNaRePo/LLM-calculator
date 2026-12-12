# LLM VRAM Calculator

Local clone of the [ApX Machine Learning VRAM calculator](https://apxml.com/tools/vram-calculator) feature set: **inference** and **fine-tuning** memory estimates with model/GPU catalogs, breakdowns, and speed/power heuristics.

## Features

- **Inference:** weight quant, KV-cache quant, batch size, sequence length, concurrent users, multi-GPU, interconnect, pipeline/tensor parallelism, prefix caching, continuous batching, CPU/NVMe offloading
- **Fine-tuning:** full / LoRA / QLoRA, LoRA rank, gradient accumulation, dataset size & epochs, flash attention / gradient checkpointing / 8-bit optimizer
- **Results:** % VRAM, GB used, memory status (`okay` → `insufficient`), component breakdown, tok/s, TTFT, throughput, power, cloud cost estimates
- **Catalogs:** 177 models + 118 GPU/Apple Silicon profiles (snapshot of ApX calculator lists; see `data/SNAPSHOT.md`)

## Formulas (ApX blog)

| Component | Formula |
|-----------|---------|
| Weights | `params × bytes_per_param` |
| KV cache | `2 · L · N_kv · D_kv · S · B · C_b` (GQA/MQA/MHA/MLA-aware) |
| Activations | `B · S · H · L · bytes · K` (heuristic K) |
| Inference total | weights + activations + KV + overhead |
| Full FT | + gradients + AdamW optimizer states (≈ 8 bytes/param) |
| LoRA/QLoRA | adapter-only grads/optimizer; QLoRA base at 4-bit |

Worked blog checks: Llama 3 8B FP16 weights = **16 GB**; GQA KV `L=32,N_kv=8,D_kv=128,S=2048,B=4,C_b=2` ≈ **1.07 GB**.

## Quick start

```bash
# from repo root
python -m vram_calculator serve --port 8765
# open http://127.0.0.1:8765/
```

### Docker

```bash
# build + run (foreground)
docker build -t llm-vram-calculator .
docker run --rm -p 8765:8765 llm-vram-calculator

# or compose (background)
docker compose up -d --build
# open http://127.0.0.1:8765/
```

The container listens on `0.0.0.0:8765`. Put a reverse proxy (Caddy/nginx) in front for HTTPS in production.
CLI calculation:

```bash
python -m vram_calculator calc --model llama-3-8b --gpu rtx_4090 --quant fp16 --seq 2048
python -m vram_calculator calc --mode finetuning --model llama-3-8b --method lora --lora-rank 16
python -m vram_calculator list models
python -m vram_calculator list gpus
```

## API (local)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/models` | Model catalog |
| GET | `/api/gpus` | GPU catalog |
| POST | `/api/v1/vram-calculation/inference` | Inference estimate |
| POST | `/api/v1/vram-calculation/finetuning` | Fine-tuning estimate |

Example:

```bash
curl -s http://127.0.0.1:8765/api/v1/vram-calculation/inference \
  -H 'Content-Type: application/json' \
  -d '{"llm_key":"llama-3-8b","gpu_key":"rtx_4090","quantization":"fp16","seq_length":2048,"batch_size":1}'
```

## Tests

```bash
pip install pytest
pytest -q
```

## Notes

- Pixel-perfect ApX branding, auth, Pro WASM, and ads are **not** included.
- **Primary VRAM** (weights, KV, PEFT) follows the [ApX blog](https://apxml.com/posts/how-to-calculate-vram-requirements-for-an-llm).
- **Activations, tok/s, power, rental** are heuristics (not bit-identical to closed WASM).
- Inference simulation is **play-only** and paces by estimated generation speed.
- Catalog snapshot + architecture fills: `data/SNAPSHOT.md`.
