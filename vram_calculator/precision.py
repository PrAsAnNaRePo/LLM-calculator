"""Weight and KV-cache precision → bytes-per-element tables."""

from __future__ import annotations

# Effective bytes per parameter for weight storage.
# GGUF q-quants are slightly above pure bit-width because embeddings / output
# heads are often kept at higher precision and files include metadata
# (e.g. Qwen3-4B Q4_0 GGUF ≈ 2.38 GB vs pure 4-bit 2.0 GB → ~0.595 B/param).
WEIGHT_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.55,  # packed 4-bit + practical packing overhead
    "q8": 1.05,
    "q8_0": 1.05,
    "q6_k": 0.80,
    "q5_k_m": 0.70,
    "q5_0": 0.68,
    "q4_k_m": 0.60,
    "q4_0": 0.595,  # matches typical Q4_0 GGUF size / param count
    "q4_k_s": 0.58,
    "q3_k_m": 0.45,
    "q2_k": 0.35,
    "nf4": 0.55,
    "gptq_4": 0.55,
    "awq_4": 0.55,
}

# KV cache element size (apxml: fp16/fp8/int8/int4)
KV_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


def weight_bytes(quant: str) -> float:
    key = (quant or "fp16").lower().strip()
    if key not in WEIGHT_BYTES:
        raise ValueError(f"Unknown weight quantization: {quant}")
    return WEIGHT_BYTES[key]


def kv_bytes(quant: str) -> float:
    key = (quant or "fp16").lower().strip()
    if key not in KV_BYTES:
        raise ValueError(f"Unknown KV cache quantization: {quant}")
    return KV_BYTES[key]


WEIGHT_QUANT_OPTIONS = list(WEIGHT_BYTES.keys())
KV_QUANT_OPTIONS = ["fp16", "bf16", "fp8", "int8", "int4"]
