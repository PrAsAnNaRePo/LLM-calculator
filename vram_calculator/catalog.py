"""Load frozen model and GPU catalogs."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=1)
def load_models() -> list[dict[str, Any]]:
    path = DATA_DIR / "models.json"
    models = json.loads(path.read_text(encoding="utf-8"))
    for m in models:
        _normalize_model(m)
    return models


@lru_cache(maxsize=1)
def load_gpus() -> list[dict[str, Any]]:
    path = DATA_DIR / "gpus.json"
    return json.loads(path.read_text(encoding="utf-8"))


def get_model(key: str) -> dict[str, Any]:
    key = key.lower().strip()
    # API docs use llama-3-8b-instruct; catalog uses llama-3-8b
    aliases = {
        "llama-3-8b-instruct": "llama-3-8b",
        "llama-3.1-8b-instruct": "llama-3-1-8b",
        "llama-3.1-70b-instruct": "llama-3-1-70b",
        "llama-3.1-405b-instruct": "llama-3-1-405b",
    }
    key = aliases.get(key, key)
    for m in load_models():
        if m["slug"] == key or m.get("key") == key:
            return m
    raise KeyError(f"Unknown model: {key}")


def get_gpu(key: str) -> dict[str, Any]:
    key = key.lower().strip()
    for g in load_gpus():
        if g["key"] == key:
            return g
    raise KeyError(f"Unknown GPU: {key}")


def _normalize_model(m: dict[str, Any]) -> None:
    """Fill derived architecture fields used by the calculator.

    Critical: never invent head_dim = full hidden_size with n_q=1 when heads are
    missing — that overestimates KV by treating the whole hidden state as one head.
    Prefer head_dim=128 and n_q = hidden // head_dim (common transformer default).
    """
    try:
        m["params"] = float(m.get("num_of_params") or 0) * 1e9
    except (TypeError, ValueError):
        m["params"] = 0.0

    hidden = int(m.get("hidden_dim_size") or 0)
    raw_heads = m.get("num_attention_heads")
    head_dim = m.get("attention_head_dim")

    if head_dim:
        head_dim = int(head_dim)
    elif hidden and raw_heads:
        head_dim = max(1, hidden // int(raw_heads))
    else:
        # Standard transformer head width when catalog omits both
        head_dim = 128

    if raw_heads:
        n_q = int(raw_heads)
    elif hidden and head_dim:
        n_q = max(1, hidden // head_dim)
    else:
        n_q = 1

    m["head_dim"] = int(head_dim)
    # Keep inferred heads available for resolve_kv_heads / UI
    if m.get("num_attention_heads") is None and n_q > 1:
        m["num_attention_heads"] = n_q

    n_kv = m.get("num_key_value_heads")
    if n_kv is None:
        attn = (m.get("attention_structure") or "mha").lower()
        if attn == "mqa":
            n_kv = 1
        elif attn in ("gqa", "dsa"):
            n_kv = max(1, n_q // 4)
        elif attn == "mla":
            # Compressed latent — N_kv unused for sizing; keep 1 for display
            n_kv = 1
        else:
            # True MHA default when field missing
            n_kv = n_q
    m["num_kv_heads"] = int(n_kv)

    layers = m.get("num_of_layers")
    m["num_layers"] = int(layers or 1)
    m["hidden_size"] = hidden or (m["head_dim"] * n_q)

    # Hybrid models (e.g. LFM2.5: 18 conv + 6 GQA) only keep KV on attention layers
    attn_layers = m.get("num_attention_layers") or m.get("num_kv_layers")
    if attn_layers is not None:
        try:
            m["num_kv_layers"] = max(1, int(attn_layers))
        except (TypeError, ValueError):
            m["num_kv_layers"] = m["num_layers"]
    else:
        m["num_kv_layers"] = m["num_layers"]

    # MoE expert params (billions) if present
    try:
        exp = m.get("num_of_expert_params")
        m["expert_params"] = float(exp) * 1e9 if exp not in (None, "", "null") else None
    except (TypeError, ValueError):
        m["expert_params"] = None

    m["is_moe"] = (m.get("architecture") or "dense").lower() == "moe"
    m["attn"] = (m.get("attention_structure") or "mha").lower()
