"""
Pure VRAM calculation engine.

Formulas follow ApX Machine Learning published methodology:
https://apxml.com/posts/how-to-calculate-vram-requirements-for-an-llm

Inference:  VRAM ≈ weights + activations + KV cache + framework overhead
Fine-tune:  + gradients + optimizer states (PEFT reduces trainable set)
KV cache:   2 · L · N_kv · D_kv · S · B · C_b  (MLA uses compressed dim)
"""

from __future__ import annotations

from typing import Any

from .catalog import get_gpu, get_model, load_gpus
from .performance import estimate_inference_perf, estimate_training_perf
from .precision import kv_bytes, weight_bytes

# ApX blog examples use decimal GB (1e9 bytes), e.g. 8e9×2 = 16 GB; KV ≈ 1.07 GB.
BYTES_PER_GB = 1_000_000_000


def bytes_to_gb(n: float) -> float:
    return n / BYTES_PER_GB


def memory_status(pct: float) -> str:
    """ApX memory_status enum thresholds."""
    if pct > 100:
        return "insufficient"
    if pct > 90:
        return "very_high"
    if pct > 75:
        return "high"
    if pct > 50:
        return "moderate"
    return "okay"


def resolve_gpu_memory(gpu_key: str, custom_vram: float | None, num_gpus: int) -> tuple[float, dict]:
    gpu = get_gpu(gpu_key)
    if gpu_key in ("custom_discrete", "custom_apple_silicon"):
        if custom_vram is None or custom_vram <= 0:
            raise ValueError("custom_vram required for custom GPU keys")
        per = float(custom_vram)
    else:
        per = float(gpu["memory"])
    return per * max(1, int(num_gpus)), gpu


def weight_memory_bytes(params: float, quant: str) -> float:
    """Model weight VRAM in bytes. params is absolute parameter count."""
    return params * weight_bytes(quant)


def resolve_kv_heads(model: dict[str, Any]) -> tuple[int, int]:
    """
    Return (N_kv, D_kv) for KV cache sizing.

    Prefer explicit catalog `num_key_value_heads` / `num_kv_heads` when present.
    Many models are labeled "mha" in the ApX catalog but ship GQA-style N_kv < N_q
    (e.g. command-r 64Q/8KV, chatglm2-6b 32Q/2KV) — overwriting to N_q would
    overestimate KV by N_q/N_kv.

    Defaults only when the field is missing:
      MHA → N_kv = N_q
      MQA → N_kv = 1
      GQA/DSA → N_kv ≈ N_q/4
    MLA always uses a compressed latent dim (not full head count).
    """
    attn = model.get("attn") or "mha"
    n_q = int(model.get("num_attention_heads") or model.get("num_kv_heads") or 1)
    d_kv = int(model.get("head_dim") or 128)
    hidden = int(model.get("hidden_size") or d_kv * max(1, n_q))

    # Explicit catalog KV head count (set by catalog._normalize_model)
    catalog_n_kv = model.get("num_kv_heads")
    if catalog_n_kv is None and model.get("num_key_value_heads") is not None:
        catalog_n_kv = model.get("num_key_value_heads")
    has_explicit_kv = catalog_n_kv is not None

    if attn == "mla":
        # Multi-head Latent Attention: cache is compressed.
        # Effective elements per layer ≈ 2 * d_c with d_c ~ min(512, hidden/4)
        n_kv = 1
        d_kv = min(512, max(128, hidden // 4))
    elif attn == "mqa":
        n_kv = 1
    elif has_explicit_kv:
        # Trust catalog for mha/gqa/dsa — including "mha" labels with N_kv != N_q
        n_kv = int(catalog_n_kv)
    elif attn == "mha":
        n_kv = n_q
    else:
        # gqa / dsa without catalog field
        n_kv = max(1, n_q // 4)

    return max(1, n_kv), max(1, d_kv)


def sliding_window_info(model: dict[str, Any]) -> dict[str, Any]:
    """
    Hybrid sliding-window attention (Gemma-style): a fraction of layers use
    window W; remaining layers keep full context. ApX shows e.g.
    "Sliding Window: 512 (83.3% LAYERS)".
    """
    window = model.get("sliding_window_size")
    uses = bool(model.get("uses_sliding_window")) or (window is not None and int(window or 0) > 0)
    try:
        window_i = int(window) if window is not None else 0
    except (TypeError, ValueError):
        window_i = 0
    if not uses or window_i <= 0:
        return {
            "enabled": False,
            "window": 0,
            "layer_fraction": 0.0,
            "layer_pct": 0.0,
        }
    # Explicit fraction if present; else Gemma-style ~5/6 of layers (≈83.3%)
    frac = model.get("sliding_window_layer_fraction")
    if frac is None:
        frac = 5.0 / 6.0
    frac = min(1.0, max(0.0, float(frac)))
    return {
        "enabled": True,
        "window": window_i,
        "layer_fraction": frac,
        "layer_pct": round(frac * 100.0, 1),
    }


def effective_kv_seq_length(seq_length: int, model: dict[str, Any]) -> float:
    """Effective sequence length for KV cache under hybrid SWA."""
    seq = max(1, int(seq_length))
    info = sliding_window_info(model)
    if not info["enabled"]:
        return float(seq)
    w = info["window"]
    f = info["layer_fraction"]
    # SWA layers: min(S, W); full-attn layers: S
    return f * min(seq, w) + (1.0 - f) * seq


def kv_cache_bytes(
    *,
    num_layers: int,
    n_kv: int,
    d_kv: int,
    seq_length: int | float,
    batch_size: int,
    concurrent_users: int,
    kv_quant: str,
    enable_prefix_caching: bool = False,
    shared_prefix_ratio: float = 0.0,
    enable_continuous_batching: bool = False,
) -> float:
    """
    VRAM_kv ≈ 2 · L · N_kv · D_kv · S · B · C_b

    Concurrent users scale the effective batch for KV (each user needs its own cache),
    unless continuous batching packs them more efficiently.
    Prefix caching reduces the non-shared portion across users.
    `seq_length` may be a SWA-adjusted effective length (float).
    """
    c_b = kv_bytes(kv_quant)
    users = max(1, int(concurrent_users))
    batch = max(1, int(batch_size))
    seq = max(1.0, float(seq_length))
    L = max(1, int(num_layers))

    if enable_continuous_batching and users > 1:
        # Shared micro-batching: effective concurrent sequences ≈ min(users, batch * 2)
        effective_batch = min(users, batch * 2)
    else:
        effective_batch = batch * users

    base = 2.0 * L * n_kv * d_kv * seq * effective_batch * c_b

    if enable_prefix_caching and users > 1 and shared_prefix_ratio > 0:
        # Shared prefix stored once; unique suffix per user
        r = min(1.0, max(0.0, float(shared_prefix_ratio)))
        shared = 2.0 * L * n_kv * d_kv * seq * r * batch * c_b
        unique = 2.0 * L * n_kv * d_kv * seq * (1.0 - r) * effective_batch * c_b
        return shared + unique

    return base


def activation_bytes(
    *,
    batch_size: int,
    seq_length: int | float,
    hidden_size: int,
    num_layers: int,
    act_bytes: float = 2.0,
    mode: str = "inference",
    flash_attention: bool = True,
    sliding_window: bool = False,
    gradient_checkpointing: bool = False,
    concurrent_users: int = 1,
) -> float:
    """
    Peak activation / workspace memory.

    Training (fine-tune): classic rough form from the ApX blog
      B · S · H · L · bytes · K
    with a large K (checkpointing reduces K).

    Inference: history lives in the **KV cache**, not activations.
    Serving stacks (llama.cpp, vLLM, etc.) keep a small working set:
      - decode: O(n_seqs · H) workspace (current token + MLP intermediates)
      - prefill: chunked, O(n_seqs · chunk · H), not O(n_seqs · S · H · L)
    Using the full training formula for inference overstated VRAM by ~50–100×
    at long context (e.g. 4B @ 16k → tens of GB of fake "activations").
    """
    B = max(1, int(batch_size))
    seq = max(1.0, float(seq_length))
    H = max(1, int(hidden_size))
    L = max(1, int(num_layers))
    users = max(1, int(concurrent_users))

    if mode == "inference":
        # Concurrent sequences that may hold workspace at once
        n_seqs = B * users
        # Decode workspace: residual + SwiGLU-style intermediates (~4H) × a few buffers
        decode_b = n_seqs * H * act_bytes * 32.0
        # Chunked prefill peak (common engines chunk to ~512–2048 tokens)
        chunk = min(seq, 2048.0)
        # ~2 layers in flight × ~4× expansion; flash-attn avoids S×S materialization
        layer_factor = 6.0 if (flash_attention or sliding_window) else 12.0
        prefill_b = n_seqs * chunk * H * act_bytes * layer_factor
        # Allocator scratch / fused-kernel temps
        scratch_b = n_seqs * H * act_bytes * 16.0 + 0.05 * BYTES_PER_GB
        return max(decode_b, prefill_b) + scratch_b

    # Training / fine-tuning: blog-style full forward activation estimate
    K = 18.0 if not gradient_checkpointing else 6.0
    if flash_attention:
        K *= 0.7
    return B * seq * H * L * act_bytes * K


def framework_overhead_bytes(weight_b: float, mode: str = "inference") -> float:
    """CUDA context, cuBLAS workspace, allocator fragmentation."""
    # ~0.8–1.5 GB base is typical; scale slightly with model size
    base = 0.8 * BYTES_PER_GB if mode == "inference" else 1.2 * BYTES_PER_GB
    return base + 0.02 * weight_b


def multi_gpu_overhead_bytes(total_payload: float, num_gpus: int, interconnect: str | None) -> float:
    if num_gpus <= 1:
        return 0.0
    # Communication buffers scale with shards
    factor = 0.05
    if interconnect:
        ic = interconnect.lower()
        if "nvlink" in ic:
            factor = 0.03
        elif "infiniband" in ic:
            factor = 0.04
        elif "pcie" in ic:
            factor = 0.08
        elif "ethernet" in ic:
            factor = 0.1
    return total_payload * factor * (1 + 0.1 * (num_gpus - 1))


def lora_trainable_params(model: dict[str, Any], rank: int) -> float:
    """
    Approximate LoRA params: 2 * rank * (in + out) per adapted matrix.
    Typical adapters on q/k/v/o + 2 MLP matrices per layer.
    """
    rank = max(1, int(rank))
    L = int(model.get("num_layers") or 1)
    H = int(model.get("hidden_size") or 4096)
    # 4 attention projections + 2 FFN (gate/up or up/down) style adapters
    matrices_per_layer = 6
    # each LoRA: A is (in × r), B is (r × out); for square H×H → 2*H*r
    per = matrices_per_layer * 2 * H * rank
    return float(L * per)


def _breakdown(parts: dict[str, float]) -> list[dict[str, float | str]]:
    total = sum(parts.values()) or 1.0
    out = []
    for label, size in parts.items():
        if size <= 0:
            continue
        out.append(
            {
                "label": label,
                "size_gb": round(bytes_to_gb(size), 4),
                "value": round(100.0 * size / total, 2),
            }
        )
    return out


def calculate_inference(
    *,
    llm_key: str | None = None,
    model: dict[str, Any] | None = None,
    gpu_key: str = "rtx_4090",
    quantization: str = "fp16",
    kv_cache_quantization: str = "fp16",
    custom_vram: float | None = None,
    num_gpus: int = 1,
    batch_size: int = 1,
    seq_length: int = 2048,
    concurrent_users: int = 1,
    enable_prefix_caching: bool = False,
    shared_prefix_ratio: float = 0.0,
    enable_continuous_batching: bool = False,
    inference_parallelism: str = "pipeline",
    interconnect_type: str | None = None,
    enable_offloading: bool = False,
    offload_target: str | None = None,
    num_offload_layers: int | None = None,
    percentage_offload: float | None = None,
    offload_kv_cache: bool = False,
    gpu_list: list[dict] | None = None,
) -> dict[str, Any]:
    m = model or get_model(llm_key or "llama-3-8b")
    total_vram, gpu = resolve_gpu_memory(gpu_key, custom_vram, num_gpus)

    params = float(m.get("params") or 0)
    if params <= 0:
        raise ValueError(f"Model has no parameter count: {m.get('slug')}")

    layers = int(m.get("num_layers") or 1)
    # Hybrid architectures (LFM conv+GQA, etc.): only attention layers hold KV
    kv_layers = int(m.get("num_kv_layers") or layers)
    hidden = int(m.get("hidden_size") or 4096)
    n_kv, d_kv = resolve_kv_heads(m)
    swa = sliding_window_info(m)
    eff_seq = effective_kv_seq_length(seq_length, m)

    # MoE weight split (shared + experts) when expert_params known
    w_bytes = weight_bytes(quantization)
    if m.get("is_moe") and m.get("expert_params"):
        expert_p = float(m["expert_params"])
        shared_p = max(0.0, params - expert_p)
        shared_b = shared_p * w_bytes
        expert_b = expert_p * w_bytes
        weights_b = shared_b + expert_b
        weight_parts = {
            "Shared Weights": shared_b,
            "Expert Weights": expert_b,
        }
    else:
        weights_b = params * w_bytes
        weight_parts = {"Base Model Weights": weights_b}

    # Layer offloading reduces weight residency
    offloaded_b = 0.0
    offload_frac = 0.0
    if enable_offloading:
        if num_offload_layers is not None and layers > 0:
            offload_frac = min(1.0, max(0.0, num_offload_layers / layers))
        elif percentage_offload is not None:
            offload_frac = min(
                1.0,
                max(0.0, percentage_offload if percentage_offload <= 1 else percentage_offload / 100.0),
            )
        offloaded_b = weights_b * offload_frac
        weights_b *= 1.0 - offload_frac
        for k in list(weight_parts.keys()):
            weight_parts[k] *= 1.0 - offload_frac

    kv_b = kv_cache_bytes(
        num_layers=kv_layers,
        n_kv=n_kv,
        d_kv=d_kv,
        seq_length=eff_seq,
        batch_size=batch_size,
        concurrent_users=concurrent_users,
        kv_quant=kv_cache_quantization,
        enable_prefix_caching=enable_prefix_caching,
        shared_prefix_ratio=shared_prefix_ratio,
        enable_continuous_batching=enable_continuous_batching,
    )
    if enable_offloading and offload_kv_cache:
        offloaded_b += kv_b
        kv_b = 0.0
        # KV on host DRAM/NVMe is a large bandwidth tax for decode
        offload_frac = min(1.0, offload_frac + 0.35)

    # FlashAttention flag when set; SWA also avoids materializing full S×S attn
    flash = m.get("uses_flash_attention")
    if flash is None:
        flash = True
    else:
        flash = bool(flash)

    # Inference activations = decode/prefill workspace only (not full B·S·H·L).
    act_b = activation_bytes(
        batch_size=batch_size,
        seq_length=seq_length,
        hidden_size=hidden,
        num_layers=layers,
        act_bytes=2.0,
        mode="inference",
        flash_attention=flash,
        sliding_window=swa["enabled"],
        concurrent_users=concurrent_users,
    )
    overhead_b = framework_overhead_bytes(weights_b, mode="inference")

    payload = weights_b + kv_b + act_b + overhead_b
    multi_b = multi_gpu_overhead_bytes(payload, num_gpus, interconnect_type)
    # Pipeline vs tensor: tensor needs slightly more activation replicas
    if num_gpus > 1 and (inference_parallelism or "").lower() == "tensor":
        multi_b += act_b * 0.15 * (num_gpus - 1) / num_gpus

    parts: dict[str, float] = {}
    parts.update(weight_parts)
    parts["KV Cache"] = kv_b
    parts["Activations"] = act_b
    parts["Framework Overhead"] = overhead_b
    if multi_b > 0:
        parts["Multi-GPU Overhead"] = multi_b

    total_b = sum(parts.values())
    vram_usage = bytes_to_gb(total_b)
    pct = (vram_usage / total_vram) * 100.0 if total_vram > 0 else 0.0
    status = memory_status(pct)

    static_shared = bytes_to_gb(weights_b + overhead_b)
    per_user = bytes_to_gb(kv_b + act_b) / max(1, concurrent_users)

    perf = estimate_inference_perf(
        gpu=gpu,
        num_gpus=num_gpus,
        params=params,
        active_params=_active_params(m),
        weight_bytes_per=weight_bytes(quantization),
        batch_size=batch_size,
        seq_length=seq_length,
        concurrent_users=concurrent_users,
        vram_usage_gb=vram_usage,
        total_vram_gb=total_vram,
        is_moe=bool(m.get("is_moe")),
        offload_fraction=offload_frac,
        offload_target=offload_target if enable_offloading else None,
    )

    # System RAM estimate when offloading
    system_ram = 8.0 + bytes_to_gb(offloaded_b) * 1.2
    if enable_offloading and offload_target == "nvme":
        system_ram = max(8.0, system_ram * 0.5)

    power = float(gpu.get("tdp_w") or 300) * num_gpus * (0.55 + 0.35 * min(1.0, pct / 100.0))

    details = {k: round(bytes_to_gb(v), 4) for k, v in parts.items() if v > 0}

    # Latency profile label (ApX-style)
    if concurrent_users <= 1 and batch_size <= 1:
        profile = "Optimized for Lowest Latency"
    elif batch_size >= 4 or concurrent_users >= 4:
        profile = "Optimized for Throughput"
    else:
        profile = "Balanced"

    pos_emb = (m.get("position_embedding") or "rope")
    if isinstance(pos_emb, str):
        pos_emb = pos_emb.upper() if pos_emb.lower() in ("rope", "alibi", "absolute") else pos_emb

    return {
        "vram_usage": round(vram_usage, 4),
        "vram_percentage": round(min(pct, 9999.0), 2),
        "actual_vram_percentage": round(pct, 2),
        "memory_status": status,
        "static_shared_memory": round(static_shared, 4),
        "per_user_memory": round(per_user, 4),
        "estimated_latency_tps": perf["tok_per_sec"] if status != "insufficient" else None,
        "estimated_throughput_tps": perf["throughput_tps"] if status != "insufficient" else None,
        "per_user_tps": perf["per_user_tps"] if status != "insufficient" else None,
        "ms_per_token": perf["ms_per_token"] if status != "insufficient" else None,
        "tftt": perf["ttft_ms"] if status != "insufficient" else None,
        "estimated_system_ram_required": round(system_ram, 2),
        "offloaded_memory": round(bytes_to_gb(offloaded_b), 4),
        "estimated_power_draw": round(power, 1),
        "estimated_cloud_cost_per_hour": round(
            float(gpu.get("cloud_cost_per_hour") or 0) * num_gpus, 3
        ),
        "memory_details": details,
        "memory_breakdown": _breakdown(parts),
        "total_gpu_memory_gb": round(total_vram, 2),
        "model_slug": m.get("slug"),
        "model_name": m.get("name"),
        "attention_structure": m.get("attn"),
        "position_embedding": pos_emb,
        "quantization": quantization,
        "kv_cache_quantization": kv_cache_quantization,
        "sliding_window": swa,
        "profile": profile,
        "gpu_key": gpu_key,
        "gpu_label": gpu.get("label"),
        "num_gpus": num_gpus,
        "batch_size": batch_size,
        "seq_length": seq_length,
        "concurrent_users": concurrent_users,
        "calc_mode": "inference",
        # Debug / test helpers
        "_weights_gb": round(bytes_to_gb(sum(weight_parts.values())), 6),
        "_kv_gb": round(bytes_to_gb(kv_b), 6),
        "_activations_gb": round(bytes_to_gb(act_b), 6),
        "_n_kv": n_kv,
        "_d_kv": d_kv,
        "_eff_seq": round(eff_seq, 2),
    }


def _active_params(m: dict[str, Any]) -> float:
    """Active params for MoE speed estimates (fallback to total)."""
    if m.get("is_moe"):
        # Prefer active experts × expert size if available
        active = m.get("num_of_active_experts")
        total_e = m.get("num_of_experts")
        if active and total_e and m.get("params"):
            # Rough: shared + (active/total)*experts
            if m.get("expert_params"):
                shared = m["params"] - m["expert_params"]
                return shared + m["expert_params"] * (float(active) / float(total_e))
            return m["params"] * (float(active) / float(total_e))
    return float(m.get("params") or 0)


def calculate_finetuning(
    *,
    llm_key: str | None = None,
    model: dict[str, Any] | None = None,
    gpu_key: str = "rtx_4090",
    finetuning_method: str = "lora",
    fine_tuning_quantization: str = "fp16",
    lora_rank: int = 16,
    gradient_accumulation_steps: int = 1,
    batch_size: int = 1,
    seq_length: int = 2048,
    num_samples: int | None = None,
    tokens_per_sample: int | None = None,
    num_epochs: int = 3,
    optimization_config: dict[str, Any] | None = None,
    custom_vram: float | None = None,
    num_gpus: int = 1,
    enable_offloading: bool = False,
    offload_target: str | None = None,
    interconnect_type: str | None = None,
) -> dict[str, Any]:
    m = model or get_model(llm_key or "llama-3-8b")
    total_vram, gpu = resolve_gpu_memory(gpu_key, custom_vram, num_gpus)
    opt = optimization_config or {}
    method = (finetuning_method or "lora").lower()
    params = float(m.get("params") or 0)
    layers = int(m.get("num_layers") or 1)
    hidden = int(m.get("hidden_size") or 4096)

    flash = bool(opt.get("flash_attention", True))
    grad_ckpt = bool(opt.get("gradient_checkpointing", True))
    use_8bit_opt = bool(opt.get("use_8bit_optimizer", False))
    act_offload = bool(opt.get("activation_offloading", False))

    parts: dict[str, float] = {}
    train_precision = fine_tuning_quantization or "fp16"
    train_bpe = weight_bytes(train_precision if method == "full" else "fp16")

    if method == "full":
        weights_b = params * train_bpe
        grads_b = params * train_bpe
        # AdamW FP32 states: 2 × 4 bytes per trainable param
        opt_bytes_per = 1.0 if use_8bit_opt else 8.0
        opt_b = params * opt_bytes_per
        parts["Base Model Weights"] = weights_b
        parts["Gradients"] = grads_b
        parts["Optimizer States"] = opt_b
        trainable = params
    elif method == "lora":
        weights_b = params * weight_bytes("fp16")
        lora_p = lora_trainable_params(m, lora_rank)
        grads_b = lora_p * 2.0  # bf16/fp16 grads
        opt_b = lora_p * (1.0 if use_8bit_opt else 8.0)
        parts["Base Model Weights"] = weights_b
        parts["LoRA Adapters, Optimizer & Gradients"] = lora_p * 2.0 + grads_b + opt_b
        # Also expose for tests
        parts["_lora_only"] = lora_p * 2.0 + grads_b + opt_b
        trainable = lora_p
    elif method == "qlora":
        # 4-bit base + LoRA
        weights_b = params * weight_bytes("nf4")
        lora_p = lora_trainable_params(m, lora_rank)
        grads_b = lora_p * 2.0
        opt_b = lora_p * (1.0 if use_8bit_opt else 8.0)
        qlora_buf = params * 0.05  # dequant / paged buffers heuristic
        parts["Base Model Weights"] = weights_b
        parts["LoRA Adapters, Optimizer & Gradients"] = lora_p * 2.0 + grads_b + opt_b
        parts["QLoRA Buffers"] = qlora_buf
        trainable = lora_p
    else:
        raise ValueError(f"Unknown finetuning_method: {finetuning_method}")

    # Gradient accumulation increases effective batch for activations only slightly
    # (micro-batch = batch_size; accumulation doesn't multiply activation peak much)
    micro_batch = max(1, int(batch_size))
    act_b = activation_bytes(
        batch_size=micro_batch,
        seq_length=seq_length,
        hidden_size=hidden,
        num_layers=layers,
        act_bytes=2.0,
        mode="training",
        flash_attention=flash,
        gradient_checkpointing=grad_ckpt,
    )
    if act_offload:
        act_b *= 0.35
    # Mild scale with accumulation (scratch for grad reduce)
    act_b *= 1.0 + 0.02 * max(0, int(gradient_accumulation_steps) - 1)

    overhead_b = framework_overhead_bytes(parts.get("Base Model Weights", 0), mode="finetuning")
    parts["Activations"] = act_b
    parts["Framework Overhead"] = overhead_b

    # Remove internal-only keys from sum
    public_parts = {k: v for k, v in parts.items() if not k.startswith("_")}
    payload = sum(public_parts.values())
    multi_b = multi_gpu_overhead_bytes(payload, num_gpus, interconnect_type)
    if multi_b > 0:
        public_parts["Multi-GPU Overhead"] = multi_b

    offloaded_b = 0.0
    if enable_offloading:
        # Offload optimizer states primarily
        if "Optimizer States" in public_parts:
            offloaded_b += public_parts["Optimizer States"] * 0.8
            public_parts["Optimizer States"] *= 0.2
        elif "LoRA Adapters, Optimizer & Gradients" in public_parts:
            offloaded_b += public_parts["LoRA Adapters, Optimizer & Gradients"] * 0.3
            public_parts["LoRA Adapters, Optimizer & Gradients"] *= 0.7

    total_b = sum(public_parts.values())
    vram_usage = bytes_to_gb(total_b)
    pct = (vram_usage / total_vram) * 100.0 if total_vram > 0 else 0.0
    status = memory_status(pct)

    samples = int(num_samples or 10000)
    tps_sample = int(tokens_per_sample or seq_length)
    epochs = int(num_epochs or 3)
    total_tokens = float(samples * tps_sample * epochs)

    perf = estimate_training_perf(
        gpu=gpu,
        num_gpus=num_gpus,
        params=params,
        trainable_params=trainable,
        batch_size=micro_batch,
        seq_length=seq_length,
        gradient_accumulation_steps=max(1, int(gradient_accumulation_steps)),
        total_tokens=total_tokens,
        method=method,
    )

    power = float(gpu.get("tdp_w") or 300) * num_gpus * (0.7 + 0.25 * min(1.0, pct / 100.0))
    system_ram = 16.0 + bytes_to_gb(offloaded_b)

    active_opts = []
    if flash:
        active_opts.append("flash_attention")
    if grad_ckpt:
        active_opts.append("gradient_checkpointing")
    if use_8bit_opt:
        active_opts.append("use_8bit_optimizer")
    if act_offload:
        active_opts.append("activation_offloading")
    if opt.get("use_paged_optimizer"):
        active_opts.append("use_paged_optimizer")

    details = {k: round(bytes_to_gb(v), 4) for k, v in public_parts.items() if v > 0}

    return {
        "vram_usage": round(vram_usage, 4),
        "vram_percentage": round(min(pct, 9999.0), 2),
        "actual_vram_percentage": round(pct, 2),
        "memory_status": status,
        "static_shared_memory": round(bytes_to_gb(public_parts.get("Base Model Weights", 0)), 4),
        "training_tps": perf["training_tps"],
        "samples_per_second": perf["samples_per_second"],
        "steps_per_second": perf["steps_per_second"],
        "total_tokens": total_tokens,
        "total_training_time_hours": perf["total_training_time_hours"],
        "estimated_system_ram_required": round(system_ram, 2),
        "offloaded_memory": round(bytes_to_gb(offloaded_b), 4),
        "estimated_power_draw": round(power, 1),
        "estimated_cloud_cost_per_hour": round(
            float(gpu.get("cloud_cost_per_hour") or 0) * num_gpus, 3
        ),
        "estimated_training_cost": round(
            float(gpu.get("cloud_cost_per_hour") or 0) * num_gpus * perf["total_training_time_hours"],
            2,
        ),
        "active_optimizations": active_opts,
        "optimization_preset": opt.get("preset", "custom"),
        "memory_details": details,
        "memory_breakdown": _breakdown(public_parts),
        "total_gpu_memory_gb": round(total_vram, 2),
        "model_slug": m.get("slug"),
        "model_name": m.get("name"),
        "finetuning_method": method,
        "gpu_key": gpu_key,
        "num_gpus": num_gpus,
        "calc_mode": "finetuning",
        "_trainable_params": trainable,
        "_weights_gb": round(bytes_to_gb(public_parts.get("Base Model Weights", 0)), 6),
        "_optimizer_gb": round(
            bytes_to_gb(
                public_parts.get("Optimizer States")
                or (
                    public_parts.get("LoRA Adapters, Optimizer & Gradients", 0) * 0.5
                    if method != "full"
                    else 0
                )
            ),
            6,
        ),
        "_gradients_gb": round(bytes_to_gb(public_parts.get("Gradients", 0)), 6),
    }


def calculate_vram(request: dict[str, Any], gpu_list: list[dict] | None = None) -> dict[str, Any]:
    """
    Unified entry matching the WASM `calculate_vram(config_json, gpu_list_json)` shape.

    Request fields follow apxml client payload (snake_case).
    """
    mode = (request.get("calc_mode") or "inference").lower()
    # model_variant may be a dict of architecture fields from the client
    mv = request.get("model_variant")
    model = None
    llm_key = request.get("llm_key") or request.get("model")
    if isinstance(mv, dict) and (mv.get("num_of_params") or mv.get("params")):
        model = _model_from_variant(mv)
    elif llm_key:
        model = get_model(llm_key)

    common = dict(
        model=model,
        llm_key=llm_key,
        gpu_key=request.get("gpu_key") or "rtx_4090",
        custom_vram=request.get("custom_vram"),
        num_gpus=int(request.get("num_gpus") or 1),
        batch_size=int(request.get("batch_size") or 1),
        seq_length=int(request.get("seq_length") or 2048),
        enable_offloading=bool(request.get("enable_offloading")),
        offload_target=request.get("offload_target"),
        interconnect_type=request.get("interconnect_type"),
    )

    if mode == "finetuning":
        return calculate_finetuning(
            **common,
            finetuning_method=request.get("finetuning_method") or "lora",
            fine_tuning_quantization=request.get("fine_tuning_quantization") or "fp16",
            lora_rank=int(request.get("lora_rank") or 16),
            gradient_accumulation_steps=int(request.get("gradient_accumulation_steps") or 1),
            num_samples=request.get("num_samples"),
            tokens_per_sample=request.get("tokens_per_sample"),
            num_epochs=int(request.get("num_epochs") or 3),
            optimization_config=request.get("optimization_config"),
        )

    return calculate_inference(
        **common,
        quantization=request.get("quantization") or "fp16",
        kv_cache_quantization=request.get("kv_cache_quantization") or "fp16",
        concurrent_users=int(request.get("concurrent_users") or 1),
        enable_prefix_caching=bool(request.get("enable_prefix_caching")),
        shared_prefix_ratio=float(request.get("shared_prefix_ratio") or 0),
        enable_continuous_batching=bool(request.get("enable_continuous_batching")),
        inference_parallelism=request.get("inference_parallelism") or "pipeline",
        num_offload_layers=request.get("num_offload_layers"),
        percentage_offload=request.get("percentage_offload"),
        offload_kv_cache=bool(request.get("offload_kv_cache")),
        gpu_list=gpu_list or load_gpus(),
    )


def _model_from_variant(mv: dict[str, Any]) -> dict[str, Any]:
    """Build a model dict from client model_variant architecture fields."""
    m = {
        "slug": mv.get("slug") or "custom",
        "name": mv.get("name") or "Custom",
        "num_of_params": mv.get("num_of_params"),
        "architecture": mv.get("architecture") or "dense",
        "modality": mv.get("modality") or "text",
        "hidden_dim_size": mv.get("hidden_dim_size"),
        "num_of_layers": mv.get("num_of_layers"),
        "num_of_expert_params": mv.get("num_of_expert_params"),
        "attention_structure": mv.get("attention_structure") or "mha",
        "position_embedding": mv.get("position_embedding"),
        "num_attention_heads": mv.get("num_attention_heads"),
        "num_key_value_heads": mv.get("num_key_value_heads"),
        "attention_head_dim": mv.get("attention_head_dim"),
        "num_of_experts": mv.get("num_of_experts"),
        "num_of_active_experts": mv.get("num_of_active_experts"),
        "uses_flash_attention": mv.get("uses_flash_attention", True),
    }
    from .catalog import _normalize_model

    _normalize_model(m)
    return m


# Public primitives for unit tests (same functions UI path uses)
def calc_weight_gb(params_billions: float, quant: str = "fp16") -> float:
    return bytes_to_gb(weight_memory_bytes(params_billions * 1e9, quant))


def calc_kv_gb(
    L: int,
    N_kv: int,
    D_kv: int,
    S: int,
    B: int,
    C_b: float = 2.0,
    concurrent_users: int = 1,
) -> float:
    # Map C_b bytes to a synthetic quant label for the shared path
    quant = {4.0: "fp32", 2.0: "fp16", 1.0: "int8", 0.5: "int4"}.get(float(C_b), "fp16")
    if abs(kv_bytes(quant) - C_b) > 1e-9:
        # Direct formula for arbitrary C_b
        return bytes_to_gb(2.0 * L * N_kv * D_kv * S * B * concurrent_users * C_b)
    return bytes_to_gb(
        kv_cache_bytes(
            num_layers=L,
            n_kv=N_kv,
            d_kv=D_kv,
            seq_length=S,
            batch_size=B,
            concurrent_users=concurrent_users,
            kv_quant=quant,
        )
    )
