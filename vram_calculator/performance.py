"""Throughput / TTFT / training speed heuristics from GPU bandwidth & FLOPs."""

from __future__ import annotations

from typing import Any


def estimate_inference_perf(
    *,
    gpu: dict[str, Any],
    num_gpus: int,
    params: float,
    active_params: float,
    weight_bytes_per: float,
    batch_size: int,
    seq_length: int,
    concurrent_users: int,
    vram_usage_gb: float,
    total_vram_gb: float,
    is_moe: bool = False,
    offload_fraction: float = 0.0,
    offload_target: str | None = None,
) -> dict[str, float]:
    """
    Decode is primarily memory-bandwidth bound:

      single_stream_tps ≈ (bandwidth × mem_eff) / (params × bytes_per_param)

    Offloading layers/KV to CPU/NVMe replaces HBM bandwidth with DRAM/SSD
    bandwidth for the offloaded fraction → large speed collapse.
    """
    n_gpu = max(1, int(num_gpus))
    bw_gpu = float(gpu.get("bandwidth_gbps") or 500) * n_gpu  # GB/s
    # Tensor-core FP16 is often ~2× the "fp16_tflops" marketing field when that
    # field tracks denser FP32-class figures (e.g. 3090 ~35 TFLOPS FP32 vs ~71 TC).
    tflops = float(gpu.get("fp16_tflops") or 50) * n_gpu
    tflops_tc = tflops * 1.8  # tensor-core-ish peak for prefill estimate
    batch = max(1, int(batch_size))
    users = max(1, int(concurrent_users))
    off = min(1.0, max(0.0, float(offload_fraction or 0.0)))

    p = max(float(active_params or params or 1.0), 1.0)
    bytes_per_token = p * float(weight_bytes_per)

    # Effective bandwidth: mixture of GPU HBM and host path when offloading
    if off > 0:
        # DDR4/5 system RAM ~50–80 GB/s sustained; NVMe much lower for random-ish access
        host_bw = 20.0 if (offload_target or "").lower() == "nvme" else 60.0
        # Harmonic blend: offloaded fraction limited by host, rest by GPU
        # effective_bw = 1 / (off/host + (1-off)/gpu)
        denom = off / max(host_bw, 1.0) + (1.0 - off) / max(bw_gpu, 1.0)
        bw = 1.0 / denom if denom > 0 else bw_gpu
        # Extra kernel/sync tax
        bw *= 0.85
    else:
        bw = bw_gpu

    mem_eff = 0.55 if off > 0 else 0.64
    if p < 3e9:
        mem_eff *= 1.05
    elif p > 30e9:
        mem_eff *= 0.92
    if is_moe:
        mem_eff *= 0.88

    if total_vram_gb > 0:
        util = vram_usage_gb / total_vram_gb
        if util > 0.92:
            mem_eff *= 0.85
        elif util > 0.85:
            mem_eff *= 0.92

    if total_vram_gb > 0 and vram_usage_gb > total_vram_gb:
        mem_eff *= 0.05

    single_tps = (bw * 1e9 * mem_eff) / bytes_per_token if bytes_per_token > 0 else 0.0

    # Decode FLOP bound (rarely wins over bandwidth for dense decode)
    flops_per_token = 2.0 * p
    if tflops_tc > 0 and flops_per_token > 0:
        flop_tps = (tflops_tc * 1e12 * 0.40) / flops_per_token
        single_tps = min(single_tps, flop_tps)
    single_tps = max(0.1, single_tps)

    if batch == 1:
        batch_scale = 1.0
    else:
        batch_scale = batch * max(0.85, 1.0 - 0.02 * max(0, batch - 2))

    throughput = single_tps * batch_scale

    # Generation speed = single-stream decode rate (unchanged by concurrent users).
    # Per-user = fair share of aggregate throughput (matches UI: total ÷ users).
    generation_speed = single_tps
    per_user = throughput / users

    ms_per_token = 1000.0 / generation_speed if generation_speed > 0 else 0.0

    # --- TTFT (prefill) -------------------------------------------------------
    # Prefill is *compute-bound*, not decode-style weight re-read per token.
    # FLOPs ≈ 2 · N_params · n_prompt_tokens (matmul-dominated transformer).
    # Do NOT use (bytes_per_token × seq) / bandwidth — that prices prefill as if
    # every token re-streams full weights (off by ~10–20× too slow).
    prompt_tokens = max(1, int(seq_length))
    prefill_flops = 2.0 * p * prompt_tokens
    # Sustained tensor util: ~35–45% cold prefill; lower with offload
    prefill_util = 0.40 if off <= 0 else 0.22
    prefill_s_compute = (
        prefill_flops / (tflops_tc * 1e12 * prefill_util) if tflops_tc > 0 else 1.0
    )
    # Memory floor: roughly one weight pass + light activation traffic (not ×seq)
    weight_bytes_total = p * float(weight_bytes_per)
    prefill_s_mem = weight_bytes_total / (bw * 1e9 * 0.55) if bw > 0 else 0.0
    # Activation traffic scales with sequence but not full weight×seq
    prefill_s_mem += (prompt_tokens * 2e3) / (bw * 1e9 * 0.5) if bw > 0 else 0.0

    prefill_s = max(prefill_s_compute, prefill_s_mem)
    if off > 0:
        prefill_s *= 1.0 + 2.0 * off
    # Fixed kernel launch / graph overhead
    ttft_ms = min(prefill_s * 1000.0 + 15.0, 600_000.0)

    return {
        "tok_per_sec": round(generation_speed, 2),
        "throughput_tps": round(throughput, 2),
        "per_user_tps": round(per_user, 2),
        "ms_per_token": round(ms_per_token, 2),
        "ttft_ms": round(ttft_ms, 1),
        "single_stream_tps": round(single_tps, 2),
    }


def estimate_training_perf(
    *,
    gpu: dict[str, Any],
    num_gpus: int,
    params: float,
    trainable_params: float,
    batch_size: int,
    seq_length: int,
    gradient_accumulation_steps: int,
    total_tokens: float,
    method: str,
) -> dict[str, float]:
    tflops = float(gpu.get("fp16_tflops") or 50) * max(1, num_gpus)
    if method == "full":
        flops_per_token = 8.0 * params
    else:
        flops_per_token = 2.0 * params + 6.0 * trainable_params

    tokens_per_step = batch_size * seq_length * max(1, gradient_accumulation_steps)
    flops_per_step = flops_per_token * tokens_per_step
    util = 0.35 if method == "full" else 0.4
    steps_per_sec = (tflops * 1e12 * util) / flops_per_step if flops_per_step > 0 else 0.0
    steps_per_sec = max(1e-6, steps_per_sec)

    training_tps = steps_per_sec * batch_size * seq_length
    samples_per_second = steps_per_sec * batch_size / max(1, gradient_accumulation_steps)

    total_steps = total_tokens / max(1, batch_size * seq_length * gradient_accumulation_steps)
    hours = (total_steps / steps_per_sec) / 3600.0 if steps_per_sec > 0 else 0.0

    return {
        "training_tps": round(training_tps, 2),
        "samples_per_second": round(samples_per_second, 4),
        "steps_per_second": round(steps_per_sec, 4),
        "total_training_time_hours": round(hours, 3),
    }
