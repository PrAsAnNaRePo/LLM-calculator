"""Unit tests driving the shipped calculation module (no re-implementation)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vram_calculator.calc import (  # noqa: E402
    calc_kv_gb,
    calc_weight_gb,
    calculate_finetuning,
    calculate_inference,
    calculate_vram,
    kv_cache_bytes,
    lora_trainable_params,
    memory_status,
    resolve_kv_heads,
    weight_memory_bytes,
)
from vram_calculator.catalog import get_model, load_gpus, load_models  # noqa: E402
from vram_calculator.precision import weight_bytes  # noqa: E402


class TestWeights:
    def test_llama_8b_fp16_weights_16gb(self):
        # Blog: 8B params * 2 bytes = 16 GB
        assert calc_weight_gb(8.0, "fp16") == pytest.approx(16.0, rel=1e-9)

    def test_7b_fp16_weights_14gb(self):
        assert calc_weight_gb(7.0, "fp16") == pytest.approx(14.0, rel=1e-9)

    def test_int4_roughly_quarter_of_fp16(self):
        # Practical 4-bit includes packing overhead (~0.55 B/param), not pure 0.5
        p = 8.0
        fp16 = calc_weight_gb(p, "fp16")
        int4 = calc_weight_gb(p, "int4")
        assert int4 == pytest.approx(fp16 / 4.0, rel=0.15)
        assert int4 < calc_weight_gb(p, "int8")

    def test_int4_less_than_int8(self):
        p = 13.0
        assert calc_weight_gb(p, "int4") < calc_weight_gb(p, "int8") * 0.7

    def test_q4_gguf_near_real_file_density(self):
        # Q4_0 ~0.595 B/param (embeds often higher precision) → 4B ≈ 2.38 GB
        assert weight_bytes("q4_0") == pytest.approx(0.595, rel=1e-6)
        assert calc_weight_gb(4.0, "q4_0") == pytest.approx(2.38, rel=0.02)
        assert weight_bytes("q4_k_m") == pytest.approx(0.60, rel=1e-6)

    def test_shipped_inference_weights_llama3_8b(self):
        r = calculate_inference(
            llm_key="llama-3-8b",
            gpu_key="rtx_4090",
            quantization="fp16",
            kv_cache_quantization="fp16",
            batch_size=1,
            seq_length=2048,
            concurrent_users=1,
        )
        assert r["_weights_gb"] == pytest.approx(16.0, rel=1e-6)
        assert r["vram_usage"] > r["_weights_gb"]
        assert r["_kv_gb"] > 0
        assert r["_activations_gb"] > 0


class TestKVCache:
    def test_blog_llama3_gqa_example(self):
        # 2 · 32 · 8 · 128 · 2048 · 4 · 2 bytes ≈ 1.07 GB
        gb = calc_kv_gb(L=32, N_kv=8, D_kv=128, S=2048, B=4, C_b=2.0)
        assert gb == pytest.approx(1.07, rel=0.01)

    def test_exact_byte_formula(self):
        raw = 2 * 32 * 8 * 128 * 2048 * 4 * 2
        # Decimal GB (1e9) — matches ApX blog ≈ 1.07 GB
        assert raw / 1e9 == pytest.approx(1.073741824, rel=1e-9)
        assert calc_kv_gb(32, 8, 128, 2048, 4, 2.0) == pytest.approx(raw / 1e9, rel=1e-12)

    def test_mqa_gqa_mha_linear_ratios(self):
        # Same S/B/L/D_kv; N_kv in {1, 8, 32}
        base = dict(L=32, D_kv=128, S=2048, B=1, C_b=2.0)
        mqa = calc_kv_gb(N_kv=1, **base)
        gqa = calc_kv_gb(N_kv=8, **base)
        mha = calc_kv_gb(N_kv=32, **base)
        assert gqa == pytest.approx(mqa * 8, rel=1e-9)
        assert mha == pytest.approx(mqa * 32, rel=1e-9)
        assert mha == pytest.approx(gqa * 4, rel=1e-9)

    def test_llama3_resolve_kv_heads_gqa(self):
        m = get_model("llama-3-8b")
        n_kv, d_kv = resolve_kv_heads(m)
        assert n_kv == 8
        assert d_kv == 128  # 4096 / 32

    def test_kv_scales_with_concurrent_users(self):
        one = kv_cache_bytes(
            num_layers=32, n_kv=8, d_kv=128, seq_length=2048,
            batch_size=1, concurrent_users=1, kv_quant="fp16",
        )
        four = kv_cache_bytes(
            num_layers=32, n_kv=8, d_kv=128, seq_length=2048,
            batch_size=1, concurrent_users=4, kv_quant="fp16",
        )
        assert four == pytest.approx(one * 4, rel=1e-9)


class TestAttentionViaShippedInference:
    def test_mqa_model_smaller_kv_than_mha_same_size_synthetic(self):
        base = {
            "slug": "syn",
            "name": "Syn",
            "num_of_params": "1.0",
            "num_of_layers": 16,
            "hidden_dim_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "attention_head_dim": 64,
            "architecture": "dense",
            "uses_flash_attention": True,
        }
        from vram_calculator.catalog import _normalize_model

        mha = dict(base, attention_structure="mha")
        mqa = dict(base, attention_structure="mqa", num_key_value_heads=1)
        gqa = dict(base, attention_structure="gqa", num_key_value_heads=4)
        for m in (mha, mqa, gqa):
            _normalize_model(m)

        r_mha = calculate_inference(model=mha, gpu_key="rtx_4090", batch_size=1, seq_length=4096)
        r_mqa = calculate_inference(model=mqa, gpu_key="rtx_4090", batch_size=1, seq_length=4096)
        r_gqa = calculate_inference(model=gqa, gpu_key="rtx_4090", batch_size=1, seq_length=4096)
        assert r_mqa["_kv_gb"] < r_gqa["_kv_gb"] < r_mha["_kv_gb"]
        assert r_gqa["_kv_gb"] == pytest.approx(r_mha["_kv_gb"] * (4 / 16), rel=1e-4)


class TestFineTuning:
    def test_full_fp16_adamw_optimizer_and_grads(self):
        # 8B full FT: grads = 16 GB (fp16), optimizer = 64 GB (2*4 bytes * 8B)
        r = calculate_finetuning(
            llm_key="llama-3-8b",
            gpu_key="h100_80",
            num_gpus=2,
            finetuning_method="full",
            fine_tuning_quantization="fp16",
            batch_size=1,
            seq_length=512,
            optimization_config={"gradient_checkpointing": True, "flash_attention": True},
        )
        assert r["_weights_gb"] == pytest.approx(16.0, rel=1e-4)
        # gradients ≈ 8e9 * 2 / 1e9 = 16 GB (decimal)
        expected_grads = 8e9 * 2 / 1e9
        assert r["_gradients_gb"] == pytest.approx(expected_grads, rel=1e-4)
        expected_opt = 8e9 * 8 / 1e9
        # Optimizer states stored under "Optimizer States" in details
        assert r["memory_details"]["Optimizer States"] == pytest.approx(expected_opt, rel=1e-3)
        assert "Optimizer States" in r["memory_details"]
        assert "Gradients" in r["memory_details"]

    def test_lora_trainable_much_smaller_than_full(self):
        full = calculate_finetuning(
            llm_key="llama-3-8b", gpu_key="h100_80", num_gpus=4,
            finetuning_method="full", fine_tuning_quantization="fp16",
            batch_size=1, seq_length=512,
            optimization_config={"gradient_checkpointing": True},
        )
        lora = calculate_finetuning(
            llm_key="llama-3-8b", gpu_key="rtx_4090",
            finetuning_method="lora", lora_rank=16,
            batch_size=1, seq_length=512,
            optimization_config={"gradient_checkpointing": True},
        )
        assert lora["vram_usage"] < full["vram_usage"]
        assert lora["_trainable_params"] < 1e9  # adapters, not billions
        assert "LoRA Adapters, Optimizer & Gradients" in lora["memory_details"]

    def test_qlora_base_weights_near_4bit(self):
        q = calculate_finetuning(
            llm_key="llama-3-8b", gpu_key="rtx_4090",
            finetuning_method="qlora", lora_rank=16,
            batch_size=1, seq_length=512,
        )
        # 8B × ~0.55 B (nf4) ≈ 4.4 GB
        assert q["_weights_gb"] == pytest.approx(8.0 * weight_bytes("nf4"), rel=1e-4)
        assert q["_weights_gb"] < 8.0
        assert "QLoRA Buffers" in q["memory_details"]

    def test_lora_params_scale_with_rank(self):
        m = get_model("llama-3-8b")
        p8 = lora_trainable_params(m, 8)
        p16 = lora_trainable_params(m, 16)
        assert p16 == pytest.approx(p8 * 2, rel=1e-9)


class TestEndToEndInference:
    def test_total_equals_breakdown_sum(self):
        r = calculate_inference(
            llm_key="llama-3-8b",
            gpu_key="rtx_4090",
            quantization="fp16",
            kv_cache_quantization="fp16",
            batch_size=1,
            seq_length=2048,
        )
        s = sum(v for v in r["memory_details"].values())
        assert r["vram_usage"] == pytest.approx(s, rel=1e-3)

    def test_vram_percent_and_status_buckets(self):
        r = calculate_inference(
            llm_key="llama-3-8b",
            gpu_key="rtx_4090",
            quantization="fp16",
            batch_size=1,
            seq_length=2048,
        )
        expected_pct = (r["vram_usage"] / 24.0) * 100
        assert r["actual_vram_percentage"] == pytest.approx(expected_pct, rel=1e-3)
        assert r["memory_status"] == memory_status(expected_pct)
        assert r["memory_status"] in {"okay", "moderate", "high", "very_high", "insufficient"}

    def test_deepseek_r1_3b_fits_3060_12(self):
        r = calculate_inference(
            llm_key="deepseek-r1-3b",
            gpu_key="3060_12",
            quantization="fp16",
            batch_size=1,
            seq_length=2048,
        )
        assert r["vram_usage"] > 0
        assert r["vram_usage"] < 12.0
        assert r["memory_status"] != "insufficient"
        assert r["_weights_gb"] == pytest.approx(6.0, rel=0.02)

    def test_llama31_8b_fp16_exceeds_3060_12(self):
        r = calculate_inference(
            llm_key="llama-3-1-8b",
            gpu_key="3060_12",
            quantization="fp16",
            batch_size=1,
            seq_length=2048,
        )
        assert r["vram_usage"] > 12.0
        assert r["memory_status"] == "insufficient"

    def test_unified_calculate_vram_entry(self):
        r = calculate_vram(
            {
                "calc_mode": "inference",
                "llm_key": "llama-3-8b",
                "gpu_key": "rtx_4090",
                "quantization": "fp16",
                "kv_cache_quantization": "fp16",
                "batch_size": 1,
                "seq_length": 2048,
                "num_gpus": 1,
                "concurrent_users": 1,
            }
        )
        assert r["vram_usage"] > 15.0
        assert r["calc_mode"] == "inference"
        assert r["_weights_gb"] == pytest.approx(16.0, rel=1e-6)

    def test_multi_gpu_increases_capacity(self):
        one = calculate_inference(llm_key="llama-3-70b", gpu_key="h100_80", quantization="fp16", num_gpus=1, seq_length=1024)
        two = calculate_inference(llm_key="llama-3-70b", gpu_key="h100_80", quantization="fp16", num_gpus=2, seq_length=1024)
        assert two["total_gpu_memory_gb"] == pytest.approx(160.0)
        # Same absolute usage roughly (model still fully loaded across cluster estimate)
        # but percentage halves-ish
        assert two["actual_vram_percentage"] < one["actual_vram_percentage"]


class TestContextScalesKV:
    def test_longer_context_increases_kv_and_total(self):
        short = calculate_inference(
            llm_key="qwen3-4b", gpu_key="3090", quantization="fp16",
            seq_length=2048, batch_size=1, concurrent_users=1,
        )
        long = calculate_inference(
            llm_key="qwen3-4b", gpu_key="3090", quantization="fp16",
            seq_length=16384, batch_size=1, concurrent_users=1,
        )
        assert long["_kv_gb"] > short["_kv_gb"] * 3
        assert long["vram_usage"] > short["vram_usage"]
        # Linear in seq for dense (non-SWA) models
        assert long["_kv_gb"] / short["_kv_gb"] == pytest.approx(16384 / 2048, rel=0.02)

    def test_api_payload_seq_length_respected(self):
        from vram_calculator.calc import calculate_vram
        a = calculate_vram({
            "calc_mode": "inference", "llm_key": "qwen3-4b", "gpu_key": "3090",
            "quantization": "fp16", "seq_length": 4096, "batch_size": 1, "concurrent_users": 1,
        })
        b = calculate_vram({
            "calc_mode": "inference", "llm_key": "qwen3-4b", "gpu_key": "3090",
            "quantization": "fp16", "seq_length": 32768, "batch_size": 1, "concurrent_users": 1,
        })
        assert b["_kv_gb"] > a["_kv_gb"] * 4
        assert b["vram_usage"] > a["vram_usage"]


class TestTTFTPrefill:
    def test_qwen3_4b_16k_ttft_seconds_not_minute(self):
        """Prefill is compute-bound: ~2–8s class, not ~78s decode-style estimate."""
        r = calculate_inference(
            llm_key="qwen3-4b",
            gpu_key="3090",
            quantization="fp16",
            kv_cache_quantization="fp16",
            batch_size=1,
            concurrent_users=1,
            seq_length=16384,
        )
        assert r["tftt"] is not None
        # 2 × 4e9 × 16384 / (71e12 × ~0.4) ≈ 4–5s; allow wide but reject 78s-class
        assert 500 < r["tftt"] < 20000  # 0.5s–20s
        assert r["tftt"] < 30000  # must not be ~78s

    def test_ttft_scales_with_seq_length(self):
        short = calculate_inference(
            llm_key="qwen3-4b", gpu_key="3090", quantization="fp16",
            seq_length=1024, batch_size=1, concurrent_users=1,
        )
        long = calculate_inference(
            llm_key="qwen3-4b", gpu_key="3090", quantization="fp16",
            seq_length=16384, batch_size=1, concurrent_users=1,
        )
        # ~16× tokens → roughly order-of-magnitude longer prefill (not identical due to floors)
        assert long["tftt"] > short["tftt"] * 4


class TestQwen3ActivationAndFit:
    """Regression: long-context multi-user must not invent tens of GB of activations."""

    def test_qwen3_4b_arch_matches_hf(self):
        m = get_model("qwen3-4b")
        assert int(m["num_of_layers"]) == 36
        assert int(m["hidden_dim_size"]) == 2560
        assert int(m["num_attention_heads"]) == 32
        assert int(m["num_key_value_heads"]) == 8
        assert int(m["head_dim"]) == 128

    def test_qwen3_4b_q4_16k_4users_fits_3090(self):
        """Reviewer case: Q4_0, 16k ctx, 4 users on 1×3090 should fit (~13 GB class)."""
        r = calculate_inference(
            llm_key="qwen3-4b",
            gpu_key="3090",
            quantization="q4_0",
            kv_cache_quantization="fp16",
            batch_size=1,
            concurrent_users=4,
            seq_length=16384,
            num_gpus=1,
            enable_offloading=False,
        )
        # Weights ~2.38 GB (GGUF-like); KV ~9.7 GB; act ≪ 2 GB; total ≪ 24 GB
        assert r["_weights_gb"] == pytest.approx(2.38, rel=0.05)
        # KV: 2*36*8*128*16384*4*2 / 1e9
        expect_kv = 2 * 36 * 8 * 128 * 16384 * 4 * 2 / 1e9
        assert r["_kv_gb"] == pytest.approx(expect_kv, rel=1e-4)
        assert r["_activations_gb"] < 2.0  # was ~43 GB — the critical bug
        assert r["vram_usage"] < 20.0
        assert r["vram_usage"] == pytest.approx(12.5, rel=0.25)  # ~12–14 GB ballpark
        assert r["total_gpu_memory_gb"] == 24.0
        assert r["memory_status"] in {"okay", "moderate", "high"}
        assert r["memory_status"] != "insufficient"

    def test_inference_activations_not_full_seq_times_layers(self):
        r = calculate_inference(
            llm_key="llama-3-8b",
            gpu_key="rtx_4090",
            quantization="fp16",
            batch_size=1,
            concurrent_users=1,
            seq_length=32768,
        )
        # Old formula: B*S*H*L*2*K ≈ huge; new workspace stays small vs weights
        assert r["_activations_gb"] < r["_weights_gb"]
        assert r["_activations_gb"] < 5.0


class TestThroughputConcurrency:
    def test_gemma4_e2b_3090_batch2_users4_near_apxml(self):
        """ApX: Gemma 4 E2B FP16 on 3090, batch 2, 4 concurrent users → ~118 tok/s total."""
        r = calculate_inference(
            llm_key="gemma-4-e2b",
            gpu_key="3090",
            quantization="fp16",
            kv_cache_quantization="fp16",
            batch_size=2,
            concurrent_users=4,
            seq_length=1024,
        )
        assert r["memory_status"] != "insufficient"
        # Total throughput ~118 (ApX)
        assert r["estimated_throughput_tps"] == pytest.approx(118.0, rel=0.05)
        # Generation Speed = single-stream ≈ 59, NOT reduced by concurrent users
        assert r["estimated_latency_tps"] == pytest.approx(59.0, rel=0.08)
        # Per-user = total ÷ users (must match UI footnote exactly)
        assert r["per_user_tps"] == pytest.approx(
            r["estimated_throughput_tps"] / 4.0, abs=0.05
        )
        assert r["per_user_tps"] < r["estimated_latency_tps"]
        assert r["estimated_latency_tps"] < r["estimated_throughput_tps"]

    def test_per_user_is_total_div_users(self):
        a = calculate_inference(
            llm_key="gemma-4-e2b", gpu_key="3090", quantization="fp16",
            batch_size=2, concurrent_users=2, seq_length=1024,
        )
        b = calculate_inference(
            llm_key="gemma-4-e2b", gpu_key="3090", quantization="fp16",
            batch_size=2, concurrent_users=4, seq_length=1024,
        )
        assert a["estimated_throughput_tps"] == pytest.approx(
            b["estimated_throughput_tps"], abs=0.05
        )
        assert a["estimated_latency_tps"] == pytest.approx(
            b["estimated_latency_tps"], abs=0.05
        )
        assert a["estimated_latency_tps"] == pytest.approx(59.0, rel=0.08)
        # Exact fair share of aggregate throughput
        assert a["per_user_tps"] == pytest.approx(
            a["estimated_throughput_tps"] / 2.0, abs=0.05
        )
        assert b["per_user_tps"] == pytest.approx(
            b["estimated_throughput_tps"] / 4.0, abs=0.05
        )
        assert b["per_user_tps"] == pytest.approx(a["per_user_tps"] / 2.0, abs=0.05)


class TestSlidingWindow:
    def test_gemma4_e2b_matches_apxml_ballpark(self):
        """Gemma 4 E2B FP16 / seq 1024 / 3060 12GB — weights dominate; tight on 12 GB."""
        r = calculate_inference(
            llm_key="gemma-4-e2b",
            gpu_key="3060_12",
            quantization="fp16",
            kv_cache_quantization="fp16",
            batch_size=1,
            seq_length=1024,
            concurrent_users=1,
        )
        # Weights 10.2 GB + small KV/act/overhead → ~11–13 GB (tight / over)
        assert r["_weights_gb"] == pytest.approx(10.2, rel=0.02)
        assert r["vram_usage"] == pytest.approx(11.5, rel=0.15)
        assert r["memory_status"] in {"high", "very_high", "insufficient"}
        assert r["sliding_window"]["enabled"] is True
        assert r["sliding_window"]["window"] == 512
        assert r["sliding_window"]["layer_pct"] == pytest.approx(83.3, abs=0.5)
        assert r["profile"] == "Optimized for Lowest Latency"
        assert r["attention_structure"] == "gqa"
        # SWA shrinks effective KV seq vs full context
        assert r["_eff_seq"] < 1024
        assert r["_eff_seq"] == pytest.approx(
            (5 / 6) * 512 + (1 / 6) * 1024, abs=0.01
        )
        # Activations must stay small (decode workspace), not tens of GB
        assert r["_activations_gb"] < 1.0

    def test_swa_reduces_kv_vs_full_seq(self):
        from vram_calculator.catalog import _normalize_model

        base = {
            "slug": "swa-syn",
            "name": "SWA",
            "num_of_params": "1.0",
            "num_of_layers": 16,
            "hidden_dim_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "attention_head_dim": 64,
            "attention_structure": "gqa",
            "architecture": "dense",
            "uses_flash_attention": True,
            "uses_sliding_window": True,
            "sliding_window_size": 512,
        }
        m = dict(base)
        _normalize_model(m)
        with_swa = calculate_inference(
            model=m, gpu_key="rtx_4090", seq_length=8192, batch_size=1
        )
        m2 = dict(base, uses_sliding_window=False, sliding_window_size=None)
        _normalize_model(m2)
        no_swa = calculate_inference(
            model=m2, gpu_key="rtx_4090", seq_length=8192, batch_size=1
        )
        assert with_swa["_kv_gb"] < no_swa["_kv_gb"]


class TestCatalogMhaKvHeads:
    """Regression: catalog 'mha' labels must not discard explicit N_kv != N_q."""

    def test_command_r_uses_catalog_n_kv_not_n_q(self):
        m = get_model("command-r")
        assert (m.get("attention_structure") or "").lower() == "mha"
        assert int(m["num_attention_heads"]) == 64
        assert int(m["num_key_value_heads"]) == 8
        n_kv, d_kv = resolve_kv_heads(m)
        assert n_kv == 8
        assert n_kv != int(m["num_attention_heads"])

        # Long context: using N_q=64 would 8× overestimate KV vs N_kv=8
        r = calculate_inference(
            llm_key="command-r",
            gpu_key="h100_80",
            quantization="fp16",
            kv_cache_quantization="fp16",
            batch_size=1,
            seq_length=32768,
            concurrent_users=1,
        )
        # 2 * L * 8 * D * 32768 * 1 * 2 / 1e9
        L = int(m["num_layers"])
        D = int(m["head_dim"])
        expected_kv = 2 * L * 8 * D * 32768 * 1 * 2 / 1e9
        wrong_kv = 2 * L * 64 * D * 32768 * 1 * 2 / 1e9
        assert r["_kv_gb"] == pytest.approx(expected_kv, rel=1e-4)
        assert r["_kv_gb"] == pytest.approx(wrong_kv / 8.0, rel=1e-4)
        assert r["_kv_gb"] < wrong_kv / 2  # clearly not the 8× bug

    def test_chatglm2_mha_with_gqa_kv_heads(self):
        m = get_model("chatglm2-6b")
        assert (m.get("attention_structure") or "").lower() == "mha"
        assert int(m["num_key_value_heads"]) == 2
        assert int(m["num_attention_heads"]) == 32
        n_kv, _ = resolve_kv_heads(m)
        assert n_kv == 2
        r = calculate_inference(
            llm_key="chatglm2-6b", gpu_key="rtx_4090",
            quantization="fp16", seq_length=4096, batch_size=1,
        )
        # scales with n_kv=2 not 32
        L, D = int(m["num_layers"]), int(m["head_dim"])
        expected = 2 * L * 2 * D * 4096 * 1 * 2 / 1e9
        assert r["_kv_gb"] == pytest.approx(expected, rel=1e-4)


class TestAllCatalogModelsCalculable:
    def test_every_listed_model_returns_vram(self):
        """UI/API must not 500 on any catalog entry (e.g. codestral-2501 null params)."""
        from vram_calculator.catalog import load_models as _lm

        # Clear cache so patched models.json is picked up in long-running sessions
        _lm.cache_clear()
        failures = []
        for m in _lm():
            try:
                r = calculate_inference(
                    model=m, gpu_key="rtx_4090", quantization="fp16",
                    seq_length=512, batch_size=1,
                )
                if not (r["vram_usage"] > 0 and r["_weights_gb"] > 0):
                    failures.append((m["slug"], "non-positive vram", r.get("vram_usage")))
                # Never invent head_dim == full hidden with a single synthetic head
                # (prior bug: missing heads → d_kv=hidden → massive KV overestimate)
                if m.get("hidden_size") and m["hidden_size"] > 256:
                    assert m["head_dim"] < m["hidden_size"], (
                        f"{m['slug']}: head_dim={m['head_dim']} == hidden"
                    )
            except Exception as e:  # noqa: BLE001
                failures.append((m["slug"], type(e).__name__, str(e)[:100]))
        assert failures == [], f"Uncalculable models: {failures[:10]}"

    def test_codestral_2501_has_params_and_runs(self):
        m = get_model("codestral-2501")
        assert float(m["num_of_params"]) > 0
        r = calculate_inference(
            llm_key="codestral-2501", gpu_key="rtx_4090",
            quantization="fp16", seq_length=2048,
        )
        assert r["vram_usage"] > 0
        assert r["_weights_gb"] == pytest.approx(float(m["num_of_params"]) * 2.0, rel=1e-4)
        # labeled mha but n_kv=8 ≠ n_q=48 — use catalog n_kv
        assert r["_n_kv"] == 8

    def test_previously_incomplete_arch_models_have_sane_heads(self):
        """Public-spec fills for gemma-3n / glm-130b must not use d_kv=hidden."""
        for slug, expect_heads, expect_kv, expect_d in (
            ("gemma-3n-e2b-it", 20, 20, 128),
            ("glm-130b", 96, 1, 128),
        ):
            m = get_model(slug)
            assert int(m["num_attention_heads"]) == expect_heads
            assert int(m["num_key_value_heads"]) == expect_kv
            assert int(m["head_dim"]) == expect_d
            n_kv, d_kv = resolve_kv_heads(m)
            assert d_kv == expect_d
            assert n_kv == expect_kv or m.get("attn") == "mqa" and n_kv == 1
            r = calculate_inference(
                llm_key=slug, gpu_key="h100_80", quantization="fp16", seq_length=2048
            )
            assert r["_kv_gb"] > 0
            # Sanity: KV must be << weights for these dense FP16 loads
            assert r["_kv_gb"] < r["_weights_gb"]

    def test_concurrent_users_scale_kv_linearly(self):
        a = calculate_inference(
            llm_key="llama-3-8b", gpu_key="rtx_4090",
            quantization="fp16", seq_length=2048, batch_size=1, concurrent_users=1,
        )
        b = calculate_inference(
            llm_key="llama-3-8b", gpu_key="rtx_4090",
            quantization="fp16", seq_length=2048, batch_size=1, concurrent_users=4,
        )
        assert b["_kv_gb"] == pytest.approx(a["_kv_gb"] * 4, rel=1e-4)

    def test_inference_breakdown_labels_and_sum(self):
        r = calculate_inference(
            llm_key="llama-3-8b", gpu_key="rtx_4090",
            quantization="fp16", seq_length=2048, batch_size=1,
        )
        d = r["memory_details"]
        for key in ("Base Model Weights", "KV Cache", "Activations", "Framework Overhead"):
            assert key in d
            assert d[key] > 0
        assert r["vram_usage"] == pytest.approx(sum(d.values()), rel=1e-3)
        assert r["memory_status"] in {
            "okay", "moderate", "high", "very_high", "insufficient",
        }

    def test_finetune_breakdown_mode_labels(self):
        full = calculate_finetuning(
            llm_key="llama-3-8b", gpu_key="h100_80", num_gpus=2,
            finetuning_method="full", fine_tuning_quantization="fp16",
            batch_size=1, seq_length=512,
            optimization_config={"gradient_checkpointing": True},
        )
        assert "Optimizer States" in full["memory_details"]
        assert "Gradients" in full["memory_details"]
        assert full["memory_details"]["Optimizer States"] == pytest.approx(64.0, rel=1e-3)
        assert full["memory_details"]["Gradients"] == pytest.approx(16.0, rel=1e-3)

        lora = calculate_finetuning(
            llm_key="llama-3-8b", gpu_key="rtx_4090",
            finetuning_method="lora", lora_rank=16, batch_size=1, seq_length=512,
        )
        assert "LoRA Adapters, Optimizer & Gradients" in lora["memory_details"]
        assert lora["vram_usage"] < full["vram_usage"]

        qlora = calculate_finetuning(
            llm_key="llama-3-8b", gpu_key="rtx_4090",
            finetuning_method="qlora", lora_rank=16, batch_size=1, seq_length=512,
        )
        assert qlora["_weights_gb"] == pytest.approx(8.0 * weight_bytes("nf4"), rel=1e-4)
        assert "QLoRA Buffers" in qlora["memory_details"]


class TestCatalog:
    def test_model_count(self):
        models = load_models()
        assert len(models) >= 20
        assert len(models) >= 100

    def test_gpu_count(self):
        gpus = load_gpus()
        assert len(gpus) >= 15
        keys = {g["key"] for g in gpus}
        for k in ("rtx_4090", "h100_80", "3060_12", "custom_discrete", "custom_apple_silicon", "5090"):
            assert k in keys

    def test_models_have_arch_fields(self):
        for m in load_models()[:30]:
            assert m.get("slug")
            assert m.get("name")
            # params may be missing for a few; most should have
            if m.get("num_of_params"):
                assert float(m["num_of_params"]) > 0
