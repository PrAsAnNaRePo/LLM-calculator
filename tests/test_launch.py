"""Launch path tests: CLI calc + HTTP API on real shipped entry points."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_cli_calc_llama3_8b_4090():
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vram_calculator",
            "calc",
            "--mode",
            "inference",
            "--model",
            "llama-3-8b",
            "--gpu",
            "rtx_4090",
            "--quant",
            "fp16",
            "--kv-quant",
            "fp16",
            "--batch",
            "1",
            "--seq",
            "2048",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["vram_usage"] > 0
    assert data["_weights_gb"] == pytest.approx(16.0, rel=1e-4)
    assert data["memory_details"]["Base Model Weights"] > data["memory_details"]["KV Cache"]
    assert data["memory_details"]["Activations"] > 0
    assert data["total_gpu_memory_gb"] == 24
    pct = data["actual_vram_percentage"]
    # FP16 8B (~16GB weights + KV/act/overhead) on 24GB → high utilization
    assert 60 < pct < 120


def test_cli_list_models_and_gpus():
    m = subprocess.run(
        [sys.executable, "-m", "vram_calculator", "list", "models"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "llama-3-8b" in m.stdout
    assert m.stdout.count("\n") >= 20

    g = subprocess.run(
        [sys.executable, "-m", "vram_calculator", "list", "gpus"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "rtx_4090" in g.stdout
    assert g.stdout.count("\n") >= 15


def test_http_server_inference_and_finetune():
    # Bind ephemeral port
    import socket
    from http.server import ThreadingHTTPServer

    sys.path.insert(0, str(ROOT))
    from vram_calculator.server import Handler

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        time.sleep(0.2)
        # models
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/models", timeout=5) as resp:
            models = json.loads(resp.read().decode())
        assert len(models) >= 20

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/gpus", timeout=5) as resp:
            gpus = json.loads(resp.read().decode())
        assert len(gpus) >= 15

        body = json.dumps(
            {
                "llm_key": "llama-3-8b",
                "gpu_key": "rtx_4090",
                "quantization": "fp16",
                "kv_cache_quantization": "fp16",
                "batch_size": 1,
                "seq_length": 2048,
                "num_gpus": 1,
                "concurrent_users": 1,
            }
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v1/vram-calculation/inference",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        assert data["vram_usage"] > 15
        assert data["_weights_gb"] == pytest.approx(16.0, abs=0.01)

        body2 = json.dumps(
            {
                "llm_key": "llama-3-8b",
                "gpu_key": "rtx_4090",
                "finetuning_method": "lora",
                "lora_rank": 16,
                "batch_size": 1,
                "seq_length": 512,
            }
        ).encode()
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v1/vram-calculation/finetuning",
            data=body2,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as resp:
            ft = json.loads(resp.read().decode())
        assert "Optimizer" in str(ft["memory_details"]) or "LoRA" in str(ft["memory_details"])
        assert ft["vram_usage"] > 0

        # index page exists
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode()
        assert "VRAM" in html and "Performance" in html
        assert "Fine-tuning" in html
        assert "Log Scale" in html
        assert "Single Rig" in html
        assert "Inference Simulation" in html
        assert "Press play to start inference" in html
        assert "btnSimPlay" in html
        # Simulator must not auto-start — only idle copy in HTML
        assert "startSimulation(r)" not in html

        # app.js: play-only + variable pacing (no equalizing 18ms floor)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/app.js", timeout=5) as resp:
            js = resp.read().decode()
        assert "playSimulation" in js
        assert "btnSimPlay" in js
        assert "msPerChar" in js
        assert "1000 / tps" in js or "1000/tps" in js.replace(" ", "")
        assert "Math.max(18," not in js
        # renderResults must not invoke play
        assert "startSimulation(r)" not in js
    finally:
        httpd.shutdown()
