"""Lightweight HTTP server for the VRAM calculator UI + JSON API."""

from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .calc import calculate_finetuning, calculate_inference, calculate_vram
from .catalog import get_gpu, get_model, load_gpus, load_models
from .precision import KV_QUANT_OPTIONS, WEIGHT_QUANT_OPTIONS

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        # Quieter default logging
        print(f"[vram] {self.address_string()} {fmt % args}")

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self.send_error(404, "Not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        # Avoid stale UI after redeploy (share fix, CSS, etc.) — browsers were
        # caching /app.js forever on long-lived LAN servers.
        self.send_header("Cache-Control", "no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self) -> None:  # noqa: N802
        """Support HEAD for proxies/health checks (BaseHTTPRequestHandler default is 501)."""
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        mapping = {
            "/": WEB_DIR / "index.html",
            "/index.html": WEB_DIR / "index.html",
            "/app.js": WEB_DIR / "app.js",
            "/styles.css": WEB_DIR / "styles.css",
        }
        file_path = mapping.get(path)
        if file_path is None or not file_path.is_file():
            self.send_error(404, "Not found")
            return
        data = file_path.read_bytes()
        ctype = {
            "/": "text/html; charset=utf-8",
            "/index.html": "text/html; charset=utf-8",
            "/app.js": "application/javascript; charset=utf-8",
            "/styles.css": "text/css; charset=utf-8",
        }[path]
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache, must-revalidate")
        self.end_headers()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            return self._file(WEB_DIR / "index.html", "text/html; charset=utf-8")
        if path == "/app.js":
            return self._file(WEB_DIR / "app.js", "application/javascript; charset=utf-8")
        if path == "/styles.css":
            return self._file(WEB_DIR / "styles.css", "text/css; charset=utf-8")

        if path in ("/api/models", "/api/v1/vram-calculation/llms"):
            models = [
                {
                    "key": m["slug"],
                    "slug": m["slug"],
                    "name": m["name"],
                    "family": m.get("family"),
                    "provider": m.get("provider"),
                    "num_of_params": m.get("num_of_params"),
                    "architecture": m.get("architecture"),
                    "attention_structure": m.get("attention_structure"),
                    "num_of_layers": m.get("num_of_layers"),
                    "hidden_dim_size": m.get("hidden_dim_size"),
                    "num_attention_heads": m.get("num_attention_heads"),
                    "num_key_value_heads": m.get("num_key_value_heads"),
                    "attention_head_dim": m.get("attention_head_dim"),
                    "context_length": m.get("context_length"),
                    "num_of_experts": m.get("num_of_experts"),
                    "num_of_active_experts": m.get("num_of_active_experts"),
                    "num_of_expert_params": m.get("num_of_expert_params"),
                    "uses_sliding_window": m.get("uses_sliding_window"),
                    "sliding_window_size": m.get("sliding_window_size"),
                    "position_embedding": m.get("position_embedding"),
                    "uses_flash_attention": m.get("uses_flash_attention"),
                    "link_weights": m.get("link_weights"),
                    "link_official_page": m.get("link_official_page"),
                }
                for m in load_models()
            ]
            return self._json(200, models)

        if path in ("/api/gpus", "/api/v1/vram-calculation/gpus"):
            return self._json(200, load_gpus())

        if path == "/api/meta":
            return self._json(
                200,
                {
                    "weight_quants": WEIGHT_QUANT_OPTIONS,
                    "kv_quants": KV_QUANT_OPTIONS,
                    "finetune_methods": ["full", "lora", "qlora"],
                    "memory_status": ["okay", "moderate", "high", "very_high", "insufficient", "error"],
                },
            )

        self.send_error(404, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})

        try:
            if parsed.path in ("/api/calculate", "/api/v1/vram-calculation/calculate"):
                result = calculate_vram(data)
                return self._json(200, result)

            if parsed.path in ("/api/v1/vram-calculation/inference", "/api/inference"):
                result = calculate_inference(
                    llm_key=data.get("llm_key"),
                    gpu_key=data.get("gpu_key") or "rtx_4090",
                    quantization=data.get("quantization") or "fp16",
                    kv_cache_quantization=data.get("kv_cache_quantization") or "fp16",
                    custom_vram=data.get("custom_vram"),
                    num_gpus=int(data.get("num_gpus") or 1),
                    batch_size=int(data.get("batch_size") or 1),
                    seq_length=int(data.get("seq_length") or 2048),
                    concurrent_users=int(data.get("concurrent_users") or 1),
                    enable_prefix_caching=bool(data.get("enable_prefix_caching")),
                    shared_prefix_ratio=float(data.get("shared_prefix_ratio") or 0),
                    enable_continuous_batching=bool(data.get("enable_continuous_batching")),
                    inference_parallelism=data.get("inference_parallelism") or "pipeline",
                    interconnect_type=data.get("interconnect_type"),
                    enable_offloading=bool(data.get("enable_offloading")),
                    offload_target=data.get("offload_target"),
                    num_offload_layers=data.get("num_offload_layers"),
                    percentage_offload=data.get("percentage_offload"),
                    offload_kv_cache=bool(data.get("offload_kv_cache")),
                )
                return self._json(200, result)

            if parsed.path in ("/api/v1/vram-calculation/finetuning", "/api/finetuning"):
                result = calculate_finetuning(
                    llm_key=data.get("llm_key"),
                    gpu_key=data.get("gpu_key") or "rtx_4090",
                    finetuning_method=data.get("finetuning_method") or "lora",
                    fine_tuning_quantization=data.get("fine_tuning_quantization") or "fp16",
                    lora_rank=int(data.get("lora_rank") or 16),
                    gradient_accumulation_steps=int(data.get("gradient_accumulation_steps") or 1),
                    batch_size=int(data.get("batch_size") or 1),
                    seq_length=int(data.get("seq_length") or 2048),
                    num_samples=data.get("num_samples"),
                    tokens_per_sample=data.get("tokens_per_sample"),
                    num_epochs=int(data.get("num_epochs") or 3),
                    optimization_config=data.get("optimization_config"),
                    custom_vram=data.get("custom_vram"),
                    num_gpus=int(data.get("num_gpus") or 1),
                    enable_offloading=bool(data.get("enable_offloading")),
                    offload_target=data.get("offload_target"),
                    interconnect_type=data.get("interconnect_type"),
                )
                return self._json(200, result)

            return self._json(404, {"error": "unknown endpoint"})
        except KeyError as e:
            return self._json(400, {"error": str(e), "memory_status": "error"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e), "memory_status": "error"})


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    # Warm caches
    load_models()
    load_gpus()
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"VRAM Calculator running at http://{host}:{port}/")
    print(f"  Models: {len(load_models())}  GPUs: {len(load_gpus())}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        httpd.shutdown()
