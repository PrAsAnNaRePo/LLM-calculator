"""CLI entry: python -m vram_calculator [serve|calc|list]."""

from __future__ import annotations

import argparse
import json
import sys

from .calc import calculate_finetuning, calculate_inference
from .catalog import load_gpus, load_models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM VRAM Calculator (ApX-compatible)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start local web UI + API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)

    p_calc = sub.add_parser("calc", help="Run a calculation (JSON to stdout)")
    p_calc.add_argument("--mode", choices=["inference", "finetuning"], default="inference")
    p_calc.add_argument("--model", default="llama-3-8b")
    p_calc.add_argument("--gpu", default="rtx_4090")
    p_calc.add_argument("--quant", default="fp16")
    p_calc.add_argument("--kv-quant", default="fp16")
    p_calc.add_argument("--batch", type=int, default=1)
    p_calc.add_argument("--seq", type=int, default=2048)
    p_calc.add_argument("--users", type=int, default=1)
    p_calc.add_argument("--gpus", type=int, default=1)
    p_calc.add_argument("--custom-vram", type=float, default=None)
    p_calc.add_argument("--method", choices=["full", "lora", "qlora"], default="lora")
    p_calc.add_argument("--lora-rank", type=int, default=16)
    p_calc.add_argument("--grad-accum", type=int, default=1)

    p_list = sub.add_parser("list", help="List models or GPUs")
    p_list.add_argument("what", choices=["models", "gpus"])

    args = parser.parse_args(argv)

    if args.cmd == "serve":
        from .server import serve

        serve(host=args.host, port=args.port)
        return 0

    if args.cmd == "list":
        if args.what == "models":
            for m in load_models():
                print(f"{m['slug']}\t{m['name']}\t{m.get('num_of_params')}B")
        else:
            for g in load_gpus():
                print(f"{g['key']}\t{g['label']}\t{g['memory']}GB")
        return 0

    if args.cmd == "calc":
        if args.mode == "inference":
            result = calculate_inference(
                llm_key=args.model,
                gpu_key=args.gpu,
                quantization=args.quant,
                kv_cache_quantization=args.kv_quant,
                batch_size=args.batch,
                seq_length=args.seq,
                concurrent_users=args.users,
                num_gpus=args.gpus,
                custom_vram=args.custom_vram,
            )
        else:
            result = calculate_finetuning(
                llm_key=args.model,
                gpu_key=args.gpu,
                finetuning_method=args.method,
                fine_tuning_quantization=args.quant,
                lora_rank=args.lora_rank,
                gradient_accumulation_steps=args.grad_accum,
                batch_size=args.batch,
                seq_length=args.seq,
                num_gpus=args.gpus,
                custom_vram=args.custom_vram,
            )
        print(json.dumps(result, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
