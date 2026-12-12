"""LLM VRAM calculator — ApX-compatible inference & fine-tuning estimates."""

from .calc import calculate_inference, calculate_finetuning, calculate_vram
from .catalog import load_models, load_gpus, get_model, get_gpu

__all__ = [
    "calculate_inference",
    "calculate_finetuning",
    "calculate_vram",
    "load_models",
    "load_gpus",
    "get_model",
    "get_gpu",
]

__version__ = "1.0.0"
