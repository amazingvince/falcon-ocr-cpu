"""Shared FP32 checkpoint loading and block quantization for GPU studies."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

BLOCK = 32


def bf16_outward(x: Any, up: bool | None) -> Any:
    """Round FP32 values to BF16, keeping the result in FP32.

    True rounds toward +inf and False toward -inf. None rounds magnitudes
    away from zero for block scales.
    """
    import torch

    bits = x.contiguous().view(torch.int32)
    low = bits & 0xFFFF
    trunc = bits - low
    increment = low != 0
    if up is not None:
        increment = (x >= 0 if up else x < 0) & increment
    return torch.where(increment, trunc + 0x10000, trunc).view(torch.float32)


def block_quantize(x: Any, levels: int, midrise: bool = False) -> tuple[Any, Any]:
    """Dequantized absmax codes of every 32-value block of the last axis and
    each block's step. levels=127 is the runner's Q8 (codes rounded to nearest
    even); midrise uses the 2-bit levels +-0.5 and +-1.5 steps."""
    import torch

    shape = x.shape
    b = x.reshape(*shape[:-1], -1, BLOCK)
    top = b.abs().amax(-1, keepdim=True)
    limit = 1.5 if midrise else float(levels)
    step = (top.double() / limit).float().clamp_min(float(np.finfo(np.float32).smallest_subnormal))
    step = torch.where(top == 0, torch.zeros_like(step), bf16_outward(step, up=None))
    safe = torch.where(step == 0, torch.ones_like(step), step).double()
    if midrise:
        codes = (torch.floor(b.double() / safe) + 0.5).clamp(-1.5, 1.5)
    else:
        codes = torch.round(b.double() / safe).clamp(-levels, levels)
    codes = torch.where(step == 0, torch.zeros_like(codes), codes)
    return (codes * step.double()).float().reshape(shape), step.squeeze(-1)


def load_model(model_dir: Path, device: str) -> tuple[Any, ModuleType, Any, Any]:
    """The checkpoint's own code (through transformers' remote-code loader)
    with export_reference.py's FP32 settings."""
    import functools

    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(42)
    cls = get_class_from_dynamic_module(
        "modeling_falcon_ocr.FalconOCRForCausalLM", str(model_dir), local_files_only=True
    )
    mm = importlib.import_module(cls.__module__)
    for name in ["compiled_flex_attn_prefill", "compiled_flex_attn_decode"]:
        setattr(mm, name, functools.partial(getattr(mm, name), kernel_options={"FLOAT32_PRECISION": "'ieee'"}))
    config = mm.FalconOCRConfig.from_json_file(str(model_dir / "config.json"))
    config._name_or_path = str(model_dir)
    model = cls(config)
    model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True, assign=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    model._ensure_device_buffers()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    return model, mm, config, tokenizer
