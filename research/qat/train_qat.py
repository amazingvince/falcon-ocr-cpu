#!/usr/bin/env python3
"""High-throughput QAT + Teacher KL-Distillation trainer for Falcon-OCR on RTX 5090.

Uses full-graph `torch.compile(dynamic=True, fullgraph=True)` layers with precomputed
real `(cos, sin)` 3D RoPE (zero `complex64` / `torch.nonzero` graph breaks), 8-head V
fake-quantization before GQA repeat, and fused AdamW (~3.9 pages/s at full 1536px,
~10.4 pages/s at 1024px, ~12 GB peak VRAM).

Matches the exact Rust CPU quantization math:
  - `--kv-qat q4r`: 32-element FWHT rotation (exact SplitMix64 sign masks from
    `src/quant/rotation.rs`) + BF16 upward-rounded absmax scales + symmetric
    int4 `[-7, 7]` STE on all K/V attended by generated decode tokens, while
    keeping prefill-to-prefill attention in unquantized BF16 (exact match to
    CPU `SplitPrefix::seal` after prefill).
  - `--weight-qat w4g32_asym`: per-32-input-group asymmetric uint4 `[0, 15]`
    with BF16 `(scale, zero)` + STE on all 88 body linear matrices (`wqkv`,
    `wo`, `w13`, `w2`), keeping embeddings, image projector, norms, sinks,
    and LM head untouched.
  - `--weight-qat w4g64`: per-64-input-group symmetric int4 `[-7, 7]` with
    BF16 absmax scales + STE.

Example (Stage 1: KV-QAT Q4Rot at full 1536px):
  CUDA_VISIBLE_DEVICES=GPU-bc0b46ad-42c1-a8b7-f4be-98fdebac344d \
  ~/falcon-ocr-rust-reference/.venv/bin/python -u research/qat/train_qat.py \
      --run /mnt/e/falcon-ocr-qat/stage1-kv-q4r \
      --kv-qat q4r --weight-qat none --freeze-vision-embed \
      --max-steps 1000 --accum 4 --lr 1.5e-5 --warmup 100

Example (Stage 2A: W4G32-Asym + Q4Rot curriculum at 1024px, validated at 1536px):
  CUDA_VISIBLE_DEVICES=GPU-bc0b46ad-42c1-a8b7-f4be-98fdebac344d \
  ~/falcon-ocr-rust-reference/.venv/bin/python -u research/qat/train_qat.py \
      --run /mnt/e/falcon-ocr-qat/stage2a-w4-q4r-1024 \
      --init-from /mnt/e/falcon-ocr-qat/stage1-kv-q4r/best_model.safetensors \
      --kv-qat q4r --weight-qat w4g32_asym --freeze-vision-embed \
      --max-dimension 1024 --max-steps 5000 --accum 4 --lr 6e-5 --warmup 150

Example (Stage 2B: Full-1536px W4G32-Asym + Q4Rot polish):
  CUDA_VISIBLE_DEVICES=GPU-bc0b46ad-42c1-a8b7-f4be-98fdebac344d \
  ~/falcon-ocr-rust-reference/.venv/bin/python -u research/qat/train_qat.py \
      --run /mnt/e/falcon-ocr-qat/stage2b-w4-q4r-1536 \
      --init-from /mnt/e/falcon-ocr-qat/stage2a-w4-q4r-1024/best_model.safetensors \
      --kv-qat q4r --weight-qat w4g32_asym --freeze-vision-embed \
      --max-dimension 1536 --max-steps 1000 --accum 4 --lr 2e-5 --warmup 50
"""
from __future__ import annotations

import argparse
import io
from dataclasses import dataclass
import importlib
import json
import math
import pathlib
import random
import sys
import time
import types

import einops as E
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from safetensors.torch import load_file, save_file
from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.qat.crop_views import student_image  # noqa: E402
from research.page_files import file_sha256, wsl_path  # noqa: E402
PROMPT = "<|image|>Extract the text content from this image.\n<|OCR_PLAIN|>"
BODY_SUFFIXES = (
    ".attention.wqkv.weight",
    ".attention.wo.weight",
    ".feed_forward.w13.weight",
    ".feed_forward.w2.weight",
)


# ---------------------------------------------------------------------------
# Exact Rust rotation & quantization primitives
# ---------------------------------------------------------------------------

def _splitmix64(state: int) -> int:
    mask = (1 << 64) - 1
    z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def build_kv_rotation_matrices(device: torch.device) -> torch.Tensor:
    """Returns `(4, 32, 32)` float32 matrices `M[k] = H_32 @ diag(D[k])`
    matching `src/quant/rotation.rs` (`Temporal, Spatial, ValueLow, ValueHigh`).
    `x @ M[k].T` equals `rotate(x, k)` and `(y @ M[k]) / 32.0` equals `unrotate(y, k)`.
    """
    seed = int.from_bytes(b"KVROTATE", "big")
    gamma = 0x9E3779B97F4A7C15
    mask64 = (1 << 64) - 1
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(5):  # 2^5 = 32
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    mats = []
    for k in range(4):
        bits = _splitmix64((seed + (k + 1) * gamma) & mask64) & 0xFFFFFFFF
        d = torch.tensor([-1.0 if ((bits >> i) & 1) else 1.0 for i in range(32)], dtype=torch.float32)
        mats.append(h * d[None, :])
    return torch.stack(mats, dim=0).to(device)  # (4, 32, 32)


def bf16_up(x: torch.Tensor) -> torch.Tensor:
    """Exact match to Rust's `bf16_up` for non-negative finite FP32 values:
    rounds upward to the smallest representable BF16 >= x.
    """
    b = x.to(torch.bfloat16).float()
    b_u = b.view(torch.int32)
    bumped = (b_u + 0x10000).view(torch.float32)
    return torch.where(b < x, bumped, b)


def fake_quant_q4rot_half(x: torch.Tensor, mat_t: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Fake-quantizes the last dimension (size 32) in the exact Rust `Q4Rot` basis with STE."""
    orig_dtype = x.dtype
    xf = x.float()
    x_rot = torch.matmul(xf, mat_t)
    scale = bf16_up(x_rot.abs().amax(dim=-1, keepdim=True) * (1.0 / 7.0))
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.round(x_rot / safe_scale).clamp(-7.0, 7.0)
    x_rot_q = torch.where(scale > 0.0, q * scale, torch.zeros_like(x_rot))
    x_hat = torch.matmul(x_rot_q, mat) * (1.0 / 32.0)
    return (xf + (x_hat - xf).detach()).to(orig_dtype)


def fake_quant_q8_half(x: torch.Tensor) -> torch.Tensor:
    """Fake-quantizes the last dimension (size 32) in unrotated per-32 Q8 with STE."""
    orig = x.dtype
    xf = x.float()
    scale = bf16_up(xf.abs().amax(dim=-1, keepdim=True) * (1.0 / 127.0))
    safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.round(xf / safe).clamp(-127.0, 127.0)
    xh = torch.where(scale > 0.0, q * scale, torch.zeros_like(xf))
    return (xf + (xh - xf).detach()).to(orig)


def fake_quant_w4g32_asym(w: torch.Tensor) -> torch.Tensor:
    """Asymmetric per-32-input-group uint4 `[0, 15]` with BF16 `(scale, zero)` + STE."""
    orig = w.dtype
    rows, cols = w.shape
    wf = w.float()
    g = wf.view(rows, cols // 32, 32)
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    scale = bf16_up((mx - mn) * (1.0 / 15.0))
    mn_b = mn.to(torch.bfloat16).float()
    safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.round((g - mn_b) / safe).clamp(0.0, 15.0)
    wq = torch.where(scale > 0.0, q * scale + mn_b, mn_b).view(rows, cols)
    return (wf + (wq - wf).detach()).to(orig)


def fake_quant_w4g64(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-64-input-group int4 `[-7, 7]` with BF16 absmax scales + STE."""
    orig = w.dtype
    rows, cols = w.shape
    wf = w.float()
    g = wf.view(rows, cols // 64, 64)
    scale = bf16_up(g.abs().amax(dim=-1, keepdim=True) * (1.0 / 7.0))
    safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.round(g / safe).clamp(-7.0, 7.0)
    wq = torch.where(scale > 0.0, q * scale, torch.zeros_like(g)).view(rows, cols)
    return (wf + (wq - wf).detach()).to(orig)


def fake_quant_w8g64(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-64-input-group int8 `[-127, 127]` with FP32 absmax scales + STE."""
    orig = w.dtype
    rows, cols = w.shape
    wf = w.float()
    g = wf.view(rows, cols // 64, 64)
    scale = g.abs().amax(dim=-1, keepdim=True) * (1.0 / 127.0)
    safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.round(g / safe).clamp(-127.0, 127.0)
    wq = torch.where(scale > 0.0, q * scale, torch.zeros_like(g)).view(rows, cols)
    return (wf + (wq - wf).detach()).to(orig)


# ---------------------------------------------------------------------------
# Full-graph compiled 3D RoPE + Transformer Layers (Falcon-OCR dims)
# ---------------------------------------------------------------------------

def import_falcon_module(model_dir: pathlib.Path):
    pkg = types.ModuleType("pinned_falcon_ocr_qat")
    pkg.__path__ = [str(model_dir.resolve())]
    sys.modules[pkg.__name__] = pkg
    return importlib.import_module("pinned_falcon_ocr_qat.modeling_falcon_ocr")


def precompute_rope_real(mod, freqs_cis: torch.Tensor, freqs_cis_golden: torch.Tensor, pos_t: torch.Tensor, pos_hw: torch.Tensor):
    """Precomputes real `(cos_all, sin_all)` of shape `(B, S, 16, 32)` ONCE per page,
    avoiding `complex64` and `torch.nonzero` graph breaks inside the 22 compiled layers.
    """
    fc = freqs_cis[pos_t.long()]  # (B, S, 16) complex64
    cos_t = fc.real.unsqueeze(2)
    sin_t = fc.imag.unsqueeze(2)
    fg = mod.apply_golden_freqs_cis_to_visual_pos(freqs_cis_golden.float(), pos_hw)
    B, S, _ = pos_hw.shape
    H, D2 = fg.shape[-2], fg.shape[-1]
    vis_mask = (~torch.isnan(pos_hw)).all(dim=-1)
    cos_g = torch.ones((B, S, H, D2), device=pos_t.device, dtype=torch.float32)
    sin_g = torch.zeros((B, S, H, D2), device=pos_t.device, dtype=torch.float32)
    cos_g[vis_mask] = fg.real.reshape(-1, H, D2)
    sin_g[vis_mask] = fg.imag.reshape(-1, H, D2)
    cos_all = torch.cat([cos_t.expand(B, S, H, D2), cos_g], dim=-1).contiguous()
    sin_all = torch.cat([sin_t.expand(B, S, H, D2), sin_g], dim=-1).contiguous()
    return cos_all, sin_all


def apply_real_rope(x: torch.Tensor, cos_all: torch.Tensor, sin_all: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    xr, xi = xf[..., 0::2], xf[..., 1::2]
    yr = xr * cos_all - xi * sin_all
    yi = xr * sin_all + xi * cos_all
    return torch.stack([yr, yi], dim=-1).flatten(-2).to(x.dtype)


def _quant_w(w: torch.Tensor, mode: int, dtype: torch.dtype) -> torch.Tensor:
    # mode: 0=none, 1=w4g32_asym, 2=w4g64, 3=w8g64
    if mode == 1:
        return fake_quant_w4g32_asym(w).to(dtype)
    if mode == 2:
        return fake_quant_w4g64(w).to(dtype)
    if mode == 3:
        return fake_quant_w8g64(w).to(dtype)
    return w.to(dtype)


@torch.compile(dynamic=True, fullgraph=True)
def _compiled_teacher_layer(h, wqkv, wo, sinks, w13, w2, cos_all, sin_all, full_mask):
    qkv = F.linear(F.rms_norm(h, (768,)), wqkv)
    xq, xk, xv = qkv.split((1024, 512, 512), dim=-1)
    B, S, _ = xq.shape
    xq = F.rms_norm(xq.view(B, S, 16, 64), (64,))
    xk = F.rms_norm(xk.view(B, S, 8, 64), (64,))
    xv = xv.view(B, S, 8, 64)
    xk = xk.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64)
    xv = xv.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64)
    xq = apply_real_rope(xq, cos_all, sin_all).transpose(1, 2)
    xk = apply_real_rope(xk, cos_all, sin_all).transpose(1, 2)
    xv = xv.transpose(1, 2)
    output, aux = flex_attention(xq, xk, xv, block_mask=full_mask, return_aux=AuxRequest(lse=True))
    sink_scale = torch.sigmoid(aux.lse.float() - sinks.float().view(1, 16, 1))
    output = (output.float() * sink_scale.unsqueeze(-1)).to(h.dtype)
    output = output.transpose(1, 2).contiguous().view(B, S, 1024)
    h = h + F.linear(output, wo)
    w13_out = F.linear(F.rms_norm(h, (768,)), w13)
    g = w13_out.view(B, S, 2304, 2)
    return h + F.linear(F.relu(g[..., 0]).square() * g[..., 1], w2)


@torch.compile(dynamic=True, fullgraph=True)
def _compiled_student_layer_split(
    h, wqkv, wo, sinks, w13, w2, cos_all, sin_all, prompt_len, prefill_mask, decode_mask, rt, rm, w_mode: int | tuple[int, ...], kv_mode: int
):
    # kv_mode: 1=q4r, 2=q8
    modes = (w_mode,) * 4 if isinstance(w_mode, int) else w_mode
    wqkv_w = _quant_w(wqkv, modes[0], h.dtype)
    wo_w = _quant_w(wo, modes[1], h.dtype)
    w13_w = _quant_w(w13, modes[2], h.dtype)
    w2_w = _quant_w(w2, modes[3], h.dtype)

    qkv = F.linear(F.rms_norm(h, (768,)), wqkv_w)
    xq, xk, xv = qkv.split((1024, 512, 512), dim=-1)
    B, S, _ = xq.shape
    xq = F.rms_norm(xq.view(B, S, 16, 64), (64,))
    xk = F.rms_norm(xk.view(B, S, 8, 64), (64,))
    xv_raw = xv.view(B, S, 8, 64)

    # Quantize V at 8 KV heads BEFORE repeat_kv (2x less V fake-quant work, bit-identical)
    if kv_mode == 1:
        xv_q_raw = torch.cat([
            fake_quant_q4rot_half(xv_raw[..., :32], rt[2], rm[2]),
            fake_quant_q4rot_half(xv_raw[..., 32:], rt[3], rm[3]),
        ], dim=-1)
    else:
        xv_q_raw = torch.cat([
            fake_quant_q8_half(xv_raw[..., :32]),
            fake_quant_q8_half(xv_raw[..., 32:]),
        ], dim=-1)

    xk = xk.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64)
    xv = xv_raw.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64).transpose(1, 2)
    xv_q = xv_q_raw.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64).transpose(1, 2)
    xq = apply_real_rope(xq, cos_all, sin_all).transpose(1, 2)
    xk = apply_real_rope(xk, cos_all, sin_all).transpose(1, 2)

    out_pre, aux_pre = flex_attention(
        xq[:, :, :prompt_len], xk[:, :, :prompt_len], xv[:, :, :prompt_len],
        block_mask=prefill_mask, return_aux=AuxRequest(lse=True),
    )
    if kv_mode == 1:
        xk_q = torch.cat([
            fake_quant_q4rot_half(xk[..., :32], rt[0], rm[0]),
            fake_quant_q4rot_half(xk[..., 32:], rt[1], rm[1]),
        ], dim=-1)
    else:
        xk_q = torch.cat([
            fake_quant_q8_half(xk[..., :32]),
            fake_quant_q8_half(xk[..., 32:]),
        ], dim=-1)

    out_dec, aux_dec = flex_attention(
        xq[:, :, prompt_len:], xk_q, xv_q,
        block_mask=decode_mask, return_aux=AuxRequest(lse=True),
    )
    output = torch.cat([out_pre, out_dec], dim=2)
    lse = torch.cat([aux_pre.lse, aux_dec.lse], dim=2)
    sink_scale = torch.sigmoid(lse.float() - sinks.float().view(1, 16, 1))
    output = (output.float() * sink_scale.unsqueeze(-1)).to(h.dtype)
    output = output.transpose(1, 2).contiguous().view(B, S, 1024)
    h = h + F.linear(output, wo_w)
    w13_out = F.linear(F.rms_norm(h, (768,)), w13_w)
    g = w13_out.view(B, S, 2304, 2)
    return h + F.linear(F.relu(g[..., 0]).square() * g[..., 1], w2_w)


@torch.compile(dynamic=True, fullgraph=True)
def _compiled_student_layer_full(h, wqkv, wo, sinks, w13, w2, cos_all, sin_all, full_mask, w_mode: int):
    wqkv_w = _quant_w(wqkv, w_mode, h.dtype)
    wo_w = _quant_w(wo, w_mode, h.dtype)
    w13_w = _quant_w(w13, w_mode, h.dtype)
    w2_w = _quant_w(w2, w_mode, h.dtype)
    return _compiled_teacher_layer(h, wqkv_w, wo_w, sinks, w13_w, w2_w, cos_all, sin_all, full_mask)


def make_prefill_mask(tokens_1d: torch.Tensor, img_cls_id: int, img_end_id: int, device: torch.device):
    p = tokens_1d.shape[0]
    img_start = int((tokens_1d == img_cls_id).nonzero(as_tuple=False)[0].item())
    img_end = int((tokens_1d == img_end_id).nonzero(as_tuple=False)[0].item())

    def mask_mod(b, h, q_idx, kv_idx):
        causal = q_idx >= kv_idx
        both_img = (q_idx >= img_start) & (q_idx < img_end) & (kv_idx >= img_start) & (kv_idx < img_end)
        return causal | both_img

    return create_block_mask(mask_mod, B=1, H=1, Q_LEN=p, KV_LEN=p, device=device)


def make_decode_mask(prompt_len: int, gen_len: int, device: torch.device):
    total = prompt_len + gen_len

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx + prompt_len) >= kv_idx

    return create_block_mask(mask_mod, B=1, H=1, Q_LEN=gen_len, KV_LEN=total, device=device)


def make_full_mask(tokens_1d: torch.Tensor, img_cls_id: int, img_end_id: int, device: torch.device):
    return make_prefill_mask(tokens_1d, img_cls_id, img_end_id, device)


WEIGHT_MODE_MAP = {"none": 0, "w4g32_asym": 1, "w4g64": 2, "w8g64": 3}


class QATFalconWrapper(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        mod,
        kv_qat: str,
        weight_qat: str,
        kv_q8_layers: set[int],
        rot_mats: torch.Tensor,
        is_teacher: bool = False,
    ):
        super().__init__()
        self.model = model
        self.mod = mod
        self.kv_qat = kv_qat
        self.weight_qat = weight_qat
        self.w_mode = WEIGHT_MODE_MAP[weight_qat]
        self.kv_q8_layers = kv_q8_layers
        self.is_teacher = is_teacher
        self.register_buffer("rot_mats", rot_mats, persistent=False)
        self.register_buffer("rot_mats_t", rot_mats.transpose(-1, -2).contiguous(), persistent=False)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        cos_all: torch.Tensor,
        sin_all: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_mask: torch.Tensor,
        prompt_len: int,
        prefill_mask,
        decode_mask,
        full_mask,
    ) -> torch.Tensor:
        m = self.model
        c = m.config
        h = m.tok_embeddings(tokens).to(torch.bfloat16)
        pv = pixel_values.to(torch.bfloat16)
        pm = pixel_mask.to(torch.bfloat16)
        patches = E.rearrange(
            pv,
            "n (t pt) (h ph) (w pw) c -> n (t h w) (pt ph pw c)",
            pt=c.temporal_patch_size,
            ph=c.spatial_patch_size,
            pw=c.spatial_patch_size,
        )
        patch_mask = E.rearrange(
            pm,
            "n (t pt) (h ph) (w pw) -> (n t h w) (pt ph pw)",
            pt=c.temporal_patch_size,
            ph=c.spatial_patch_size,
            pw=c.spatial_patch_size,
        ).any(dim=-1)
        valid_patches = E.rearrange(patches, "n p c -> (n p) c")[patch_mask]
        valid_feats = F.linear(valid_patches, m.img_projector.weight.to(torch.bfloat16))
        img_mask_h = E.repeat(tokens == c.img_id, "b s -> b s d", d=h.size(-1))
        h = torch.masked_scatter(h, img_mask_h, valid_feats)

        use_split = (not self.is_teacher) and (self.kv_qat != "none") and (decode_mask is not None)
        for i in range(c.n_layers):
            layer = m.layers[str(i)]
            a, f = layer.attention, layer.feed_forward
            if self.is_teacher:
                h = _compiled_teacher_layer(
                    h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight, cos_all, sin_all, full_mask
                )
            elif use_split:
                kv_mode = 2 if (i in self.kv_q8_layers or self.kv_qat == "q8") else 1
                h = _compiled_student_layer_split(
                    h,
                    a.wqkv.weight,
                    a.wo.weight,
                    a.sinks,
                    f.w13.weight,
                    f.w2.weight,
                    cos_all,
                    sin_all,
                    prompt_len,
                    prefill_mask,
                    decode_mask,
                    self.rot_mats_t,
                    self.rot_mats,
                    self.w_mode,
                    kv_mode,
                )
            else:
                h = _compiled_student_layer_full(
                    h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight, cos_all, sin_all, full_mask, self.w_mode
                )

        return F.rms_norm(h, (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)

    def head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.model.output.weight.to(hidden.dtype))


# ---------------------------------------------------------------------------
# Dataset (reads fast Stage-3 JSONL index)
# ---------------------------------------------------------------------------

def is_looping(y: list[int]) -> bool:
    tail = y[-192:]
    return any(len(tail) >= 3 * p and tail[-p:] == tail[-2 * p:-p] == tail[-3 * p:-2 * p] for p in range(1, 65))


def load_stage3_records(
    outputs_dir: pathlib.Path | None,
    manifest_path: pathlib.Path | None,
    index_path: pathlib.Path | None = None,
    decontam_path: pathlib.Path | None = None,
) -> list[dict]:
    if index_path is not None and index_path.exists():
        records = []
        with index_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
    if outputs_dir is None or manifest_path is None:
        raise ValueError("provide --index (existing JSONL) or both --outputs and --manifest")
    excluded = set()
    if decontam_path is not None and decontam_path.exists():
        excluded = set(json.loads(decontam_path.read_text()))
    pages = {json.loads(l)["id"]: json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()}
    records = []
    for f in sorted(outputs_dir.glob("*.json")):
        r = json.loads(f.read_text())
        page = pages.get(r["id"])
        if page is None or r["id"] in excluded:
            continue
        toks = r.get("token_ids", [])
        if len(toks) < 16:
            continue
        if r.get("finish_reason") != "stop" and is_looping(toks):
            continue
        records.append({"id": r["id"], "path": wsl_path(page["path"]), "token_ids": toks})
    return records


def prepare_transcript(record, prompt_len, max_total_tokens, max_gen_tokens):
    max_gen = min(max_gen_tokens, max_total_tokens - prompt_len)
    if max_gen < 8:
        return None
    targets = record["token_ids"][:max_gen]
    extra_ids = list(targets[:-1])
    # Keep flex_attention's decode Q block count >1. The loss only indexes targets.
    if len(extra_ids) < 256:
        extra_ids.extend([0] * (256 - len(extra_ids)))
    return targets, extra_ids


def append_decode_history(prompt_tokens, pos_t, pos_hw, extra_ids):
    extra_len = len(extra_ids)
    extra = torch.tensor([extra_ids], dtype=prompt_tokens.dtype)
    tokens = torch.cat([prompt_tokens, extra], dim=1)
    last_t = int(pos_t[0, -1])
    time_coords = torch.cat([pos_t, torch.arange(last_t + 1, last_t + 1 + extra_len, dtype=pos_t.dtype)[None]], dim=1)
    spatial_coords = torch.cat(
        [pos_hw, torch.full((1, extra_len, pos_hw.shape[2]), float("nan"), dtype=pos_hw.dtype)], dim=1
    )
    return tokens, time_coords, spatial_coords


@dataclass(eq=False, repr=False)
class TranscriptDataset(Dataset):
    records: list[dict]
    mod: object
    config: object
    tokenizer: object
    max_total_tokens: int
    max_gen_tokens: int

    def __len__(self):
        return len(self.records)


def maybe_augment_camera(img: Image.Image, prob: float) -> Image.Image:
    if prob <= 0.0 or random.random() >= prob:
        return img
    # 1. Slight brightness/contrast shift (camera lighting)
    if random.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.15))
    if random.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.20))
    # 2. Slight rotation (+/- 1.5 degrees) on white/warm background
    if random.random() < 0.4:
        angle = random.uniform(-1.5, 1.5)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(245, 243, 238))
    # 3. JPEG compression artifact (phone photo / web scan)
    if random.random() < 0.6:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(60, 88))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


@dataclass(eq=False, repr=False)
class PageDataset(TranscriptDataset):
    max_dimension: int = 1536
    student_dims: tuple[int, ...] = ()
    student_dim_probs: tuple[float, ...] = (1.0,)
    aug_prob: float = 0.0

    def __getitem__(self, idx: int):
        r = self.records[idx]
        try:
            with Image.open(r["path"]) as source:
                image = source.copy() if "crop_view" in r else source.convert("RGB")
            if self.aug_prob > 0.0:
                image = maybe_augment_camera(image, self.aug_prob)
            if "crop_view" in r:
                crop = not self.student_dims and r["crop_view"]
                teacher_image = student_image(self.mod, image, self.max_dimension, crop)
            else:
                teacher_image = image
            t_batch = self.mod.process_batch(
                self.tokenizer,
                self.config,
                [(teacher_image, PROMPT)],
                max_length=self.config.max_seq_len,
                min_dimension=1 if "crop_view" in r else 64,
                max_dimension=self.max_dimension,
            )
        except Exception as exc:
            if "crop_view" in r:
                raise ValueError(f"could not prepare teacher view for {r['id']} at {r['path']}") from exc
            return None
        t_prompt_tokens = t_batch["tokens"]
        t_prompt_len = t_prompt_tokens.shape[1]
        transcript = prepare_transcript(r, t_prompt_len, self.max_total_tokens, self.max_gen_tokens)
        if transcript is None:
            return None
        y, extra_ids = transcript
        t_tokens_all, t_pos_t_all, t_pos_hw_all = append_decode_history(
            t_prompt_tokens, t_batch["pos_t"], t_batch["pos_hw"], extra_ids,
        )
        targets = torch.tensor(y, dtype=torch.long)

        item = {
            "id": r["id"],
            "tokens": t_tokens_all,
            "pos_t": t_pos_t_all,
            "pos_hw": t_pos_hw_all,
            "pixel_values": t_batch["pixel_values"],
            "pixel_mask": t_batch["pixel_mask"],
            "prompt_len": t_prompt_len,
            "targets": targets,
        }
        if not self.student_dims:
            return item

        # Sample student resolution (cross-resolution distillation when s_dim < max_dimension)
        if len(self.student_dims) == 1:
            s_dim = self.student_dims[0]
        else:
            s_dim = random.choices(self.student_dims, weights=self.student_dim_probs, k=1)[0]

        same_view = not r.get("crop_view") and (s_dim >= self.max_dimension or
                                                (min(image.size) >= 64 and max(image.size) <= s_dim))
        if same_view:
            s_view = None
        else:
            try:
                if "crop_view" in r:
                    image = student_image(self.mod, image, s_dim, r["crop_view"])
                s_batch = self.mod.process_batch(
                    self.tokenizer, self.config, [(image, PROMPT)],
                    max_length=self.config.max_seq_len,
                    min_dimension=1 if "crop_view" in r else 64, max_dimension=s_dim,
                )
                s_tokens, s_pos_t, s_pos_hw = append_decode_history(
                    s_batch["tokens"], s_batch["pos_t"], s_batch["pos_hw"], extra_ids,
                )
                s_view = {
                    "pixel_values": s_batch["pixel_values"],
                    "pixel_mask": s_batch["pixel_mask"],
                    "tokens": s_tokens,
                    "pos_t": s_pos_t,
                    "pos_hw": s_pos_hw,
                    "prompt_len": s_batch["tokens"].shape[1],
                }
            except Exception as exc:
                if "crop_view" in r:
                    raise ValueError(f"could not prepare student view for {r['id']} at {r['path']}") from exc
                return None

        item.update(s_dim=s_dim, same_view=same_view, s_view=s_view)
        return item


def collate_single(batch):
    return batch[0]


# ---------------------------------------------------------------------------
# Chunked KL + optional CE loss (memory-safe for V = 65,536)
# ---------------------------------------------------------------------------

def frozen_head_kl(student, teacher, hidden, reference_hidden, chunk_size):
    """Full-vocabulary KL and its exact analytic hidden gradient with bounded workspace."""
    n = len(hidden)
    needs_grad = torch.is_grad_enabled() and hidden.requires_grad
    with torch.no_grad():
        total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        flips = torch.zeros((), dtype=torch.long, device=hidden.device)
        weight = student.model.output.weight
        if weight.requires_grad or weight.dtype != torch.float32:
            raise ValueError("the deployment output projection requires frozen FP32 weights")
        grads = []
        for sh, th in zip(hidden.split(chunk_size), reference_hidden.split(chunk_size)):
            logits = F.linear(sh.float(), weight)
            teacher_logits = teacher.head_logits(th).float()
            flips += (logits.argmax(-1) != teacher_logits.argmax(-1)).sum()
            probabilities = teacher_logits.softmax(-1)
            logp = logits.log_softmax(-1)
            total += F.kl_div(logp, probabilities, reduction="sum")
            if needs_grad:
                grads.append(((logp.exp() - probabilities) @ weight) / n)
    loss = total / n
    if needs_grad:
        # The linear term vanishes in the forward pass and propagates dKL/dhidden.
        delta = hidden.float() - hidden.detach().float()
        loss = loss + (delta * torch.cat(grads)).sum()
    return loss, float(total.item()), int(flips.item()), n


def chunked_distill_loss(
    student: QATFalconWrapper,
    teacher: QATFalconWrapper,
    s_hidden: torch.Tensor,
    t_hidden: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float,
    ce_weight: float,
    temp: float,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, float, int, int]:
    if getattr(student, "fp32_student_head", False) and (kl_weight, ce_weight, temp) == (1., 0., 1.):
        return frozen_head_kl(student, teacher, s_hidden, t_hidden, chunk_size)
    n = targets.shape[0]
    total_loss = s_hidden.new_zeros((), dtype=torch.float32)
    kl_sum = 0.0
    flips = 0
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sh = s_hidden[start:end]
        th = t_hidden[start:end]
        s_logits = student.head_logits(sh).float()
        with torch.no_grad():
            t_logits = teacher.head_logits(th).float()
            t_probs = F.softmax(t_logits / temp, dim=-1)
            flips += int((s_logits.argmax(dim=-1) != t_logits.argmax(dim=-1)).sum().item())
        s_logp = F.log_softmax(s_logits / temp, dim=-1)
        kl = F.kl_div(s_logp, t_probs, reduction="batchmean") * (temp * temp)
        weight = (end - start) / n
        if ce_weight > 0.0:
            ce = F.cross_entropy(s_logits, targets[start:end])
            total_loss = total_loss + (kl_weight * kl + ce_weight * ce) * weight
        else:
            total_loss = total_loss + (kl_weight * kl) * weight
        kl_sum += float(kl.detach().item()) * (end - start)
    return total_loss, kl_sum, flips, n


@torch.no_grad()
def evaluate_val(
    student: QATFalconWrapper,
    teacher: QATFalconWrapper,
    mod,
    val_items: list[dict],
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
) -> dict:
    student.eval()
    kl_total = 0.0
    flips_total = 0
    tokens_total = 0
    decode_flips = 0
    decode_tokens = 0
    for item in val_items:
        tokens = item["tokens"].to(device)
        pos_t = item["pos_t"].to(device)
        pos_hw = item["pos_hw"].to(device)
        pv = item["pixel_values"].to(device)
        pm = item["pixel_mask"].to(device)
        prompt_len = item["prompt_len"]
        targets = item["targets"].to(device)
        gen_len = tokens.shape[1] - prompt_len

        cos_all, sin_all = precompute_rope_real(mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, pos_t, pos_hw)
        full_mask = make_full_mask(tokens[0], img_cls_id, img_end_id, device)
        prefill_mask = make_prefill_mask(tokens[0, :prompt_len], img_cls_id, img_end_id, device)
        decode_mask = make_decode_mask(prompt_len, gen_len, device) if gen_len > 0 else None

        t_h = teacher.forward_hidden(tokens, cos_all, sin_all, pv, pm, prompt_len, None, None, full_mask)
        s_h = student.forward_hidden(tokens, cos_all, sin_all, pv, pm, prompt_len, prefill_mask, decode_mask, full_mask)

        t_sel = t_h[0, prompt_len - 1 : prompt_len - 1 + targets.shape[0]]
        s_sel = s_h[0, prompt_len - 1 : prompt_len - 1 + targets.shape[0]]
        _, kl_sum, flips, n = chunked_distill_loss(student, teacher, s_sel, t_sel, targets, 1.0, 0.0, 1.0)
        kl_total += kl_sum
        flips_total += flips
        tokens_total += n
        if n > 1:
            _, _, df, dn = chunked_distill_loss(student, teacher, s_sel[1:], t_sel[1:], targets[1:], 1.0, 0.0, 1.0)
            decode_flips += df
            decode_tokens += dn
    student.train()
    return {
        "val_kl": kl_total / max(tokens_total, 1),
        "val_flip_pct": 100.0 * flips_total / max(tokens_total, 1),
        "val_decode_flip_pct": 100.0 * decode_flips / max(decode_tokens, 1),
        "val_tokens": tokens_total,
    }


def save_student_safetensors(student: QATFalconWrapper, path: pathlib.Path, extra_meta: dict[str, str]):
    """Saves student master weights in exact FP32 HuggingFace/Rust checkpoint format
    (zero-copy mmap in Rust, lossless resume across curriculum phases).
    """
    state = {}
    for k, v in student.model.state_dict().items():
        if k == "freqs_cis":
            continue
        state[k] = v.detach().float().cpu().contiguous()
    save_file(state, str(path), metadata=extra_meta)


def w4g32_asym_tensors(base, weight):
    rows, cols = weight.shape
    g = weight.detach().float().reshape(rows, cols // 32, 32)
    mn, mx = g.amin(dim=-1, keepdim=True), g.amax(dim=-1, keepdim=True)
    scale = bf16_up((mx - mn) * (1.0 / 15.0))
    zero = mn.to(torch.bfloat16).float()
    q = ((g - zero) / torch.where(scale > 0, scale, 1.)).round().clamp(0, 15).to(torch.uint8)
    # Each byte stores inputs j and j+16 from a group of 32.
    return {base + ".qweight": (q[..., :16] | (q[..., 16:] << 4)).reshape(rows, cols//2).cpu().contiguous(),
            base + ".scales": scale.squeeze(-1).bfloat16().cpu().contiguous(),
            base + ".zeros": zero.squeeze(-1).bfloat16().cpu().contiguous()}


def overlay_provenance(source_sha256: str | None) -> dict[str, str]:
    """Overlay metadata naming the base checkpoint the overlay was trained on.

    The Rust loader keeps the embeddings and LM head of the checkpoint it is
    given and takes the body from the overlay, so a verified load requires
    `source_sha256` and compares it with the pinned checkpoint digest
    (`src/model/load.rs`). An overlay written without it (`None`, unit tests)
    only loads with `--allow-unverified-weights`.
    """
    return {} if source_sha256 is None else {"source_sha256": source_sha256}


def save_w4g32_asym_overlay(student: QATFalconWrapper, path: pathlib.Path, source_sha256: str | None = None):
    """Exports packed asymmetric uint4 `[0, 15]` body weights (split-half layout:
    low nibble = cols 0..16, high nibble = cols 16..32 of each 32-col group) + BF16
    `(scales, zeros)` matching `fake_quant_w4g32_asym` bit-for-bit for Rust AVX-512F.
    `source_sha256` is the digest of the checkpoint the run started from.
    """
    tensors = {}
    for name, param in student.model.named_parameters():
        if not name.endswith(BODY_SUFFIXES):
            continue
        tensors.update(w4g32_asym_tensors(name.removesuffix(".weight"), param))
    save_file(
        tensors,
        str(path),
        metadata={
            "format": "falcon-ocr-w4g32-asym-v1",
            "group_size": "32",
            "packing": "split16",
            **overlay_provenance(source_sha256),
        },
    )


def save_w4g64_overlay(student: QATFalconWrapper, path: pathlib.Path):
    """Exports packed symmetric int4 `[-7, 7]` body weights + BF16 group-64 scales."""
    tensors = {}
    for name, param in student.model.named_parameters():
        if not name.endswith(BODY_SUFFIXES):
            continue
        w = param.detach().float()
        rows, cols = w.shape
        g = w.view(rows, cols // 64, 64)
        scale = bf16_up(g.abs().amax(dim=-1, keepdim=True) * (1.0 / 7.0))
        safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        q = torch.round(g / safe).clamp(-7.0, 7.0).to(torch.int8).view(rows, cols)
        q_u8 = (q & 0x0F).to(torch.uint8)
        packed = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)).cpu().contiguous()
        scales_bf16 = scale.squeeze(-1).to(torch.bfloat16).cpu().contiguous()
        base = name[: -len(".weight")]
        tensors[f"{base}.qweight"] = packed
        tensors[f"{base}.scales"] = scales_bf16
    save_file(
        tensors,
        str(path),
        metadata={"format": "falcon-ocr-w4g64-v1", "group_size": "64", "symmetric_range": "-7..7"},
    )


def _save_overlay_if_w4(
    student: QATFalconWrapper,
    weight_qat: str,
    run_dir: pathlib.Path,
    prefix: str,
    source_sha256: str | None = None,
):
    if weight_qat == "w4g32_asym":
        save_w4g32_asym_overlay(student, run_dir / f"{prefix}_w4g32_asym.safetensors", source_sha256)
    elif weight_qat == "w4g64":
        save_w4g64_overlay(student, run_dir / f"{prefix}_w4g64.safetensors")


def cosine_scheduler(optimizer, args, *, floor: float):
    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return max(step, 1) / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.max_steps - args.warmup, 1)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_frozen_bf16_teacher_model(mod, config, source, device):
    model = mod.FalconOCRForCausalLM(config)
    model.load_state_dict(source, strict=True, assign=True)
    for _, param in model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.bfloat16)
        param.requires_grad_(False)
    model.freqs_cis_golden = source["freqs_cis_golden"].float().to(device)
    model._weights_fused = False
    model._ensure_device_buffers()
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--init-from", type=pathlib.Path, default=None, help="Optional safetensors to initialize student")
    p.add_argument("--outputs", type=pathlib.Path, default=None, help="Directory of stage3 per-page JSON outputs")
    p.add_argument("--manifest", type=pathlib.Path, default=None, help="Stage3 manifest.jsonl")
    p.add_argument("--index", type=pathlib.Path, default=None, help="Pre-built JSONL training index")
    p.add_argument("--decontam", type=pathlib.Path, default=None, help="Optional JSON list of excluded page IDs")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--kv-qat", choices=["none", "q4r", "q8"], default="q4r")
    p.add_argument("--weight-qat", choices=["none", "w4g32_asym", "w4g64", "w8g64"], default="none")
    p.add_argument("--kv-q8-layers", type=str, default="", help="Comma-separated layer IDs to keep in Q8 KV")
    p.add_argument("--max-steps", type=int, default=1000, help="Optimizer steps (with --accum pages per step)")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument("--ce-weight", type=float, default=0.0)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--max-dimension", type=int, default=1536, help="Training image max side (val always uses 1536)")
    p.add_argument("--max-total-tokens", type=int, default=10240)
    p.add_argument("--max-gen-tokens", type=int, default=1536)
    p.add_argument("--val-pages", type=int, default=24)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--freeze-vision-embed", action="store_true", help="Freeze tok_embeddings, img_projector, output")
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._inductor.config.triton.cudagraphs = False

    kv_q8_layers = {int(x) for x in args.kv_q8_layers.split(",") if x.strip()}
    print(
        f"[qat] run={args.run} kv_qat={args.kv_qat} weight_qat={args.weight_qat} "
        f"max_dim={args.max_dimension} lr={args.lr} wd={args.weight_decay} accum={args.accum}"
    )
    print(f"[qat] gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")

    mod = import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = build_kv_rotation_matrices(device)
    eye32 = torch.eye(32, device=device)
    for k in range(4):
        err = (rot_mats[k] @ rot_mats[k].T - 32.0 * eye32).abs().max().item()
        assert err == 0.0, f"Rotation matrix {k} non-orthogonal: err={err}"

    # Load frozen BF16 teacher (preserving exact FP32 freqs_cis_golden & complex64 freqs_cis)
    # Recorded in every exported overlay so the Rust loader can tell which
    # base checkpoint (embeddings, LM head) the overlay belongs to.
    source_sha256 = file_sha256(args.model_dir / "model.safetensors")
    source = load_file(str(args.model_dir / "model.safetensors"))
    teacher_model = load_frozen_bf16_teacher_model(mod, config, source, device)
    assert teacher_model.freqs_cis.is_complex(), "teacher freqs_cis must be complex64"
    teacher = QATFalconWrapper(teacher_model, mod, "none", "none", set(), rot_mats, is_teacher=True).eval()

    # Load trainable FP32 master-weight student
    student_source = load_file(str(args.init_from)) if args.init_from else source
    student_model = mod.FalconOCRForCausalLM(config)
    student_model.load_state_dict(student_source, strict=True, assign=True)
    for _, param in student_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
    student_model.freqs_cis_golden = student_source["freqs_cis_golden"].float().to(device)
    student_model._weights_fused = False
    student_model._ensure_device_buffers()
    assert student_model.freqs_cis.is_complex(), "student freqs_cis must be complex64"
    student_model.train()
    if args.freeze_vision_embed:
        for name, param in student_model.named_parameters():
            if name.startswith(("tok_embeddings.", "img_projector.", "output.")):
                param.requires_grad_(False)
    student = QATFalconWrapper(student_model, mod, args.kv_qat, args.weight_qat, kv_q8_layers, rot_mats, is_teacher=False).train()

    trainable = [p for p in student.parameters() if p.requires_grad]
    print(f"[qat] trainable params: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True)
    scheduler = cosine_scheduler(optimizer, args, floor=0.05)

    # Load Stage 3 pages + deterministic 1536px validation split
    t0 = time.time()
    records = load_stage3_records(args.outputs, args.manifest, args.index, args.decontam)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    val_records = records[: args.val_pages]
    train_records = records[args.val_pages :]
    print(f"[qat] loaded {len(train_records)} train + {len(val_records)} val pages in {time.time() - t0:.1f}s")

    # ALWAYS validate at full 1536px so curriculum runs track true 1536px accuracy
    val_ds = PageDataset(val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, max_dimension=1536)
    val_items = [x for i in range(len(val_ds)) if (x := val_ds[i]) is not None]
    print(f"[qat] val items (1536px): {len(val_items)} pages, {sum(x['targets'].shape[0] for x in val_items)} tokens")

    metrics_path = args.run / "metrics.jsonl"
    meta = {"kv_qat": args.kv_qat, "weight_qat": args.weight_qat, "kv_q8_layers": args.kv_q8_layers}

    val0 = evaluate_val(student, teacher, mod, val_items, config.image_cls_token_id, config.img_end_id, device)
    print(
        f"[step     0] VAL@1536 kl={val0['val_kl']:.5f} flip={val0['val_flip_pct']:.2f}% "
        f"decode_flip={val0['val_decode_flip_pct']:.2f}%"
    )
    with metrics_path.open("a") as f:
        f.write(json.dumps({"step": 0, **val0}) + "\n")
    best_kl = val0["val_kl"]

    train_ds = PageDataset(
        train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, max_dimension=args.max_dimension
    )
    step = 0
    micro = 0
    acc_loss = 0.0
    acc_kl = 0.0
    acc_flips = 0
    acc_toks = 0
    log_pages = 0
    t_log = time.time()
    optimizer.zero_grad(set_to_none=True)

    epoch = 0
    while step < args.max_steps:
        epoch += 1
        loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=args.workers,
            collate_fn=collate_single,
            pin_memory=True,
            prefetch_factor=4 if args.workers > 0 else None,
            persistent_workers=args.workers > 0,
        )
        for item in loader:
            if item is None:
                continue
            tokens = item["tokens"].to(device, non_blocking=True)
            pos_t = item["pos_t"].to(device, non_blocking=True)
            pos_hw = item["pos_hw"].to(device, non_blocking=True)
            pv = item["pixel_values"].to(device, non_blocking=True)
            pm = item["pixel_mask"].to(device, non_blocking=True)
            prompt_len = item["prompt_len"]
            targets = item["targets"].to(device, non_blocking=True)
            gen_len = tokens.shape[1] - prompt_len

            cos_all, sin_all = precompute_rope_real(mod, teacher_model.freqs_cis, teacher_model.freqs_cis_golden, pos_t, pos_hw)
            full_mask = make_full_mask(tokens[0], config.image_cls_token_id, config.img_end_id, device)
            prefill_mask = make_prefill_mask(tokens[0, :prompt_len], config.image_cls_token_id, config.img_end_id, device)
            decode_mask = make_decode_mask(prompt_len, gen_len, device) if gen_len > 0 else None

            with torch.no_grad():
                t_h = teacher.forward_hidden(tokens, cos_all, sin_all, pv, pm, prompt_len, None, None, full_mask)
            s_h = student.forward_hidden(tokens, cos_all, sin_all, pv, pm, prompt_len, prefill_mask, decode_mask, full_mask)

            t_sel = t_h[0, prompt_len - 1 : prompt_len - 1 + targets.shape[0]]
            s_sel = s_h[0, prompt_len - 1 : prompt_len - 1 + targets.shape[0]]
            loss, kl_sum, flips, n = chunked_distill_loss(
                student, teacher, s_sel, t_sel, targets, args.kl_weight, args.ce_weight, args.temp
            )
            (loss / args.accum).backward()

            acc_loss += float(loss.detach().item())
            acc_kl += kl_sum
            acc_flips += flips
            acc_toks += n
            log_pages += 1
            micro += 1

            if micro % args.accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % args.log_every == 0 or step == 1:
                    dt = time.time() - t_log
                    pages_s = log_pages / max(dt, 1e-6)
                    lr = scheduler.get_last_lr()[0]
                    avg_loss = acc_loss / max(log_pages, 1)
                    avg_kl = acc_kl / max(acc_toks, 1)
                    flip_pct = 100.0 * acc_flips / max(acc_toks, 1)
                    print(
                        f"[step {step:5d}/{args.max_steps}] ep={epoch} lr={lr:.2e} loss={avg_loss:.5f} "
                        f"kl={avg_kl:.5f} flip={flip_pct:.2f}% gnorm={grad_norm:.2f} {pages_s:.2f} pages/s"
                    )
                    acc_loss = 0.0
                    acc_kl = 0.0
                    acc_flips = 0
                    acc_toks = 0
                    log_pages = 0
                    t_log = time.time()

                if step % args.eval_every == 0 or step == args.max_steps:
                    val = evaluate_val(student, teacher, mod, val_items, config.image_cls_token_id, config.img_end_id, device)
                    print(
                        f"[step {step:5d}] VAL@1536 kl={val['val_kl']:.5f} flip={val['val_flip_pct']:.2f}% "
                        f"decode_flip={val['val_decode_flip_pct']:.2f}% (best_kl={best_kl:.5f})"
                    )
                    with metrics_path.open("a") as f:
                        f.write(json.dumps({"step": step, **val}) + "\n")
                    save_student_safetensors(student, args.run / "last_model.safetensors", {**meta, "step": str(step)})
                    _save_overlay_if_w4(student, args.weight_qat, args.run, "last", source_sha256)
                    if val["val_kl"] < best_kl:
                        best_kl = val["val_kl"]
                        save_student_safetensors(student, args.run / "best_model.safetensors", {**meta, "step": str(step)})
                        _save_overlay_if_w4(student, args.weight_qat, args.run, "best", source_sha256)
                        print(f"[step {step:5d}] -> saved new BEST checkpoint (kl={best_kl:.5f})")
                    t_log = time.time()

                if step >= args.max_steps:
                    break


if __name__ == "__main__":
    main()
