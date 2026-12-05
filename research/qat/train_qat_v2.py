#!/usr/bin/env python3
"""V2 High-Throughput QAT + Multi-Layer Feature & Logit Distillation Trainer for Falcon-OCR (RTX 5090).

Upgrades over V1 (`train_qat.py`):
  1. Pure 1536px training from Step 0 (eliminates 1024px micro-superscript/math blur).
  2. Data-driven mixed precision (`--w8-layers 5,6,7,8`): keeps the 4 most sensitive
     visual-to-language bridge layers in W8G64 (+14 MB) and the remaining 18 layers in
     W4G32-Asym (128 MB total body vs 193 MB W8), cutting single-layer W4 error by >45%.
  3. LSQ+ learnable `(scale, zero)` per 32-weight group with exact BF16 STE, letting QAT
     optimally clip outlier weights while exporting 100% bit-identical `falcon-ocr-w4g32-asym-v2`
     overlays for the Rust AVX-512F + VNNI engine.
  4. Multi-layer hidden-state feature distillation on layers (2, 11, 19, 21) across BOTH
     image prefix tokens and decode tokens, directly supervising fine visual features and
     keeping (h2, h11, h19) locked to the EAGLE-3 draft head geometry.
  5. Unfrozen `img_projector` (at 0.25x LR) + optional mild camera/photo augmentations
     (shadow/brightness gradient, JPEG artifacts, slight tilt) + domain-balanced sampling.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import pathlib
import random
import sys
import time

import einops as E
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from safetensors import safe_open
from safetensors.torch import load, load_file, save_file
from torch.nn.attention.flex_attention import AuxRequest, flex_attention
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.qat.train_qat as tq  # noqa: E402
from research.qat.crop_views import paired_split, student_image
from research.qat import paired_run

FEAT_LAYERS = (2, 11, 19, 21)
BODY_MATRIX_NAMES = ("attention.wqkv", "attention.wo", "feed_forward.w13", "feed_forward.w2")


def matrix_policy(n_layers, w8_layers, names=None):
    available = {f"layers.{i}.{p}" for i in range(n_layers) for p in BODY_MATRIX_NAMES}
    if names is None:
        chosen = {f"layers.{i}.{p}" for i in w8_layers for p in BODY_MATRIX_NAMES}
    elif isinstance(names, str):
        chosen = {p.strip() for p in names.split(",") if p.strip()}
    else:
        chosen = set(names)
    if chosen - available:
        raise ValueError(f"unknown W8 projections: {sorted(chosen - available)}")
    return chosen


# ---------------------------------------------------------------------------
# LSQ+ W4G32-Asym (exact BF16 scale/zero STE) + W8G64 fake quant
# ---------------------------------------------------------------------------

def bf16_ste(x: torch.Tensor) -> torch.Tensor:
    q = x.to(torch.bfloat16).float()
    return x + (q - x).detach()


def fake_quant_w4g32_lsq(w: torch.Tensor, s_param: torch.Tensor, z_param: torch.Tensor) -> torch.Tensor:
    """LSQ+ asymmetric per-32-group uint4 `[0, 15]` with learnable BF16 `(scale, zero)`."""
    orig = w.dtype
    rows, cols = w.shape
    wf = w.float()
    g = wf.view(rows, cols // 32, 32)
    # Enforce positive scale and exact BF16 representability with STE
    s = bf16_ste(s_param.abs().clamp(min=1e-6))
    z = bf16_ste(z_param)
    q_f = (g - z) / s
    q_clamped = q_f.clamp(0.0, 15.0)
    q_int = torch.round(q_clamped)
    q_ste = q_clamped + (q_int - q_clamped).detach()
    wq = (q_ste * s + z).view(rows, cols)
    return wq.to(orig)


def fake_quant_w8g64_exact(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-64-group int8 `[-127, 127]` with FP32 scales + STE (matches Rust W8G64)."""
    return tq.fake_quant_w8g64(w)


class LSQQuantBank(nn.Module):
    """Holds learnable LSQ+ `(scale, zero)` parameters for all W4G32-Asym body matrices."""

    def __init__(self, model: nn.Module, w8_layers: set[int], *, w8_matrices=None):
        super().__init__()
        w8_matrices = matrix_policy(model.config.n_layers, w8_layers, w8_matrices)
        self.scales = nn.ParameterDict()
        self.zeros = nn.ParameterDict()
        with torch.no_grad():
            for i in range(model.config.n_layers):
                layer = model.layers[str(i)]
                for short, lin in (
                    ("wqkv", layer.attention.wqkv),
                    ("wo", layer.attention.wo),
                    ("w13", layer.feed_forward.w13),
                    ("w2", layer.feed_forward.w2),
                ):
                    family = "attention" if short in ("wqkv", "wo") else "feed_forward"
                    if f"layers.{i}.{family}.{short}" in w8_matrices:
                        continue
                    w = lin.weight.detach().float()
                    rows, cols = w.shape
                    g = w.view(rows, cols // 32, 32)
                    mn = g.amin(dim=-1, keepdim=True)
                    mx = g.amax(dim=-1, keepdim=True)
                    s_init = tq.bf16_up((mx - mn) * (1.0 / 15.0)).clamp(min=1e-6)
                    z_init = mn.to(torch.bfloat16).float()
                    key = f"L{i}_{short}"
                    self.scales[key] = nn.Parameter(s_init.contiguous())
                    self.zeros[key] = nn.Parameter(z_init.contiguous())


# ---------------------------------------------------------------------------
# Full-graph compiled layers for V2 (W4-LSQ+ and W8G64)
# ---------------------------------------------------------------------------

@torch.compile(dynamic=True, fullgraph=True)
def _compiled_student_layer_w4_lsq(
    h,
    wqkv, s_qkv, z_qkv,
    wo, s_o, z_o,
    sinks,
    w13, s_13, z_13,
    w2, s_2, z_2,
    cos_all, sin_all, prompt_len, prefill_mask, decode_mask, rt, rm, kv_mode: int,
):
    def quant(w, s, z):
        return (fake_quant_w8g64_exact(w) if s is None else fake_quant_w4g32_lsq(w, s, z)).to(h.dtype)

    wqkv_w = quant(wqkv, s_qkv, z_qkv)
    wo_w = quant(wo, s_o, z_o)
    w13_w = quant(w13, s_13, z_13)
    w2_w = quant(w2, s_2, z_2)

    qkv = F.linear(F.rms_norm(h, (768,)), wqkv_w)
    xq, xk, xv = qkv.split((1024, 512, 512), dim=-1)
    B, S, _ = xq.shape
    xq = F.rms_norm(xq.view(B, S, 16, 64), (64,))
    xk = F.rms_norm(xk.view(B, S, 8, 64), (64,))
    xv_raw = xv.view(B, S, 8, 64)

    if kv_mode == 1:
        xv_q_raw = torch.cat([
            tq.fake_quant_q4rot_half(xv_raw[..., :32], rt[2], rm[2]),
            tq.fake_quant_q4rot_half(xv_raw[..., 32:], rt[3], rm[3]),
        ], dim=-1)
    else:
        xv_q_raw = torch.cat([
            tq.fake_quant_q8_half(xv_raw[..., :32]),
            tq.fake_quant_q8_half(xv_raw[..., 32:]),
        ], dim=-1)

    xk = xk.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64)
    xv = xv_raw.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64).transpose(1, 2)
    xv_q = xv_q_raw.unsqueeze(3).expand(B, S, 8, 2, 64).reshape(B, S, 16, 64).transpose(1, 2)
    xq = tq.apply_real_rope(xq, cos_all, sin_all).transpose(1, 2)
    xk = tq.apply_real_rope(xk, cos_all, sin_all).transpose(1, 2)

    out_pre, aux_pre = flex_attention(
        xq[:, :, :prompt_len], xk[:, :, :prompt_len], xv[:, :, :prompt_len],
        block_mask=prefill_mask, return_aux=AuxRequest(lse=True),
    )
    if kv_mode == 1:
        xk_q = torch.cat([
            tq.fake_quant_q4rot_half(xk[..., :32], rt[0], rm[0]),
            tq.fake_quant_q4rot_half(xk[..., 32:], rt[1], rm[1]),
        ], dim=-1)
    else:
        xk_q = torch.cat([
            tq.fake_quant_q8_half(xk[..., :32]),
            tq.fake_quant_q8_half(xk[..., 32:]),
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


class QATFalconV2(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        mod,
        w8_layers: set[int],
        kv_q8_layers: set[int],
        rot_mats: torch.Tensor,
        lsq: LSQQuantBank | None = None,
        is_teacher: bool = False,
        *,
        w8_matrices: set[str] | None = None,
    ):
        super().__init__()
        self.model = model
        self.mod = mod
        self.w8_matrices = matrix_policy(model.config.n_layers, w8_layers, w8_matrices)
        self.weight_modes = [tuple(3 if f"layers.{i}.{p}" in self.w8_matrices else 1 for p in BODY_MATRIX_NAMES)
                             for i in range(model.config.n_layers)]
        self.w8_layers = {i for i, modes in enumerate(self.weight_modes) if modes == (3, 3, 3, 3)}
        self.kv_q8_layers = kv_q8_layers
        self.lsq = lsq
        self.is_teacher = is_teacher
        self.register_buffer("rot_mats", rot_mats, persistent=False)
        self.register_buffer("rot_mats_t", rot_mats.transpose(-1, -2).contiguous(), persistent=False)

    def forward_hidden_and_feats(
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
        capture_layers: tuple[int, ...] = FEAT_LAYERS,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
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

        feats: dict[int, torch.Tensor] = {}
        for i in range(c.n_layers):
            layer = m.layers[str(i)]
            a, f = layer.attention, layer.feed_forward
            if self.is_teacher:
                h = tq._compiled_teacher_layer(
                    h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight, cos_all, sin_all, full_mask
                )
            else:
                kv_mode = 2 if i in self.kv_q8_layers else 1
                if self.lsq is None:
                    h = tq._compiled_student_layer_split(
                        h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight,
                        cos_all, sin_all, prompt_len, prefill_mask, decode_mask,
                        self.rot_mats_t, self.rot_mats, self.weight_modes[i], kv_mode,
                    )
                else:
                    def params(short):
                        key = f"L{i}_{short}"
                        return (self.lsq.scales[key], self.lsq.zeros[key]) if key in self.lsq.scales else (None, None)
                    h = _compiled_student_layer_w4_lsq(
                        h,
                        a.wqkv.weight, *params("wqkv"),
                        a.wo.weight, *params("wo"),
                        a.sinks,
                        f.w13.weight, *params("w13"),
                        f.w2.weight, *params("w2"),
                        cos_all, sin_all, prompt_len, prefill_mask, decode_mask,
                        self.rot_mats_t, self.rot_mats, kv_mode,
                    )
            if i in capture_layers:
                feats[i] = h

        h_out = F.rms_norm(h, (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)
        return h_out, feats

    def head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fp32_student_head", False):
            return F.linear(hidden.float(), self.model.output.weight)
        return F.linear(hidden, self.model.output.weight.to(hidden.dtype))


# ---------------------------------------------------------------------------
# Mild photoreal/camera augmentation (keeps text crisp while teaching shadows/JPEG/tilt)
# ---------------------------------------------------------------------------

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


class AugmentedPageDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        mod,
        config,
        tokenizer,
        max_total_tokens: int,
        max_gen_tokens: int,
        max_dimension: int = 1536,
        student_dims: tuple[int, ...] = (1536,),
        student_dim_probs: tuple[float, ...] = (1.0,),
        aug_prob: float = 0.0,
    ):
        self.records = records
        self.mod = mod
        self.config = config
        self.tokenizer = tokenizer
        self.max_total_tokens = max_total_tokens
        self.max_gen_tokens = max_gen_tokens
        self.max_dimension = max_dimension
        self.student_dims = student_dims
        self.student_dim_probs = student_dim_probs
        self.aug_prob = aug_prob

    def __len__(self):
        return len(self.records)

    def _pack_view(self, image: Image.Image, dim: int, y: list[int], extra_ids: list[int], *, prepared=False):
        batch = self.mod.process_batch(
            self.tokenizer,
            self.config,
            [(image, tq.PROMPT)],
            max_length=self.config.max_seq_len,
            min_dimension=1 if prepared else 64,
            max_dimension=dim,
        )
        prompt_tokens = batch["tokens"]
        prompt_len = prompt_tokens.shape[1]
        extra_len = len(extra_ids)
        extra = torch.tensor([extra_ids], dtype=prompt_tokens.dtype)
        tokens_all = torch.cat([prompt_tokens, extra], dim=1)
        pos_t = batch["pos_t"]
        pos_hw = batch["pos_hw"]
        last_t = int(pos_t[0, -1])
        pos_t_all = torch.cat(
            [pos_t, torch.arange(last_t + 1, last_t + 1 + extra_len, dtype=pos_t.dtype)[None]], dim=1
        )
        pos_hw_all = torch.cat(
            [pos_hw, torch.full((1, extra_len, pos_hw.shape[2]), float("nan"), dtype=pos_hw.dtype)], dim=1
        )
        return {
            "tokens": tokens_all,
            "pos_t": pos_t_all,
            "pos_hw": pos_hw_all,
            "pixel_values": batch["pixel_values"],
            "pixel_mask": batch["pixel_mask"],
            "prompt_len": prompt_len,
        }

    def __getitem__(self, idx: int):
        r = self.records[idx]
        try:
            with Image.open(r["path"]) as source:
                image = source.copy() if "crop_view" in r else source.convert("RGB")
            if self.aug_prob > 0.0:
                image = maybe_augment_camera(image, self.aug_prob)
            # Teacher ALWAYS sees full `self.max_dimension` (1536px)!
            t_batch = self.mod.process_batch(
                self.tokenizer,
                self.config,
                [(student_image(self.mod, image, self.max_dimension, False) if "crop_view" in r else image, tq.PROMPT)],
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
        max_gen = min(self.max_gen_tokens, self.max_total_tokens - t_prompt_len)
        if max_gen < 8:
            return None
        y = r["token_ids"][:max_gen]
        extra_ids = list(y[:-1])
        min_decode = 256
        if len(extra_ids) < min_decode:
            extra_ids.extend([0] * (min_decode - len(extra_ids)))
        extra_len = len(extra_ids)
        extra = torch.tensor([extra_ids], dtype=t_prompt_tokens.dtype)
        t_tokens_all = torch.cat([t_prompt_tokens, extra], dim=1)
        t_pos_t = t_batch["pos_t"]
        t_pos_hw = t_batch["pos_hw"]
        last_t = int(t_pos_t[0, -1])
        t_pos_t_all = torch.cat(
            [t_pos_t, torch.arange(last_t + 1, last_t + 1 + extra_len, dtype=t_pos_t.dtype)[None]], dim=1
        )
        t_pos_hw_all = torch.cat(
            [t_pos_hw, torch.full((1, extra_len, t_pos_hw.shape[2]), float("nan"), dtype=t_pos_hw.dtype)], dim=1
        )
        targets = torch.tensor(y, dtype=torch.long)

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
                s_view = self._pack_view(image, s_dim, y, extra_ids, prepared="crop_view" in r)
            except Exception as exc:
                if "crop_view" in r:
                    raise ValueError(f"could not prepare student view for {r['id']} at {r['path']}") from exc
                return None

        return {
            "id": r["id"],
            "tokens": t_tokens_all,
            "pos_t": t_pos_t_all,
            "pos_hw": t_pos_hw_all,
            "pixel_values": t_batch["pixel_values"],
            "pixel_mask": t_batch["pixel_mask"],
            "prompt_len": t_prompt_len,
            "targets": targets,
            "s_dim": s_dim,
            "same_view": same_view,
            "s_view": s_view,
        }


# ---------------------------------------------------------------------------
# Export exact mixed-precision W4G32-Asym (LSQ+) + W8G64 overlay
# ---------------------------------------------------------------------------

def save_student_fp32(student: QATFalconV2, path: pathlib.Path, extra_meta: dict[str, str]):
    state = {}
    for k, v in student.model.state_dict().items():
        if k == "freqs_cis":
            continue
        state[k] = v.detach().float().cpu().contiguous()
    meta = dict(extra_meta)
    if student.lsq is not None:
        # Keep the master checkpoint compatible with strict Hugging Face state loaders.
        # Alternate slots so an interrupted master write still has its old
        # grids. Retain at most two sidecars per checkpoint.
        slot = "a"
        if path.is_file():
            with safe_open(str(path), framework="pt") as old:
                if (old.metadata() or {}).get("lsq_slot") == "a":
                    slot = "b"
        meta.update(lsq="true", lsq_slot=slot)
        sidecar = path.with_suffix(f".lsq-{slot}.safetensors")
        temp = sidecar.with_suffix(".partial")
        save_file({k: v.detach().float().cpu().contiguous() for k, v in student.lsq.state_dict().items()}, str(temp))
        meta["lsq_sha256"] = hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.replace(sidecar)
    temp = path.with_suffix(".partial")
    save_file(state, str(temp), metadata=meta)
    temp.replace(path)


def restore_lsq(bank, master, meta, previous_w8=frozenset()):
    # If a policy changed, keep the fresh analytical grid on former W8
    # matrices. Restore every retained W4 grid strictly, including shapes.
    suffixes = dict(zip(("wqkv", "wo", "w13", "w2"), BODY_MATRIX_NAMES))
    restored = bank.state_dict()
    retained = {}
    for key in bank.scales:
        layer, short = key[1:].split("_")
        base = f"layers.{layer}.{suffixes[short]}"
        if base not in previous_w8:
            retained[key] = base
    if "lsq_sha256" in meta:
        slot = meta.get("lsq_slot")
        if slot not in (None, "a", "b"):
            raise ValueError("invalid LSQ checkpoint slot")
        sidecar = master.with_suffix(f".lsq-{slot}.safetensors" if slot else ".lsq.safetensors")
        data = sidecar.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["lsq_sha256"]:
            raise ValueError(f"LSQ state does not match master checkpoint: {sidecar}")
        raw = load(data)
        for key in retained:
            for field in ("scales", "zeros"):
                name = f"{field}.{key}"
                restored[name] = raw[name]
        bank.load_state_dict(restored, strict=True)
        return
    # Older LSQ runs exported only BF16 scale/offset values. These reconstruct
    # the deployed grid, although the pre-rounding learnable values are unavailable.
    overlay = master.with_name(master.name.replace("_model.safetensors", "_w4_mixed.safetensors"))
    if overlay == master or not overlay.is_file():
        raise ValueError("legacy LSQ warm start needs the matching *_w4_mixed.safetensors beside *_model.safetensors")
    with safe_open(str(overlay), framework="pt") as source:
        for key, base in retained.items():
            for field in ("scales", "zeros"):
                restored[f"{field}.{key}"] = source.get_tensor(f"{base}.{field}").float().unsqueeze(-1)
    bank.load_state_dict(restored, strict=True)


def save_mixed_overlay(student: QATFalconV2, path: pathlib.Path, source_sha256: str | None = None):
    """Export the training weight grid for every projection and its KV layer policy.

    W4 uses split16 packed codes and BF16 scale/offset. W8 uses signed codes
    and FP32 scales. A single W8 projection selects the mixed V2 format.
    `source_sha256` is the digest of the checkpoint the run started from
    (`tq.overlay_provenance`); the Rust loader requires it on a verified load.
    """
    tensors = {}
    w8_sorted = sorted(student.w8_layers)
    for i in range(student.model.config.n_layers):
        layer = student.model.layers[str(i)]
        for short, full_suffix, lin in (
            ("wqkv", "attention.wqkv", layer.attention.wqkv),
            ("wo", "attention.wo", layer.attention.wo),
            ("w13", "feed_forward.w13", layer.feed_forward.w13),
            ("w2", "feed_forward.w2", layer.feed_forward.w2),
        ):
            base = f"layers.{i}.{full_suffix}"
            w = lin.weight.detach().float()
            rows, cols = w.shape
            if base in student.w8_matrices:
                g = w.view(rows, cols // 64, 64)
                absmax = g.abs().amax(dim=-1, keepdim=True)
                scale = absmax * (1.0 / 127.0)
                safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
                q = torch.round(g / safe).clamp(-127.0, 127.0).to(torch.int8).view(rows, cols)
                tensors[f"{base}.w8_codes"] = q.cpu().contiguous()
                tensors[f"{base}.w8_scales"] = scale.squeeze(-1).float().cpu().contiguous()
            else:
                g = w.view(rows, cols // 32, 32)
                if student.lsq is None:
                    mn = g.amin(dim=-1, keepdim=True)
                    mx = g.amax(dim=-1, keepdim=True)
                    s_f = tq.bf16_up((mx - mn) * (1.0 / 15.0))
                    s_bf16 = s_f.to(torch.bfloat16)
                    z_bf16 = mn.to(torch.bfloat16)
                    z_f = z_bf16.float()
                    safe_s = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
                    q = torch.round(((g - z_f) / safe_s).clamp(0.0, 15.0)).to(torch.uint8)
                else:
                    key = f"L{i}_{short}"
                    s_bf16 = student.lsq.scales[key].detach().float().abs().clamp(min=1e-6).to(torch.bfloat16)
                    z_bf16 = student.lsq.zeros[key].detach().float().to(torch.bfloat16)
                    s_f = s_bf16.float()
                    z_f = z_bf16.float()
                    q = torch.round(((g - z_f) / s_f).clamp(0.0, 15.0)).to(torch.uint8)
                packed = (q[..., :16] | (q[..., 16:] << 4)).reshape(rows, cols // 2).cpu().contiguous()
                tensors[f"{base}.qweight"] = packed
                tensors[f"{base}.scales"] = s_bf16.squeeze(-1).cpu().contiguous()
                tensors[f"{base}.zeros"] = z_bf16.squeeze(-1).cpu().contiguous()
    # Also embed the small non-body QAT-updated weights (img_projector, norm, sinks) so
    # the overlay is 100% self-contained on top of stock `artifacts/model/model.safetensors`.
    tensors["img_projector.weight"] = student.model.img_projector.weight.detach().to(torch.bfloat16).cpu().contiguous()
    tensors["norm.weight"] = student.model.norm.weight.detach().float().cpu().contiguous()
    for i in range(student.model.config.n_layers):
        sinks = student.model.layers[str(i)].attention.sinks.detach().float().cpu().contiguous()
        tensors[f"layers.{i}.attention.sinks"] = sinks

    fmt = "falcon-ocr-w4g32-asym-v2" if student.w8_matrices else "falcon-ocr-w4g32-asym-v1"
    save_file(
        tensors,
        str(path),
        metadata={
            "format": fmt,
            "group_size": "32",
            "packing": "split16",
            "w8_layers": ",".join(map(str, w8_sorted)),
            "w8_matrices": ",".join(sorted(student.w8_matrices)),
            "kv_q8_layers": ",".join(map(str, sorted(student.kv_q8_layers))),
            "includes_non_body": "true",
            **tq.overlay_provenance(source_sha256),
        },
    )


def feature_mse_loss(
    s_feats: dict[int, torch.Tensor],
    t_feats: dict[int, torch.Tensor],
    s_start: int,
    t_start: int,
    length: int,
) -> torch.Tensor:
    """Scale-normalized MSE across captured layers on aligned token ranges.
    When `s_start == t_start == 0` (same resolution), supervises BOTH image prefix and decode
    tokens; when cross-resolution (`s_start = s_prompt_len - 1`, `t_start = t_prompt_len - 1`),
    supervises all 1-to-1 aligned decode tokens so low-res vision features map directly to the
    full-resolution 1536px teacher's internal hidden representations.
    """
    total = None
    for lid in FEAT_LAYERS:
        sf = s_feats[lid][0, s_start : s_start + length].float()
        tf = t_feats[lid][0, t_start : t_start + length].float()
        rms = tf.pow(2).mean().sqrt().clamp(min=1e-4)
        loss_l = F.mse_loss(sf / rms, tf / rms)
        total = loss_l if total is None else total + loss_l
    return total / len(FEAT_LAYERS)


@torch.no_grad()
def evaluate_val_v2(
    student: QATFalconV2,
    teacher: QATFalconV2,
    mod,
    val_items: list[dict],
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
) -> dict:
    """Evaluates student (at whatever resolution `val_items` was built with) against the
    full-weights 1536px teacher (`item['tokens']` / `item['pixel_values']`).
    """
    student.eval()
    kl_total = 0.0
    flips_total = 0
    tokens_total = 0
    decode_flips = 0
    decode_tokens = 0
    for item in val_items:
        t_tokens = item["tokens"].to(device)
        t_pos_t = item["pos_t"].to(device)
        t_pos_hw = item["pos_hw"].to(device)
        t_pv = item["pixel_values"].to(device)
        t_pm = item["pixel_mask"].to(device)
        t_prompt_len = item["prompt_len"]
        targets = item["targets"].to(device)
        n_y = targets.shape[0]

        t_cos, t_sin = tq.precompute_rope_real(mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, t_pos_t, t_pos_hw)
        t_full_mask = tq.make_full_mask(t_tokens[0], img_cls_id, img_end_id, device)
        t_h, _ = teacher.forward_hidden_and_feats(t_tokens, t_cos, t_sin, t_pv, t_pm, t_prompt_len, None, None, t_full_mask, ())

        if item.get("same_view", True) or item.get("s_view") is None:
            s_tokens, s_cos, s_sin, s_pv, s_pm = t_tokens, t_cos, t_sin, t_pv, t_pm
            s_prompt_len = t_prompt_len
            s_full_mask = t_full_mask
        else:
            sv = item["s_view"]
            s_tokens = sv["tokens"].to(device)
            s_pos_t = sv["pos_t"].to(device)
            s_pos_hw = sv["pos_hw"].to(device)
            s_pv = sv["pixel_values"].to(device)
            s_pm = sv["pixel_mask"].to(device)
            s_prompt_len = sv["prompt_len"]
            s_cos, s_sin = tq.precompute_rope_real(mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, s_pos_t, s_pos_hw)
            s_full_mask = tq.make_full_mask(s_tokens[0], img_cls_id, img_end_id, device)

        s_gen_len = s_tokens.shape[1] - s_prompt_len
        s_prefill_mask = tq.make_prefill_mask(s_tokens[0, :s_prompt_len], img_cls_id, img_end_id, device)
        s_decode_mask = tq.make_decode_mask(s_prompt_len, s_gen_len, device)
        s_h, _ = student.forward_hidden_and_feats(s_tokens, s_cos, s_sin, s_pv, s_pm, s_prompt_len, s_prefill_mask, s_decode_mask, s_full_mask, ())

        t_sel = t_h[0, t_prompt_len - 1 : t_prompt_len - 1 + n_y]
        s_sel = s_h[0, s_prompt_len - 1 : s_prompt_len - 1 + n_y]
        _, kl_sum, flips, n = tq.chunked_distill_loss(student, teacher, s_sel, t_sel, targets, 1.0, 0.0, 1.0)
        kl_total += kl_sum
        flips_total += flips
        tokens_total += n
        if n > 1:
            _, _, df, dn = tq.chunked_distill_loss(student, teacher, s_sel[1:], t_sel[1:], targets[1:], 1.0, 0.0, 1.0)
            decode_flips += df
            decode_tokens += dn
    student.train()
    return {
        "val_kl": kl_total / max(tokens_total, 1),
        "val_flip_pct": 100.0 * flips_total / max(tokens_total, 1),
        "val_decode_flip_pct": 100.0 * decode_flips / max(decode_tokens, 1),
        "val_tokens": tokens_total,
    }


def build_sampling_weights(records: list[dict], english_focus: bool = False) -> list[float]:
    """Domain & content-aware sampling weights.
    With `english_focus=True` (V2.5), strongly prioritizes real English documents and dense
    multi-span HTML tables while keeping non-English/handwriting retention alive.
    """
    if english_focus:
        boosts = {
            # Fresh high-value English docs & dense tables
            "hf_doclaynet_v12": 3.0,
            "hf_fintabnet": 3.5,
            "hf_pubtabnet": 3.0,
            "hf_docvqa_eng": 3.0,
            "hf_doclaynet_formula": 3.0,
            # Core English documents
            "olmocr_documents": 1.6,
            "pdfa": 1.6,
            "idl": 1.6,
            "doclaynet": 2.2,
            "olmocr_books": 1.6,
            "hf_photoreal": 2.2,
            "hf_degraded": 2.2,
            "hf_math_print": 2.0,
            "zenodo_slides": 1.5,
            "loc_newspapers": 1.5,
            "olmocr_loc": 1.2,
            "olmocr_archives": 1.2,
            # Retention on non-English / receipts / handwriting
            "notes_notesbank": 1.0,
            "notes_humyn": 0.8,
            "hf_math_hw": 0.8,
            "hf_cord_v2": 0.6,
            "hf_synthdog_zh": 0.4,
        }
    else:
        boosts = {
            "hf_math_print": 6.0,
            "hf_math_hw": 6.0,
            "hf_photoreal": 5.0,
            "hf_cord_v2": 4.0,
            "hf_synthdog_zh": 3.5,
            "hf_degraded": 3.5,
            "notes_notesbank": 5.0,
            "notes_humyn": 6.0,
            "loc_newspapers": 4.0,
            "zenodo_slides": 3.0,
            "olmocr_books": 1.8,
            "doclaynet": 1.5,
        }
    weights = []
    for r in records:
        src = r["id"].split("/")[0]
        w = boosts.get(src, 1.0)
        if english_focus:
            if r.get("has_table"):
                w *= 2.2
            if r.get("has_math"):
                w *= 1.6
        else:
            if r.get("has_math"):
                w *= 2.5
        weights.append(w)
    return weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--init-from", type=pathlib.Path, default=None)
    p.add_argument("--index", type=pathlib.Path, required=True)
    p.add_argument("--run", type=pathlib.Path, required=True)
    policy = p.add_mutually_exclusive_group()
    policy.add_argument("--w8-layers", help="Comma-separated W8 layers (default: warm-start policy, otherwise 5,6,7,8)")
    policy.add_argument("--w8-matrices", help="Comma-separated W8 projection names, e.g. layers.2.attention.wo")
    p.add_argument("--kv-q8-layers", type=str, help="Q8 KV layers (default: warm-start policy, otherwise none)")
    p.add_argument("--max-steps", type=int, default=4500)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--use-lsq", action=argparse.BooleanOptionalAction, default=None, help="Learnable LSQ+ scale/zero (inherits warm-start policy)")
    p.add_argument("--lsq-lr-mult", type=float, default=0.05, help="LR multiplier for LSQ+ scale/zero params")
    p.add_argument("--proj-lr-mult", type=float, default=0.0, help="LR multiplier for img_projector (0 = frozen)")
    p.add_argument("--warmup", type=int, default=120)
    p.add_argument("--feat-weight", type=float, default=0.05, help="Multi-layer hidden-state feature MSE weight")
    p.add_argument("--aug-prob", type=float, default=0.12, help="Mild camera/photo augmentation probability")
    p.add_argument("--max-dimension", type=int, default=1536, help="Teacher max dimension (always full-res 1536)")
    p.add_argument(
        "--student-dims",
        type=str,
        default="",
        help="Comma-separated student resolutions for cross-res distillation (e.g. '768,1024,1536'). Empty = same as --max-dimension.",
    )
    p.add_argument(
        "--student-dim-probs",
        type=str,
        default="",
        help="Comma-separated sampling weights matching --student-dims (e.g. '0.20,0.35,0.45').",
    )
    p.add_argument("--paired-views", action="store_true",
                   help="One full pass over both fixed-resolution views of every training page")
    p.add_argument("--english-focus", action="store_true", help="Prioritize English documents & dense HTML tables in sampling")
    p.add_argument("--max-total-tokens", type=int, default=10240)
    p.add_argument("--max-gen-tokens", type=int, default=1536)
    p.add_argument("--resume-paired", action="store_true", help="Save and resume optimizer state and the full-data view order")
    p.add_argument("--fp32-student-head", action="store_true", help="Use the deployment FP32 output weights for student logits")
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261129)
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest" if args.fp32_student_head else "high")
    torch._inductor.config.triton.cudagraphs = False

    init_meta = {}
    if args.init_from:
        with safe_open(str(args.init_from), framework="pt") as src:
            init_meta = src.metadata() or {}
    if args.use_lsq is None:
        args.use_lsq = init_meta.get("lsq") == "true"
    if args.w8_layers is None and args.w8_matrices is None:
        args.w8_matrices = init_meta.get("w8_matrices")
        args.w8_layers = init_meta.get("w8_layers", "5,6,7,8")
    if args.kv_q8_layers is None:
        args.kv_q8_layers = init_meta.get("kv_q8_layers", "")
    w8_layers = {int(x) for x in (args.w8_layers or "").split(",") if x.strip()}
    kv_q8_layers = {int(x) for x in args.kv_q8_layers.split(",") if x.strip()}
    if args.student_dims.strip():
        student_dims = tuple(int(x) for x in args.student_dims.split(",") if x.strip())
        if args.student_dim_probs.strip():
            raw_p = [float(x) for x in args.student_dim_probs.split(",") if x.strip()]
            assert len(raw_p) == len(student_dims), "--student-dim-probs length must match --student-dims"
            s = sum(raw_p)
            student_dim_probs = tuple(x / s for x in raw_p)
        else:
            student_dim_probs = tuple(1.0 / len(student_dims) for _ in student_dims)
    else:
        student_dims = (args.max_dimension,)
        student_dim_probs = (1.0,)

    print(
        f"[qat-v2] run={args.run} kv_q8_layers={sorted(kv_q8_layers)} "
        f"teacher_dim={args.max_dimension} student_dims={student_dims} probs={student_dim_probs} "
        f"eng_focus={args.english_focus} lr={args.lr} proj_mult={args.proj_lr_mult} feat_w={args.feat_weight} aug={args.aug_prob}"
    )
    print(f"[qat-v2] gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    w8_matrices = matrix_policy(config.n_layers, w8_layers, args.w8_matrices)
    if kv_q8_layers - set(range(config.n_layers)):
        raise ValueError(f"invalid Q8 KV layers: {sorted(kv_q8_layers)}")
    print(f"[qat-v2] W8 projections: {','.join(sorted(w8_matrices))}")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)

    # Frozen BF16 teacher
    # Recorded in every exported overlay (see `tq.overlay_provenance`).
    source_sha256 = tq.file_sha256(args.model_dir / "model.safetensors")
    source = load_file(str(args.model_dir / "model.safetensors"))
    t_model = mod.FalconOCRForCausalLM(config)
    t_model.load_state_dict(source, strict=True, assign=True)
    for _, param in t_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.bfloat16)
        param.requires_grad_(False)
    t_model.freqs_cis_golden = source["freqs_cis_golden"].float().to(device)
    t_model._weights_fused = False
    t_model._ensure_device_buffers()
    t_model.eval()
    teacher = QATFalconV2(t_model, mod, set(), set(), rot_mats, lsq=None, is_teacher=True).eval()

    # Trainable FP32 master-weight student + LSQ+ bank
    s_src = load_file(str(args.init_from)) if args.init_from else source
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(s_src, strict=True, assign=True)
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
    s_model.freqs_cis_golden = s_src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.train()

    # Freeze tok_embeddings and output (LM head) to keep exact vocab/EAGLE-3 geometry;
    # keep img_projector trainable at reduced LR + all 22 layers + norm + sinks!
    body_params, proj_params = [], []
    for name, param in s_model.named_parameters():
        if name.startswith(("tok_embeddings.", "output.")):
            param.requires_grad_(False)
        elif name.startswith("img_projector."):
            if args.proj_lr_mult > 0.0:
                proj_params.append(param)
            else:
                param.requires_grad_(False)
        else:
            body_params.append(param)

    lsq = LSQQuantBank(s_model, w8_layers, w8_matrices=w8_matrices).to(device) if args.use_lsq else None
    if lsq is not None and init_meta.get("lsq") == "true":
        previous_layers = {int(x) for x in init_meta.get("w8_layers", "").split(",") if x.strip()}
        previous_w8 = matrix_policy(config.n_layers, previous_layers, init_meta.get("w8_matrices"))
        restore_lsq(lsq, args.init_from, init_meta, previous_w8)
    lsq_params = list(lsq.parameters()) if lsq is not None else []
    student = QATFalconV2(s_model, mod, w8_layers, kv_q8_layers, rot_mats, lsq=lsq, w8_matrices=w8_matrices).train()
    student.fp32_student_head = args.fp32_student_head

    print(
        f"[qat-v2] trainable: body={sum(p.numel() for p in body_params):,} "
        f"proj={sum(p.numel() for p in proj_params):,} lsq={sum(p.numel() for p in lsq_params):,}"
    )
    param_groups = [{"params": body_params, "lr": args.lr}]
    if proj_params:
        param_groups.append({"params": proj_params, "lr": args.lr * args.proj_lr_mult})
    if lsq_params:
        param_groups.append({"params": lsq_params, "lr": args.lr * args.lsq_lr_mult})
    all_trainable = body_params + proj_params + lsq_params
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return max(step, 1) / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.max_steps - args.warmup, 1)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t0 = time.time()
    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    # Stratified val split across sources so VAL@1536 covers printed, math, handwriting, photoreal, CJK!
    if args.paired_views:
        if len(student_dims) != 1:
            raise ValueError("paired views require a single student resolution")
        train_records, val_records = paired_split(records, args.val_pages, args.seed)
        args.max_steps = math.ceil(len(train_records) / args.accum)
        (args.run / "validation-ids.json").write_text(json.dumps([r["id"] for r in val_records]))
        print(f"[paired] {len(train_records)} training views, {len(val_records)} validation pages, {args.max_steps} updates")
    else:
        by_src = collections.defaultdict(list)
        rng = random.Random(args.seed)
        for r in records:
            by_src[r["id"].split("/")[0]].append(r)
        val_records, train_records = [], []
        per_src_val = max(1, args.val_pages // max(len(by_src), 1))
        for src, lst in sorted(by_src.items()):
            rng.shuffle(lst)
            take = min(per_src_val, max(1, len(lst) // 10))
            val_records.extend(lst[:take])
            train_records.extend(lst[take:])
        rng.shuffle(val_records)
        val_records = val_records[: args.val_pages]
        print(f"[qat-v2] loaded {len(train_records)} train + {len(val_records)} stratified val pages ({len(by_src)} sources) in {time.time() - t0:.1f}s")

    # Build per-resolution val sets (all paired against the full-weights 1536px teacher!)
    eval_dims = sorted(set(student_dims) | {args.max_dimension})
    val_items_by_dim = {}
    for d in eval_dims:
        for crop in ((False, True) if args.paired_views and d in student_dims else (False,)):
            val_rows = [dict(r, crop_view=crop) for r in val_records] if args.paired_views else val_records
            key = f"{d}-crop" if crop else d
            vds = AugmentedPageDataset(val_rows, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens,
                                       max_dimension=args.max_dimension, student_dims=(d,), student_dim_probs=(1.0,))
            val_items_by_dim[key] = [x for i in range(len(vds)) if (x := vds[i]) is not None]
            if args.paired_views and len(val_items_by_dim[key]) != len(val_rows):
                raise ValueError(f"incomplete validation view {key}")
    metrics_path = args.run / "metrics.jsonl"
    meta = {
        "w8_matrices": ",".join(sorted(w8_matrices)),
        "w8_layers": ",".join(map(str, sorted(student.w8_layers))),
        "kv_q8_layers": args.kv_q8_layers,
        "lsq": str(args.use_lsq).lower(),
        "student_dims": ",".join(map(str, student_dims)),
    }

    def run_multi_val(cur_step: int) -> tuple[float, dict]:
        res_by_dim = {}
        parts = []
        for d in val_items_by_dim:
            v = evaluate_val_v2(student, teacher, mod, val_items_by_dim[d], config.image_cls_token_id, config.img_end_id, device)
            res_by_dim[d] = v
            parts.append(f"@{d} kl={v['val_kl']:.5f} dec_flip={v['val_decode_flip_pct']:.2f}%")
        combo = sum(p * res_by_dim[d]["val_kl"] for d, p in zip(student_dims, student_dim_probs))
        if args.paired_views:
            combo = (combo + res_by_dim[f"{student_dims[0]}-crop"]["val_kl"]) / 2
        rec = {"step": cur_step, "combo_kl": combo}
        for d, v in res_by_dim.items():
            rec[f"val_kl_{d}"] = v["val_kl"]
            rec[f"val_flip_{d}"] = v["val_flip_pct"]
            rec[f"val_dec_flip_{d}"] = v["val_decode_flip_pct"]
        print(f"[step {cur_step:5d}] VAL " + " | ".join(parts) + f" | combo={combo:.5f}", flush=True)
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return combo, rec

    if args.resume_paired and (not args.paired_views or args.aug_prob):
        raise ValueError("resuming a paired pass requires deterministic views with --aug-prob 0")
    state_path = args.run / "paired-state.pt"
    state_config = paired_run.signature(args) if args.resume_paired else None
    step = micro = 0
    if args.resume_paired and state_path.exists():
        step, micro, best_kl = paired_run.restore(state_path, student, optimizer, scheduler, state_config)
        print(f"[paired] resuming at step {step} after {micro} views", flush=True)
    else:
        best_kl, _ = run_multi_val(0)
        if args.paired_views:
            best_kl = float("inf")  # retain step zero separately from the trained exports
    sample_weights = None if args.paired_views else build_sampling_weights(train_records, english_focus=args.english_focus)
    train_ds = AugmentedPageDataset(
        train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens,
        max_dimension=args.max_dimension,
        student_dims=student_dims,
        student_dim_probs=student_dim_probs,
        aug_prob=args.aug_prob,
    )

    acc_kl = 0.0
    acc_feat = 0.0
    acc_flips = 0
    acc_toks = 0
    log_pages = 0
    t_log = time.time()
    optimizer.zero_grad(set_to_none=True)
    epoch = 0

    while step < args.max_steps:
        epoch += 1
        sampler = (paired_run.view_order(len(train_records), args.seed, micro) if args.paired_views
                   else WeightedRandomSampler(sample_weights, num_samples=len(train_records), replacement=True))
        loader = DataLoader(
            train_ds,
            batch_size=1,
            sampler=sampler,
            num_workers=args.workers,
            collate_fn=tq.collate_single,
            pin_memory=True,
            prefetch_factor=4 if args.workers > 0 else None,
            persistent_workers=args.workers > 0,
        )
        for item in loader:
            if item is None:
                if args.paired_views:
                    raise RuntimeError("missing training view during full-data pass")
                continue
            t_tokens = item["tokens"].to(device, non_blocking=True)
            t_pos_t = item["pos_t"].to(device, non_blocking=True)
            t_pos_hw = item["pos_hw"].to(device, non_blocking=True)
            t_pv = item["pixel_values"].to(device, non_blocking=True)
            t_pm = item["pixel_mask"].to(device, non_blocking=True)
            t_prompt_len = item["prompt_len"]
            targets = item["targets"].to(device, non_blocking=True)
            n_y = targets.shape[0]

            t_cos, t_sin = tq.precompute_rope_real(mod, t_model.freqs_cis, t_model.freqs_cis_golden, t_pos_t, t_pos_hw)
            t_full_mask = tq.make_full_mask(t_tokens[0], config.image_cls_token_id, config.img_end_id, device)

            same_view = item.get("same_view", True) or item.get("s_view") is None
            if same_view:
                s_tokens, s_cos, s_sin, s_pv, s_pm = t_tokens, t_cos, t_sin, t_pv, t_pm
                s_prompt_len = t_prompt_len
                s_full_mask = t_full_mask
            else:
                sv = item["s_view"]
                s_tokens = sv["tokens"].to(device, non_blocking=True)
                s_pos_t = sv["pos_t"].to(device, non_blocking=True)
                s_pos_hw = sv["pos_hw"].to(device, non_blocking=True)
                s_pv = sv["pixel_values"].to(device, non_blocking=True)
                s_pm = sv["pixel_mask"].to(device, non_blocking=True)
                s_prompt_len = sv["prompt_len"]
                s_cos, s_sin = tq.precompute_rope_real(mod, t_model.freqs_cis, t_model.freqs_cis_golden, s_pos_t, s_pos_hw)
                s_full_mask = tq.make_full_mask(s_tokens[0], config.image_cls_token_id, config.img_end_id, device)

            s_gen_len = s_tokens.shape[1] - s_prompt_len
            s_prefill_mask = tq.make_prefill_mask(s_tokens[0, :s_prompt_len], config.image_cls_token_id, config.img_end_id, device)
            s_decode_mask = tq.make_decode_mask(s_prompt_len, s_gen_len, device)

            cap = FEAT_LAYERS if args.feat_weight > 0.0 else ()
            with torch.no_grad():
                t_h, t_feats = teacher.forward_hidden_and_feats(
                    t_tokens, t_cos, t_sin, t_pv, t_pm, t_prompt_len, None, None, t_full_mask, cap
                )
            s_h, s_feats = student.forward_hidden_and_feats(
                s_tokens, s_cos, s_sin, s_pv, s_pm, s_prompt_len, s_prefill_mask, s_decode_mask, s_full_mask, cap
            )

            t_sel = t_h[0, t_prompt_len - 1 : t_prompt_len - 1 + n_y]
            s_sel = s_h[0, s_prompt_len - 1 : s_prompt_len - 1 + n_y]
            kl_loss, kl_sum, flips, n = tq.chunked_distill_loss(student, teacher, s_sel, t_sel, targets, 1.0, 0.0, 1.0)
            if args.feat_weight > 0.0:
                if same_view:
                    floss = feature_mse_loss(s_feats, t_feats, 0, 0, t_prompt_len - 1 + n_y)
                else:
                    floss = feature_mse_loss(s_feats, t_feats, s_prompt_len - 1, t_prompt_len - 1, n_y)
                loss = kl_loss + args.feat_weight * floss
                acc_feat += float(floss.detach().item())
            else:
                loss = kl_loss
            (loss / args.accum).backward()

            acc_kl += kl_sum
            acc_flips += flips
            acc_toks += n
            log_pages += 1
            micro += 1

            last_partial = args.paired_views and micro == len(train_records) and micro % args.accum != 0
            if micro % args.accum == 0 or last_partial:
                if last_partial:
                    for param in all_trainable:
                        if param.grad is not None:
                            param.grad.mul_(args.accum / (micro % args.accum))
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % args.log_every == 0 or step == 1:
                    dt = time.time() - t_log
                    pages_s = log_pages / max(dt, 1e-6)
                    lr = scheduler.get_last_lr()[0]
                    avg_kl = acc_kl / max(acc_toks, 1)
                    avg_feat = acc_feat / max(log_pages, 1)
                    flip_pct = 100.0 * acc_flips / max(acc_toks, 1)
                    print(
                        f"[step {step:5d}/{args.max_steps}] ep={epoch} lr={lr:.2e} kl={avg_kl:.5f} "
                        f"feat={avg_feat:.4f} flip={flip_pct:.2f}% gnorm={grad_norm:.2f} {pages_s:.2f} pages/s",
                        flush=True,
                    )
                    acc_kl = 0.0
                    acc_feat = 0.0
                    acc_flips = 0
                    acc_toks = 0
                    log_pages = 0
                    t_log = time.time()

                if step % args.eval_every == 0 or step == args.max_steps:
                    combo_kl, _ = run_multi_val(step)
                    save_student_fp32(student, args.run / "last_model.safetensors", {**meta, "step": str(step)})
                    save_mixed_overlay(student, args.run / "last_w4_mixed.safetensors", source_sha256)
                    if combo_kl < best_kl:
                        best_kl = combo_kl
                        save_student_fp32(student, args.run / "best_model.safetensors", {**meta, "step": str(step)})
                        save_mixed_overlay(student, args.run / "best_w4_mixed.safetensors", source_sha256)
                        print(f"[step {step:5d}] -> saved new BEST checkpoint (combo_kl={best_kl:.5f})", flush=True)
                    if args.resume_paired:
                        paired_run.save(state_path, student, optimizer, scheduler, state_config, step, micro, best_kl)
                    t_log = time.time()

                if step >= args.max_steps:
                    break


if __name__ == "__main__":
    main()
