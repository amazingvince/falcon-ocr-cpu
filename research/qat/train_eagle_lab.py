#!/usr/bin/env python3
"""EAGLE-3 Drafter R&D Lab for Falcon-OCR (W4G32-Asym + Q8-KV Deployment-Exact).

Supports composable architectural experiments on top of any QAT mixed W4/W8 target
overlay across both dense (`1280-crop`) and blank-white-pruned (`safe`, `aggr`) views:

  1. `--layers 2,11,19` vs `--layers 2,11,19,21` (3-layer vs 4-layer feature fusion)
  2. `--num-layers 1` vs `--num-layers 2` (1-layer vs 2-layer stacked EAGLE-3 decoder)
  3. `--vis-mode none|prefix|xattn` with `--vis-tokens 128` (deterministic 1D
     reading-order pooled visual summary tokens from the target's already-computed
     image hidden states, quantized to Q8 KV cache!)
  4. Optional `--step-decay` / `--kl-weight` / `--steps 6` sweeps with deployment-exact
     W4G32-Asym straight-through QAT and per-head Q8 KV cache simulation.

Validation is strictly on the internal 32-page split (3 views/page = 96 views,
disjoint from held-out `english-gate-118` and `v3_stress_30`) using the exact
deployment weight grid + Q8 KV, reporting per-view and overall:
  - per-step top-1 accuracy `acc[1..K]`
  - mean teacher-forced accepted chain length
  - `verified_per_base` at confidence `0.45` (matching Rust `DraftHead`)
  - simulated EAGLE-2/3 Top-3 tree verified tokens per step (`budget=4`)
"""
from __future__ import annotations

import argparse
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
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "draft-head" / "train"))
sys.path.insert(0, str(ROOT))

import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as sp  # noqa: E402
import research.qat.train_draft_qat as tdq  # noqa: E402
from research.qat.crop_views import paired_split, student_image  # noqa: E402
from eagle3 import DIM, FFN, HEADS, HEAD_DIM, KV_HEADS, q8_prefix_row, rope  # noqa: E402

import research.qat.train_eagle_v5 as ev5  # noqa: E402

FORMAT_V1 = "falcon-ocr-draft-head-v1"
FORMAT_V2 = "falcon-ocr-draft-head-v2"


def pool_visual_tokens_exact(img_feats: torch.Tensor, max_tokens: int) -> torch.Tensor:
    """Deterministic disjoint-bin 1D average pooling along raster reading order.

    Given `img_feats` of shape `(N, C)` and `max_tokens = M`:
      - If `N <= M`, returns `img_feats` unchanged.
      - Otherwise, bin `m` (`0 <= m < M`) averages indices `[floor(m*N/M), floor((m+1)*N/M))`.
    Matches a 4-line integer-index Rust loop bit-for-bit.
    """
    n, c = img_feats.shape
    if n <= max_tokens or max_tokens <= 0:
        return img_feats
    m = max_tokens
    starts = [(i * n) // m for i in range(m)]
    ends = [((i + 1) * n) // m for i in range(m)]
    # Vectorized scatter-mean using bin IDs (fast on GPU & CPU, exact match to loop).
    counts = torch.tensor([e - s for s, e in zip(starts, ends)], device=img_feats.device, dtype=torch.long)
    bin_ids = torch.repeat_interleave(torch.arange(m, device=img_feats.device, dtype=torch.long), counts)
    out = torch.zeros((m, c), device=img_feats.device, dtype=torch.float32)
    out.index_add_(0, bin_ids, img_feats.float())
    out.div_(counts.float().unsqueeze(-1).clamp_min(1.0))
    return out.to(img_feats.dtype)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=torch.finfo(torch.float32).eps).to(x.dtype)


class EagleBlock(nn.Module):
    """One EAGLE-3 decoder block (first block takes `[emb, hidden]`; deeper blocks take `hidden`)."""

    def __init__(self, first_block: bool, vis_xattn: bool):
        super().__init__()
        self.first_block = first_block
        self.vis_xattn = vis_xattn
        in_qkv = 2 * DIM if first_block else DIM
        self.qkv = nn.Linear(in_qkv, (HEADS + 2 * KV_HEADS) * HEAD_DIM, bias=False)
        self.o = nn.Linear(HEADS * HEAD_DIM, DIM, bias=False)
        if vis_xattn:
            self.q2 = nn.Linear(DIM, HEADS * HEAD_DIM, bias=False)
            self.o2 = nn.Linear(HEADS * HEAD_DIM, DIM, bias=False)
        self.w13 = nn.Linear(DIM, 2 * FFN, bias=False)
        self.w2 = nn.Linear(FFN, DIM, bias=False)
        with torch.no_grad():
            self.o.weight.mul_(0.1)
            self.w2.weight.mul_(0.1)
            if vis_xattn:
                self.o2.weight.mul_(0.02)

    def qkv_proj(self, hidden: torch.Tensor, tok_emb: torch.Tensor | None, pos: torch.Tensor):
        if self.first_block:
            assert tok_emb is not None
            a = torch.cat([_rms(tok_emb), _rms(hidden)], dim=-1)
        else:
            a = _rms(hidden)
        qkv = self.qkv(a).view(a.shape[0], HEADS + 2 * KV_HEADS, HEAD_DIM)
        q = qkv[:, :HEADS]
        k = qkv[:, HEADS : HEADS + KV_HEADS]
        v = qkv[:, HEADS + KV_HEADS :]
        q = rope(_rms(q), pos)
        k = rope(_rms(k), pos)
        return q, k, v

    @staticmethod
    def attend(q: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, mask: torch.Tensor | None, is_causal: bool = False):
        if is_causal and mask is None:
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k_all.transpose(0, 1)[None],
                v_all.transpose(0, 1)[None],
                is_causal=True,
                enable_gqa=True,
            )
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k_all.transpose(0, 1)[None],
                v_all.transpose(0, 1)[None],
                attn_mask=mask[None, None] if mask is not None else None,
                enable_gqa=True,
            )
        return out[0].transpose(0, 1).reshape(q.shape[0], HEADS * HEAD_DIM)

    def finish(self, hidden: torch.Tensor, attn_out: torch.Tensor, vis_kv: tuple[torch.Tensor, torch.Tensor] | None):
        h = hidden + self.o(attn_out)
        if self.vis_xattn and vis_kv is not None:
            q2 = _rms(self.q2(_rms(h)).view(-1, HEADS, HEAD_DIM))
            k2, v2 = vis_kv
            xout = F.scaled_dot_product_attention(
                q2.transpose(0, 1)[None],
                k2.transpose(0, 1)[None],
                v2.transpose(0, 1)[None],
                enable_gqa=True,
            )
            h = h + self.o2(xout[0].transpose(0, 1).reshape(-1, HEADS * HEAD_DIM))
        g = self.w13(_rms(h)).view(-1, FFN, 2)
        h = h + self.w2(F.relu(g[..., 0]).square() * g[..., 1])
        return h


class EagleLabHead(nn.Module):
    """Composable EAGLE-3 draft head supporting 1..N layers, 3..4 feature layers, and pooled visual KV."""

    def __init__(
        self,
        vocab_ids: torch.Tensor,
        embedding: torch.Tensor,
        target_head: torch.Tensor,
        final_norm: torch.Tensor,
        *,
        feature_layers: tuple[int, ...] = (2, 11, 19),
        num_layers: int = 1,
        vis_mode: str = "none",
        vis_tokens: int = 128,
    ):
        super().__init__()
        if vis_mode not in ("none", "prefix", "xattn"):
            raise ValueError(f"unsupported vis_mode: {vis_mode}")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.feature_layers = tuple(feature_layers)
        self.num_layers = num_layers
        self.vis_mode = vis_mode
        self.vis_tokens = vis_tokens if vis_mode != "none" else 0
        self.register_buffer("vocab_ids", vocab_ids.long(), persistent=True)
        self.embedding = nn.Embedding.from_pretrained(embedding.float(), freeze=True)
        self.fc = nn.Linear(len(self.feature_layers) * DIM, DIM, bias=False)
        if vis_mode != "none":
            self.vis_kv = nn.Linear(DIM, 2 * KV_HEADS * HEAD_DIM, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.vis_kv.weight, mean=0.0, std=0.02)
        else:
            self.vis_kv = None
        # For vis_mode == "xattn", attach visual cross-attention to the final block
        # (or block 0 when num_layers == 1). For multi-layer, block 0 sees visual context
        # immediately so all deeper layers benefit too!
        self.blocks = nn.ModuleList(
            [EagleBlock(first_block=(i == 0), vis_xattn=(vis_mode == "xattn" and i == 0)) for i in range(num_layers)]
        )
        self.norm = nn.RMSNorm(DIM, eps=1e-5)
        self.head = nn.Linear(DIM, len(vocab_ids), bias=False)
        with torch.no_grad():
            self.head.weight.copy_(target_head[vocab_ids].float())
            self.norm.weight.copy_(final_norm.float())

    def fuse(self, feats: torch.Tensor) -> torch.Tensor:
        n_feat = len(self.feature_layers)
        parts = feats.view(*feats.shape[:-1], n_feat, DIM)
        return self.fc(_rms(parts).flatten(-2))

    def compute_vis_kv(self, img_feats: torch.Tensor | None, *, q8_prefix: bool) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.vis_mode == "none" or self.vis_kv is None or img_feats is None or img_feats.shape[0] == 0:
            return None
        pooled = pool_visual_tokens_exact(img_feats, self.vis_tokens)
        vis_h = self.fuse(pooled)
        kv = self.vis_kv(_rms(vis_h)).view(-1, 2, KV_HEADS, HEAD_DIM)
        k_vis = _rms(kv[:, 0])  # unrotated (equivalent to RoPE pos 0)
        v_vis = kv[:, 1]
        if q8_prefix:
            k_vis, v_vis = q8_prefix_row(k_vis), q8_prefix_row(v_vis)
        return k_vis, v_vis

    @torch.no_grad()
    def warm_start_from_v1(self, v1_state: dict[str, torch.Tensor], target_layers=None):
        """Warm-start any EagleLabHead architecture cleanly from a trained v1 safetensors dict."""
        src_fc = v1_state["fc.weight"].float()
        if src_fc.shape == self.fc.weight.shape:
            self.fc.weight.copy_(src_fc)
        elif src_fc.shape[1] < self.fc.weight.shape[1]:
            # E.g. 3-layer -> 4-layer fusion: preserve first 3*DIM columns, small init for new layer(s).
            nn.init.normal_(self.fc.weight, mean=0.0, std=0.01)
            self.fc.weight[:, : src_fc.shape[1]].copy_(src_fc)
        else:
            raise ValueError(f"cannot warm-start fc {self.fc.weight.shape} from {src_fc.shape}")

        b0 = self.blocks[0]
        b0.qkv.weight.copy_(v1_state["qkv.weight"].float())
        b0.o.weight.copy_(v1_state["o.weight"].float())
        b0.w13.weight.copy_(v1_state["w13.weight"].float())
        b0.w2.weight.copy_(v1_state["w2.weight"].float())
        self.norm.weight.copy_(v1_state["norm.weight"].float())
        if "head.weight" in v1_state:
            self.head.weight.copy_(v1_state["head.weight"].float())
        elif "head_down.weight" in v1_state:
            w = v1_state["head_up.weight"].float() @ v1_state["head_down.weight"].float()
            self.head.weight.copy_(w)

        # Initialize any additional decoder blocks (>0) near identity residual (optionally from target layers).
        for idx in range(1, self.num_layers):
            blk = self.blocks[idx]
            if target_layers is not None:
                tl = target_layers[str(min(20, 19 + idx))]
                blk.qkv.weight.copy_(tl.attention.wqkv.weight.float())
                blk.o.weight.copy_(tl.attention.wo.weight.float() * 0.05)
                blk.w13.weight.copy_(tl.feed_forward.w13.weight.float())
                blk.w2.weight.copy_(tl.feed_forward.w2.weight.float() * 0.05)
            else:
                blk.o.weight.mul_(0.05)
                blk.w2.weight.mul_(0.05)


class MultiViewDraftDataset(Dataset):
    """Samples one of `{1280-crop, 1280-crop-safe, 1280-crop-aggr}` per page for draft training."""

    VIEWS = ("1280-crop", "1280-crop-safe", "1280-crop-aggr")
    PROBS = (0.34, 0.33, 0.33)

    def __init__(
        self,
        records: list[dict],
        mod,
        config,
        tokenizer,
        max_total_tokens: int,
        max_gen_tokens: int,
        fixed_view: str | None = None,
    ):
        self.records = records
        self.mod = mod
        self.config = config
        self.tokenizer = tokenizer
        self.max_total_tokens = max_total_tokens
        self.max_gen_tokens = max_gen_tokens
        self.fixed_view = fixed_view

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict | None:
        r = self.records[idx]
        view = self.fixed_view or r.get("view") or random.choices(self.VIEWS, weights=self.PROBS, k=1)[0]
        try:
            img = Image.open(r["path"]).convert("RGB")
            img_v = student_image(self.mod, img, 1280, True)
            batch = self.mod.process_batch(
                self.tokenizer,
                self.config,
                [(img_v, tq.PROMPT)],
                max_length=self.config.max_seq_len,
                min_dimension=64,
                max_dimension=1280,
            )
        except Exception:
            return None
        pl = batch["tokens"].shape[1]
        max_gen = min(self.max_gen_tokens, self.max_total_tokens - pl)
        if max_gen < 8:
            return None
        gen_ids = list(r["token_ids"][:max_gen])
        if len(gen_ids) < 8:
            return None
        extra_ids = list(gen_ids[:-1])
        if len(extra_ids) < 256:
            extra_ids.extend([0] * (256 - len(extra_ids)))
        prune_mode = "safe" if view == "1280-crop-safe" else ("aggr" if view == "1280-crop-aggr" else None)
        packed = sp.pack_sparse_view(self.config, batch, extra_ids, prune_mode)
        packed["targets"] = torch.tensor(gen_ids, dtype=torch.long)
        packed["view"] = view
        packed["id"] = r["id"]
        return packed


def load_frozen_student_overlay(
    model_dir: pathlib.Path,
    overlay_path: pathlib.Path,
    device: torch.device,
):
    """Load frozen bit-exact V2 / V3-Sparse mixed W4/W8 student overlay onto `device`."""
    mod = tq.import_falcon_module(model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(model_dir / "config.json"))
    src = load_file(str(model_dir / "model.safetensors"))
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(src, strict=True, assign=True)
    with safe_open(str(overlay_path), framework="pt") as ckpt:
        meta = ckpt.metadata() or {}
    kv_q8_layers = {int(x) for x in meta.get("kv_q8_layers", "").split(",") if x.strip()}
    ov = load_file(str(overlay_path))
    n_w8, n_w4 = 0, 0
    with torch.no_grad():
        if "img_projector.weight" in ov:
            s_model.img_projector.weight.copy_(ov["img_projector.weight"].float())
        if "norm.weight" in ov:
            s_model.norm.weight.copy_(ov["norm.weight"].float())
        for i in range(config.n_layers):
            layer = s_model.layers[str(i)]
            sinks_k = f"layers.{i}.attention.sinks"
            if sinks_k in ov:
                layer.attention.sinks.copy_(ov[sinks_k].float())
            for suffix, lin in (
                ("attention.wqkv", layer.attention.wqkv),
                ("attention.wo", layer.attention.wo),
                ("feed_forward.w13", layer.feed_forward.w13),
                ("feed_forward.w2", layer.feed_forward.w2),
            ):
                base = f"layers.{i}.{suffix}"
                if f"{base}.w8_codes" in ov:
                    codes = ov[f"{base}.w8_codes"].float()
                    scales = ov[f"{base}.w8_scales"].float().unsqueeze(-1)
                    w_deq = (codes.view(codes.shape[0], -1, 64) * scales).reshape_as(codes)
                    lin.weight.copy_(w_deq)
                    n_w8 += 1
                else:
                    qw = ov[f"{base}.qweight"]
                    sc = ov[f"{base}.scales"].float().unsqueeze(-1)
                    zr = ov[f"{base}.zeros"].float().unsqueeze(-1)
                    rows, half_cols = qw.shape
                    qw_g = qw.view(rows, half_cols // 16, 16)
                    q_lo = (qw_g & 0x0F).float()
                    q_hi = (qw_g >> 4).float()
                    q_full = torch.cat([q_lo, q_hi], dim=-1)
                    w_deq = (q_full * sc + zr).reshape(rows, half_cols * 2)
                    lin.weight.copy_(w_deq)
                    n_w4 += 1
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
        param.requires_grad_(False)
    s_model.freqs_cis_golden = src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.eval()
    rot_mats = tq.build_kv_rotation_matrices(device)
    # Weights are already exact dequantized grid values, so w8_layers=empty & we use w_mode=0 (no re-quant).
    wrapper = v2.QATFalconV2(s_model, mod, set(), kv_q8_layers, rot_mats, is_teacher=False).eval()
    print(f"[eagle-lab] loaded exact overlay {overlay_path.name} ({n_w8} W8, {n_w4} W4, kv_q8={sorted(kv_q8_layers)})", flush=True)
    return mod, config, wrapper


@torch.no_grad()
def extract_student_features_sparse(
    student: v2.QATFalconV2,
    mod,
    item: dict,
    feature_layers: tuple[int, ...],
    vocab_ids: torch.Tensor,
    output_weight: torch.Tensor,
    device: torch.device,
    *,
    need_probs: bool = True,
    need_img_feats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run exact W4/W8+Q4Rot student on one dense or blank-pruned page."""
    tokens = item["tokens"].to(device, non_blocking=True)
    pos_t = item["pos_t"].to(device, non_blocking=True)
    pos_hw = item["pos_hw"].to(device, non_blocking=True)
    valid_patches = item["valid_patches"].to(device, non_blocking=True)
    y_orig = item["targets"].to(device, non_blocking=True)
    pl = item["prompt_len"]
    n = y_orig.shape[0]
    gl = tokens.shape[1] - pl

    m = student.model
    c = m.config
    cos_all, sin_all = tq.precompute_rope_real(mod, m.freqs_cis, m.freqs_cis_golden, pos_t, pos_hw)
    prefill_mask = tq.make_prefill_mask(tokens[0, :pl], c.image_cls_token_id, c.img_end_id, device)
    decode_mask = tq.make_decode_mask(pl, gl, device)

    h = m.tok_embeddings(tokens).to(torch.bfloat16)
    valid_feats = F.linear(valid_patches.to(torch.bfloat16), m.img_projector.weight.to(torch.bfloat16))
    h = torch.masked_scatter(h, E.repeat(tokens == c.img_id, "b s -> b s d", d=h.size(-1)), valid_feats)

    captured_text: list[torch.Tensor] = []
    captured_img: list[torch.Tensor] = []
    img_mask_prompt = (tokens[0, :pl] == c.img_id) if need_img_feats else None

    for i in range(c.n_layers):
        layer = m.layers[str(i)]
        a, f = layer.attention, layer.feed_forward
        kv_mode = 2 if i in student.kv_q8_layers else 1
        # w_mode = 0: weights are already bit-exact dequantized W4/W8 overlay values!
        h = tq._compiled_student_layer_split(
            h,
            a.wqkv.weight,
            a.wo.weight,
            a.sinks,
            f.w13.weight,
            f.w2.weight,
            cos_all,
            sin_all,
            pl,
            prefill_mask,
            decode_mask,
            student.rot_mats_t,
            student.rot_mats,
            0,
            kv_mode,
        )
        if i in feature_layers:
            captured_text.append(h[0, pl - 1 : pl - 1 + n].float())
            if need_img_feats:
                captured_img.append(h[0, :pl][img_mask_prompt].float())

    h_norm = F.rms_norm(h[0, pl - 1 : pl - 1 + n], (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)
    s_arg, s_probs = tdq.verifier_targets(h_norm, output_weight, vocab_ids, need_probs=need_probs)
    text_feats = torch.cat(captured_text, dim=-1)
    img_feats = torch.cat(captured_img, dim=-1) if need_img_feats else None
    return text_feats, img_feats, y_orig, s_arg, s_probs


def export_lab_safetensors(draft: EagleLabHead, out_path: pathlib.Path, extra_meta: dict[str, str]):
    """Export FP32 safetensors. Uses exact `v1` tensor schema when compatible (`1L, 3feat, none`)."""
    is_v1 = (draft.num_layers == 1) and (draft.feature_layers == (2, 11, 19)) and (draft.vis_mode == "none")
    state = {k: v.detach().cpu() for k, v in draft.state_dict().items() if k != "embedding.weight"}
    tensors: dict[str, torch.Tensor] = {}
    if is_v1:
        tensors["fc.weight"] = state["fc.weight"].float().contiguous()
        tensors["qkv.weight"] = state["blocks.0.qkv.weight"].float().contiguous()
        tensors["o.weight"] = state["blocks.0.o.weight"].float().contiguous()
        tensors["w13.weight"] = state["blocks.0.w13.weight"].float().contiguous()
        tensors["w2.weight"] = state["blocks.0.w2.weight"].float().contiguous()
        tensors["norm.weight"] = state["norm.weight"].float().contiguous()
        tensors["head.weight"] = state["head.weight"].float().contiguous()
        tensors["vocab_ids"] = state["vocab_ids"].to(torch.int32).contiguous()
        fmt = FORMAT_V1
    else:
        for k, v in state.items():
            if k == "vocab_ids":
                tensors[k] = v.to(torch.int32).contiguous()
            else:
                tensors[k] = v.float().contiguous()
        fmt = FORMAT_V2

    n_params = sum(t.numel() for k, t in tensors.items() if k != "vocab_ids")
    w4_bytes_est = sum(
        (t.numel() * 0.5625) if (k.endswith(".weight") and t.ndim == 2 and t.shape[1] % 32 == 0) else (t.numel() * 4)
        for k, t in tensors.items()
    )
    meta = {
        "format": fmt,
        "layers": ",".join(map(str, draft.feature_layers)),
        "n_feat_layers": str(len(draft.feature_layers)),
        "num_layers": str(draft.num_layers),
        "vis_mode": draft.vis_mode,
        "vis_tokens": str(draft.vis_tokens),
        "dim": str(DIM),
        "heads": str(HEADS),
        "kv_heads": str(KV_HEADS),
        "head_dim": str(HEAD_DIM),
        "ffn": str(FFN),
        "rope_theta": "10000",
        "norm_eps": "1e-5",
        "draft_vocab": str(len(state["vocab_ids"])),
        "image": "false" if draft.vis_mode == "none" else "pooled",
        "trainable_params": str(n_params),
        "est_w4_mb": f"{w4_bytes_est / (1024 * 1024):.2f}",
        **extra_meta,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial")
    save_file(tensors, str(tmp), metadata=meta)
    tmp.replace(out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--overlay", type=pathlib.Path, required=True, help="Bit-exact W4/W8 target overlay safetensors")
    p.add_argument("--init-safetensors", type=pathlib.Path, required=True, help="Warm-start v1 draft-head.safetensors")
    p.add_argument("--index", type=pathlib.Path, required=True, help="JSONL training index")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--layers", type=str, default="2,11,19", help="Target feature layers (e.g. '2,11,19' or '2,11,19,21')")
    p.add_argument("--num-layers", type=int, default=1, help="Number of stacked EAGLE-3 decoder blocks")
    p.add_argument("--vis-mode", choices=["none", "prefix", "xattn"], default="none")
    p.add_argument("--vis-tokens", type=int, default=128)
    p.add_argument("--max-pages", type=int, default=6000)
    p.add_argument("--max-gen-tokens", type=int, default=2048)
    p.add_argument("--max-total-tokens", type=int, default=10240)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--step-decay", type=float, default=0.85)
    p.add_argument("--window", type=int, default=384)
    p.add_argument("--windows-per-page", type=int, default=3)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--new-lr-mult", type=float, default=1.0, help="LR multiplier for newly initialized layers")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261140)
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    torch._inductor.config.triton.cudagraphs = False

    feature_layers = tuple(int(x) for x in args.layers.split(",") if x.strip())
    need_img_feats = args.vis_mode != "none"

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    mod, config, student = load_frozen_student_overlay(args.model_dir, args.overlay, device)

    # Load warm-start v1 weights & vocabulary.
    with safe_open(str(args.init_safetensors), framework="pt") as f:
        v1_state = {k: f.get_tensor(k) for k in f.keys()}
    vocab_ids_gpu = v1_state["vocab_ids"].long().to(device)
    t2d = torch.full((config.vocab_size,), -1, dtype=torch.long, device=device)
    t2d[vocab_ids_gpu] = torch.arange(len(vocab_ids_gpu), device=device)
    output_weight = student.model.output.weight.detach()

    draft = EagleLabHead(
        vocab_ids_gpu,
        student.model.tok_embeddings.weight.detach(),
        output_weight,
        student.model.norm.weight.detach(),
        feature_layers=feature_layers,
        num_layers=args.num_layers,
        vis_mode=args.vis_mode,
        vis_tokens=args.vis_tokens,
    ).to(device)
    draft.warm_start_from_v1(v1_state, target_layers=student.model.layers)
    del v1_state

    n_trainable = sum(p.numel() for p in draft.parameters() if p.requires_grad)
    w4_mb = sum(
        (p.numel() * 0.5625) if (p.ndim == 2 and p.shape[1] % 32 == 0) else (p.numel() * 4)
        for p in draft.parameters()
        if p.requires_grad
    ) / (1024 * 1024)
    print(
        f"[eagle-lab] run={args.run} layers={feature_layers} num_layers={args.num_layers} "
        f"vis={args.vis_mode}({args.vis_tokens}) params={n_trainable/1e6:.2f}M est_w4={w4_mb:.2f}MB "
        f"steps={args.steps} decay={args.step_decay} lr={args.lr}",
        flush=True,
    )

    # Strict deterministic internal validation split (disjoint from held-out eval sets).
    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    train_pool, val_base = paired_split(records, args.val_pages, seed=20261135)
    # Remove paired_split's duplicate crop views; keep unique page IDs for multi-view sampling.
    seen_ids = set()
    unique_train = []
    for r in train_pool:
        if r["id"] not in seen_ids:
            seen_ids.add(r["id"])
            unique_train.append(r)
    rng = random.Random(args.seed)
    rng.shuffle(unique_train)
    train_records = unique_train[: args.max_pages]

    val_views = [dict(r, view=v) for r in val_base for v in MultiViewDraftDataset.VIEWS]
    val_ds = MultiViewDraftDataset(val_views, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens)
    val_cache = []
    for i in range(len(val_ds)):
        it = val_ds[i]
        if it is None:
            continue
        tf, imf, y_orig, s_arg, _ = extract_student_features_sparse(
            student, mod, it, feature_layers, vocab_ids_gpu, output_weight, device,
            need_probs=False, need_img_feats=need_img_feats,
        )
        val_cache.append((it["view"], tf, imf, y_orig, s_arg))
    print(f"[eagle-lab] train_pages={len(train_records)} val_views={len(val_cache)}", flush=True)

    meta_base = {
        "target_overlay": args.overlay.name,
        "steps_trained": str(args.steps),
        "step_decay": str(args.step_decay),
        "kl_weight": str(args.kl_weight),
        "draft_qat": "true",
    }

    m0 = ev5.evaluate_eagle(draft, val_cache, args.steps, device, transcript_chain=True)
    print(
        f"[step    0] VAL ver@0.45={m0['verified_045']:.4f} mean_acc={m0['mean_accept']:.4f} "
        f"acc={m0['acc']} cov={m0['vocab_coverage']:.4f} views={m0['per_view']}",
        flush=True,
    )
    with (args.run / "metrics.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps({"step": 0, **m0}) + "\n")
    if args.eval_only:
        (args.run / "summary.json").write_text(json.dumps(m0, indent=2), encoding="utf8")
        return

    best_sel = m0["verified_045"]
    export_lab_safetensors(draft, args.run / "best-draft-head.safetensors", {**meta_base, "step": "0", "verified_045": f"{best_sel:.4f}"})

    qat = ev5.EagleDraftQAT(draft)
    new_params, base_params = [], []
    for name, p in draft.named_parameters():
        if not p.requires_grad:
            continue
        is_new = (
            name.startswith("vis_kv.")
            or ".q2." in name
            or ".o2." in name
            or (name.startswith("blocks.") and not name.startswith("blocks.0."))
            or (name == "fc.weight" and len(feature_layers) > 3)
        )
        (new_params if is_new else base_params).append(p)
    trainable = base_params + new_params
    param_groups = [{"params": base_params, "lr": args.lr}]
    if new_params:
        param_groups.append({"params": new_params, "lr": args.lr * args.new_lr_mult})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    total_steps = math.ceil(len(train_records) / args.accum)
    wu = max(args.warmup, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / wu) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s / max(total_steps, 1), 1.0)))),
    )

    train_ds = MultiViewDraftDataset(train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens)
    loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=tq.collate_single,
        pin_memory=True,
        prefetch_factor=4 if args.workers > 0 else None,
    )
    weights = torch.tensor([args.step_decay**j for j in range(args.steps)], device=device)
    step = 0
    seen = 0
    acc_loss = 0.0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    for item in loader:
        if item is None:
            continue
        text_feats, img_feats, y_orig, s_arg, s_probs = extract_student_features_sparse(
            student, mod, item, feature_layers, vocab_ids_gpu, output_weight, device,
            need_probs=(args.kl_weight > 0.0), need_img_feats=need_img_feats,
        )
        n = y_orig.shape[0]
        if n < 8:
            continue
        if seen % args.accum == 0:
            qat.refresh()
        in_tokens = torch.cat([y_orig, torch.full((args.steps + 1,), -1, dtype=torch.long, device=device)])
        tg_tokens = torch.cat([s_arg, torch.full((args.steps + 1,), -1, dtype=torch.long, device=device)])
        width = min(args.window, n - 1)
        n_win = args.windows_per_page if n - 1 > width else 1
        for _ in range(n_win):
            start = random.randint(0, n - 1 - width)
            window = torch.arange(start, start + width, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = qat.quantized_forward(text_feats, in_tokens, None, img_feats, start, width, args.steps)
                loss = 0.0
                for j, lg in enumerate(logits):
                    pos_j = window + j + 1
                    valid = pos_j < n
                    if not valid.any():
                        continue
                    lg_v = lg[valid].float()
                    tg_v = tg_tokens[pos_j[valid]]
                    d = t2d[tg_v.clamp(min=0)]
                    ce = F.cross_entropy(lg_v, d, ignore_index=-1, reduction="sum") / (d >= 0).sum().clamp_min(1)
                    if args.kl_weight > 0.0:
                        sp_v = s_probs[pos_j[valid]].float()
                        kl = F.kl_div(F.log_softmax(lg_v, dim=-1), sp_v, reduction="batchmean")
                        step_loss = args.kl_weight * kl + (1.0 - args.kl_weight) * ce
                    else:
                        step_loss = ce
                    loss = loss + weights[j] * step_loss
                loss = loss / (weights.sum() * n_win)
            (loss / args.accum).backward()
            acc_loss += float(loss.detach().item())

        seen += 1
        if seen % args.accum == 0 or seen == len(train_records):
            if seen % args.accum:
                for param in trainable:
                    if param.grad is not None:
                        param.grad.mul_(args.accum / (seen % args.accum))
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == 1:
                dt = time.time() - t0
                denom = args.accum * (25 if step > 1 else 1)
                print(
                    f"[step {step:4d}/{total_steps}] pages={seen} lr={sched.get_last_lr()[0]:.2e} "
                    f"loss={acc_loss / denom:.4f} {seen / max(dt, 1e-6):.2f} pages/s",
                    flush=True,
                )
                acc_loss = 0.0
            if step % args.eval_every == 0 or step == total_steps:
                m = ev5.evaluate_eagle(draft, val_cache, args.steps, device, transcript_chain=True)
                sel = m["verified_045"]
                print(
                    f"[step {step:4d}] VAL ver@0.45={sel:.4f} (best={best_sel:.4f}) "
                    f"mean_acc={m['mean_accept']:.4f} acc={m['acc']} views={m['per_view']}",
                    flush=True,
                )
                with (args.run / "metrics.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps({"step": step, **m}) + "\n")
                export_lab_safetensors(draft, args.run / "last-draft-head.safetensors", {**meta_base, "step": str(step), "verified_045": f"{sel:.4f}"})
                if sel > best_sel:
                    best_sel = sel
                    export_lab_safetensors(
                        draft,
                        args.run / "best-draft-head.safetensors",
                        {**meta_base, "step": str(step), "verified_045": f"{sel:.4f}", "mean_accept": f"{m['mean_accept']:.4f}"},
                    )
                    print(f"[step {step:4d}] -> saved NEW BEST ({best_sel:.4f})", flush=True)


if __name__ == "__main__":
    main()
