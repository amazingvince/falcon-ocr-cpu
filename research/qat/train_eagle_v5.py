#!/usr/bin/env python3
"""EAGLE-3 V5 Multi-Resolution Adaptive QAT Trainer for Falcon-OCR (W4G32-Asym + Q8-KV).

Upgrades over `train_eagle_lab.py`:
  1. Full 7-view adaptive curriculum (`AdaptiveDraftDataset`) matching `--adaptive`
     runtime routing (`1536`, `1536-safe`, `1280-safe`, `1280-aggr`, `1024-safe`,
     `1024-aggr`, `768-safe`) via `v4.crop_first_student_image` + `sp.pack_sparse_view`,
     validated across 5 adaptive views (`v4.VAL_VIEWS`) on the disjoint 32 dev pages.
  2. Target-aligned input prefix + self-feed calibration (`unroll_eagle` with
     `--self-feed-prob 0.25`): verified base prefix `0..end-1` uses `y_orig`,
     unrolled steps `j >= 2` feed target-aligned `s_arg` or the drafter's own
     detached greedy prediction, with confidence suppression on wrong branches.
  3. Domain + numeric/table/stress weighted sampling (`v5.build_v5_sampling_weights`)
     and depth-7 default (`--steps 7`, `--lr 3.5e-5`, `--max-pages 12000`,
     `--accum 8`, `--eval-every 200`).
  4. Automatic prepacked W4 export via `pack_draft_head.pack` alongside
     `best-draft-head.safetensors` and `last-draft-head.safetensors` for
     single-layer text-only drafters.
"""
from __future__ import annotations

import argparse
import copy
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "draft-head" / "train"))
sys.path.insert(0, str(ROOT))

import research.qat.pack_draft_head as pack_draft_head  # noqa: E402
import research.qat.train_draft_qat as tdq  # noqa: E402
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as sp  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
import research.qat.train_qat_v5 as v5  # noqa: E402
import research.qat.train_qat_v51_longctx as v51  # noqa: E402
from research.qat.crop_views import paired_split  # noqa: E402
from eagle3 import DIM, FFN, HEADS, HEAD_DIM, KV_HEADS, gated_speedups, q8_prefix_row, rope  # noqa: E402

FORMAT_V1 = "falcon-ocr-draft-head-v1"
FORMAT_V2 = "falcon-ocr-draft-head-v2"

V5_DRAFT_VIEWS = tuple(v4.V4_NAMES)
V5_DRAFT_PROBS = (0.18, 0.10, 0.20, 0.12, 0.22, 0.10, 0.08)
VAL_VIEWS = v4.VAL_VIEWS
LONG_VAL_VIEWS = v51.LONG_VAL_VIEWS


def pool_visual_tokens_exact(img_feats: torch.Tensor, max_tokens: int) -> torch.Tensor:
    """Deterministic disjoint-bin 1D average pooling along raster reading order."""
    n, c = img_feats.shape
    if n <= max_tokens or max_tokens <= 0:
        return img_feats
    m = max_tokens
    starts = [(i * n) // m for i in range(m)]
    ends = [((i + 1) * n) // m for i in range(m)]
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
    def attend(
        q: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        mask: torch.Tensor | None,
        is_causal: bool = False,
    ):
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


def copy_feature_weights(draft, src_fc, source_layers):
    """Keep each warm-start projection block paired with its captured layer."""
    weight = draft.fc.weight
    if src_fc.shape[1] > weight.shape[1]:
        raise ValueError(f"cannot warm-start fc {weight.shape} from {src_fc.shape}")
    if src_fc.shape[1] < weight.shape[1]:
        nn.init.normal_(weight, mean=0.0, std=0.01)
    if not source_layers:
        weight[:, :src_fc.shape[1]].copy_(src_fc)
        return
    blocks = dict(zip(source_layers, src_fc.split(DIM, dim=1), strict=True))
    for layer, dst in zip(draft.feature_layers, weight.split(DIM, dim=1), strict=True):
        if layer in blocks:
            dst.copy_(blocks[layer])


def copy_first_block_weights(block: EagleBlock, state: dict[str, torch.Tensor]):
    prefix = "blocks.0." if "blocks.0.qkv.weight" in state else ""
    for name in ("qkv", "o", "w13", "w2"):
        getattr(block, name).weight.copy_(state[f"{prefix}{name}.weight"].float())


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
        draft_window: int = 0,
    ):
        super().__init__()
        if vis_mode not in ("none", "prefix", "xattn"):
            raise ValueError(f"unsupported vis_mode: {vis_mode}")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if draft_window < 0:
            raise ValueError("draft_window must be >= 0")
        self.feature_layers = tuple(feature_layers)
        self.num_layers = num_layers
        self.vis_mode = vis_mode
        self.vis_tokens = vis_tokens if vis_mode != "none" else 0
        self.draft_window = int(draft_window)
        self.register_buffer("vocab_ids", vocab_ids.long(), persistent=True)
        self.embedding = nn.Embedding.from_pretrained(embedding.float(), freeze=True)
        self.fc = nn.Linear(len(self.feature_layers) * DIM, DIM, bias=False)
        if vis_mode != "none":
            self.vis_kv = nn.Linear(DIM, 2 * KV_HEADS * HEAD_DIM, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.vis_kv.weight, mean=0.0, std=0.02)
        else:
            self.vis_kv = None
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
        k_vis = _rms(kv[:, 0])
        v_vis = kv[:, 1]
        if q8_prefix:
            k_vis, v_vis = q8_prefix_row(k_vis), q8_prefix_row(v_vis)
        return k_vis, v_vis

    @torch.no_grad()
    def warm_start_from_v1(self, init_state: dict[str, torch.Tensor], target_layers=None, source_layers=()):
        """Warm-start cleanly from a trained v1 or v2 draft safetensors dict."""
        copy_feature_weights(self, init_state["fc.weight"], source_layers)
        b0 = self.blocks[0]
        copy_first_block_weights(b0, init_state)
        if self.vis_kv is not None and "vis_kv.weight" in init_state:
            self.vis_kv.weight.copy_(init_state["vis_kv.weight"].float())
        if b0.vis_xattn and "blocks.0.q2.weight" in init_state and "blocks.0.o2.weight" in init_state:
            b0.q2.weight.copy_(init_state["blocks.0.q2.weight"].float())
            b0.o2.weight.copy_(init_state["blocks.0.o2.weight"].float())
        self.norm.weight.copy_(init_state["norm.weight"].float())
        if "head.weight" in init_state:
            self.head.weight.copy_(init_state["head.weight"].float())
        elif "head_down.weight" in init_state:
            w = init_state["head_up.weight"].float() @ init_state["head_down.weight"].float()
            self.head.weight.copy_(w)

        for idx in range(1, self.num_layers):
            blk = self.blocks[idx]
            prefix = f"blocks.{idx}"
            if f"{prefix}.qkv.weight" in init_state:
                blk.qkv.weight.copy_(init_state[f"{prefix}.qkv.weight"].float())
                blk.o.weight.copy_(init_state[f"{prefix}.o.weight"].float())
                blk.w13.weight.copy_(init_state[f"{prefix}.w13.weight"].float())
                blk.w2.weight.copy_(init_state[f"{prefix}.w2.weight"].float())
            elif target_layers is not None:
                tl = target_layers[str(min(20, 19 + idx))]
                blk.qkv.weight.copy_(tl.attention.wqkv.weight.float())
                blk.o.weight.copy_(tl.attention.wo.weight.float() * 0.05)
                blk.w13.weight.copy_(tl.feed_forward.w13.weight.float())
                blk.w2.weight.copy_(tl.feed_forward.w2.weight.float() * 0.05)
            else:
                blk.o.weight.mul_(0.05)
                blk.w2.weight.mul_(0.05)


def unroll_eagle(
    model: EagleLabHead,
    text_feats: torch.Tensor,
    base_tokens: torch.Tensor,
    chain_tokens: torch.Tensor | None,
    img_feats: torch.Tensor | None,
    start: int,
    width: int,
    steps: int,
    *,
    self_feed: bool,
    causal_upper_prefix: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Deployment-exact EAGLE-3 unroll with sink-pinned sliding-window attention:
    when `eff_window > 0`, position `q` attends to
    `(k <= q) & ((k < eff_sinks) | (k >= q + 1 - (eff_window - eff_sinks)))`
    where `eff_sinks = min(draft_sink_tokens, eff_window // 2)`, matching Rust `attend.rs` 100%.
    """
    device = text_feats.device
    end = start + width
    window = torch.arange(start, end, device=device)
    base_pos = torch.arange(end, device=device)
    chain_src = chain_tokens if chain_tokens is not None else base_tokens
    eff_window = getattr(model, "draft_window", 0)
    eff_sinks = min(getattr(model, "draft_sink_tokens", 0), eff_window // 2)

    vis_kv = model.compute_vis_kv(img_feats, q8_prefix=True)
    use_vis_prefix = (model.vis_mode == "prefix") and (vis_kv is not None)
    xattn_kv = vis_kv if (model.vis_mode == "xattn") else None
    n_vis = vis_kv[0].shape[0] if use_vis_prefix else 0

    base_hidden = model.fuse(text_feats[:end])
    base_tok_emb = model.embedding(base_tokens[:end].clamp(min=0))

    base_keys: list[torch.Tensor] = []
    base_vals: list[torch.Tensor] = []
    cur_base_h = base_hidden
    first_step_q: list[torch.Tensor] = []
    first_step_in_h: list[torch.Tensor] = []

    if end > 0 and (use_vis_prefix or eff_window > 0):
        causal_base = torch.tril(torch.ones((end, end), dtype=torch.bool, device=device))
        if eff_window > 0:
            win_b = base_pos[None, :] >= (base_pos[:, None] + 1 - (eff_window - eff_sinks))
            if eff_sinks > 0:
                win_b = win_b | (base_pos[None, :] < eff_sinks)
            causal_base = causal_base & win_b
        if use_vis_prefix:
            vis_vis = torch.ones((end, n_vis), dtype=torch.bool, device=device)
            base_mask = torch.cat([vis_vis, causal_base], dim=1)
        else:
            base_mask = causal_base
    else:
        base_mask = None

    for li, blk in enumerate(model.blocks):
        q_b, k_b, v_b = blk.qkv_proj(cur_base_h, base_tok_emb if li == 0 else None, base_pos)
        k_b_q, v_b_q = q8_prefix_row(k_b), q8_prefix_row(v_b)

        if li == 0 and use_vis_prefix:
            base_keys.append(torch.cat([vis_kv[0], k_b_q], dim=0))
            base_vals.append(torch.cat([vis_kv[1], v_b_q], dim=0))
        else:
            base_keys.append(k_b_q)
            base_vals.append(v_b_q)

        first_step_q.append(q_b[start:end])
        first_step_in_h.append(cur_base_h[start:end])

        if li + 1 < model.num_layers:
            if (li == 0 and use_vis_prefix) or (base_mask is not None and not causal_upper_prefix):
                m_b = base_mask if (li == 0 or not use_vis_prefix) else base_mask[:, n_vis:]
                attn_b = blk.attend(q_b, base_keys[li], base_vals[li], m_b, is_causal=False)
            else:
                attn_b = blk.attend(q_b, base_keys[li], base_vals[li], None, is_causal=True)
            cur_base_h = blk.finish(cur_base_h, attn_b, xattn_kv if li == 0 else None)

    chain_keys: list[list[torch.Tensor]] = [[base_keys[li]] for li in range(model.num_layers)]
    chain_vals: list[list[torch.Tensor]] = [[base_vals[li]] for li in range(model.num_layers)]
    base_vis_text = base_pos[None, :] <= window[:, None]
    if eff_window > 0:
        win_t = base_pos[None, :] >= (window[:, None] + 1 - (eff_window - eff_sinks))
        if eff_sinks > 0:
            win_t = win_t | (base_pos[None, :] < eff_sinks)
        base_vis_text = base_vis_text & win_t
    if use_vis_prefix:
        base_vis_l0 = torch.cat([torch.ones((width, n_vis), dtype=torch.bool, device=device), base_vis_text], dim=1)
    else:
        base_vis_l0 = base_vis_text
    eye_w = torch.eye(width, dtype=torch.bool, device=device)

    logits_out: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    hidden = base_hidden[start:end]

    for j in range(1, steps + 1):
        step_pos = window + j - 1
        chains = [eye_w] * (j - 1)
        mask_l0 = torch.cat([base_vis_l0] + chains, dim=1) if chains else base_vis_l0
        mask_hi = torch.cat([base_vis_text] + chains, dim=1) if chains else base_vis_text

        if j == 1:
            last_li = model.num_layers - 1
            blk = model.blocks[last_li]
            m_use = mask_l0 if last_li == 0 else mask_hi
            attn = blk.attend(first_step_q[last_li], chain_keys[last_li][0], chain_vals[last_li][0], m_use)
            hidden = blk.finish(first_step_in_h[last_li], attn, xattn_kv if last_li == 0 else None)
        else:
            if self_feed:
                step_tok = model.vocab_ids[logits_out[-1].detach().argmax(dim=-1)]
            else:
                step_tok = chain_src[step_pos].clamp(min=0)
            tok_emb = model.embedding(step_tok)
            h_cur = hidden
            for li, blk in enumerate(model.blocks):
                q, k, v = blk.qkv_proj(h_cur, tok_emb if li == 0 else None, step_pos)
                chain_keys[li].append(k)
                chain_vals[li].append(v)
                k_all = torch.cat(chain_keys[li], dim=0)
                v_all = torch.cat(chain_vals[li], dim=0)
                m_use = mask_l0 if li == 0 else mask_hi
                attn = blk.attend(q, k_all, v_all, m_use)
                h_cur = blk.finish(h_cur, attn, xattn_kv if li == 0 else None)
            hidden = h_cur

        logits = model.head(model.norm(hidden))
        logits_out.append(logits)
        targets.append(chain_src[window + j])

    return logits_out, targets


def compute_v5_loss(
    logits: list[torch.Tensor],
    vocab_ids: torch.Tensor,
    tg_tokens: torch.Tensor,
    t2d: torch.Tensor,
    s_probs: torch.Tensor | None,
    window: torch.Tensor,
    n: int,
    step_weights: torch.Tensor,
    *,
    kl_weight: float = 0.5,
    self_feed: bool = False,
    suppress_weight: float = 0.05,
) -> torch.Tensor:
    """Compute step-weighted EAGLE-3 loss with wrong-branch confidence suppression.

    When `self_feed=True`, steps `j >= 2` keep supervising `tg_v` only at positions
    where all prior steps `1..j-1` matched `tg_tokens` (`chain_ok`); positions where
    an earlier step mismatched (`~chain_ok`) receive a small confidence-suppression
    penalty so wrong tree branches drop below the `0.45` proposal threshold.
    """
    width = window.shape[0]
    device = window.device
    chain_ok = torch.ones(width, dtype=torch.bool, device=device)
    total_loss = torch.zeros((), dtype=torch.float32, device=device)

    for j, lg in enumerate(logits):
        pos_j = window + j + 1
        valid = pos_j < n
        if not valid.any():
            continue

        tg_all = tg_tokens[pos_j]
        sup_mask = (valid & chain_ok) if (self_feed and j >= 1) else valid
        step_loss = torch.zeros((), dtype=torch.float32, device=device)
        has_term = False

        if sup_mask.any():
            lg_v = lg[sup_mask].float()
            tg_v = tg_all[sup_mask]
            d = t2d[tg_v.clamp(min=0)]
            ce = F.cross_entropy(lg_v, d, ignore_index=-1, reduction="sum") / (d >= 0).sum().clamp_min(1)
            if kl_weight > 0.0 and s_probs is not None:
                sp_v = s_probs[pos_j[sup_mask]].float()
                kl = F.kl_div(F.log_softmax(lg_v, dim=-1), sp_v, reduction="batchmean")
                step_loss = step_loss + kl_weight * kl + (1.0 - kl_weight) * ce
            else:
                step_loss = step_loss + ce
            has_term = True

        if self_feed and j >= 1:
            bad_mask = valid & (~chain_ok)
            if bad_mask.any():
                max_p = lg[bad_mask].float().softmax(-1).amax(-1).clamp(max=0.999)
                suppress = suppress_weight * (-torch.log(1.0 - max_p)).mean()
                step_loss = step_loss + suppress
                has_term = True

        if has_term:
            total_loss = total_loss + step_weights[j] * step_loss

        if self_feed:
            pred_j = vocab_ids[lg.detach().argmax(dim=-1)]
            chain_ok = chain_ok & valid & (pred_j == tg_all)

    return total_loss / step_weights.sum()


class EagleDraftQAT(tdq.DraftQAT):
    """Deployment-exact W4G32-Asym straight-through QAT wrapper for any EagleLabHead."""

    def forward(
        self,
        text_feats: torch.Tensor,
        base_tokens: torch.Tensor,
        chain_tokens: torch.Tensor | None,
        img_feats: torch.Tensor | None,
        start: int,
        width: int,
        steps: int,
        self_feed: bool = False,
    ):
        return unroll_eagle(
            self.draft,
            text_feats,
            base_tokens,
            chain_tokens,
            img_feats,
            start,
            width,
            steps,
            self_feed=self_feed,
            causal_upper_prefix=chain_tokens is None,
        )

class DraftDataset(Dataset):
    SKIP_PACK_ERRORS = False

    def __init__(
        self,
        records: list[dict],
        mod,
        config,
        tokenizer,
        max_total_tokens: int,
        max_gen_tokens: int,
    ):
        self.records = records
        self.mod = mod
        self.config = config
        self.tokenizer = tokenizer
        self.max_total_tokens = max_total_tokens
        self.max_gen_tokens = max_gen_tokens

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict | None:
        r = self.records[idx]
        view = r.get("view") or random.choices(self.VIEWS, weights=self.PROBS, k=1)[0]
        processed = self.process_view(r, view)
        if processed is None:
            return None
        batch, prune_mode = processed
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
        try:
            packed = sp.pack_sparse_view(self.config, batch, extra_ids, prune_mode)
        except Exception:
            if self.SKIP_PACK_ERRORS:
                return None
            raise
        packed["targets"] = torch.tensor(gen_ids, dtype=torch.long)
        packed["view"] = view
        packed["id"] = r["id"]
        return packed


class AdaptiveDraftDataset(DraftDataset):
    """Samples across all 7 adaptive crop-first + sparse-pruned views per page."""

    VIEWS = V5_DRAFT_VIEWS
    PROBS = V5_DRAFT_PROBS
    SKIP_PACK_ERRORS = True

    def process_view(self, r, view):
        dim, crop_first, prune_mode = v4.V4_BY_NAME[view]
        try:
            raw_image = Image.open(r["path"])
            raw_image.load()
            if view == "1536":
                batch = self.mod.process_batch(
                    self.tokenizer,
                    self.config,
                    [(raw_image, tq.PROMPT)],
                    max_length=self.config.max_seq_len,
                    min_dimension=64,
                    max_dimension=1536,
                )
            else:
                img_v = v4.crop_first_student_image(self.mod, raw_image, dim, crop_first)
                batch = self.mod.process_batch(
                    self.tokenizer,
                    self.config,
                    [(img_v, tq.PROMPT)],
                    max_length=self.config.max_seq_len,
                    min_dimension=16,
                    max_dimension=max(dim, max(img_v.size)),
                )
        except Exception:
            return None
        return batch, prune_mode


def load_frozen_student_overlay(
    model_dir: pathlib.Path,
    overlay_path: pathlib.Path,
    device: torch.device,
    master_path: pathlib.Path | None = None,
):
    """Load frozen bit-exact V2 / V3 / V4 / V5 / V5.1 mixed W4/W8 student overlay onto `device`."""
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
    del ov
    if master_path is not None:
        master_ov = load_file(str(master_path))
        with torch.no_grad():
            if "img_projector.weight" in master_ov:
                s_model.img_projector.weight.copy_(master_ov["img_projector.weight"].float())
            if "norm.weight" in master_ov:
                s_model.norm.weight.copy_(master_ov["norm.weight"].float())
            for i in range(config.n_layers):
                sinks_k = f"layers.{i}.attention.sinks"
                if sinks_k in master_ov:
                    s_model.layers[str(i)].attention.sinks.copy_(master_ov[sinks_k].float())
        del master_ov
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
        param.requires_grad_(False)
    s_model.freqs_cis_golden = src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.eval()
    rot_mats = tq.build_kv_rotation_matrices(device)
    wrapper = v2.QATFalconV2(s_model, mod, set(), kv_q8_layers, rot_mats, is_teacher=False).eval()
    master_info = f", master={master_path.name}" if master_path is not None else ""
    print(f"[eagle-v5] loaded exact overlay {overlay_path.name} ({n_w8} W8, {n_w4} W4, kv_q8={sorted(kv_q8_layers)}{master_info})", flush=True)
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
    """Run exact W4/W8+Q4Rot student on one dense or blank-pruned adaptive page."""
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

    captured_text: dict[int, torch.Tensor] = {}
    captured_img: dict[int, torch.Tensor] = {}
    img_mask_prompt = (tokens[0, :pl] == c.img_id) if need_img_feats else None

    for i in range(c.n_layers):
        layer = m.layers[str(i)]
        a, f = layer.attention, layer.feed_forward
        kv_mode = 2 if i in student.kv_q8_layers else 1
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
            captured_text[i] = h[0, pl - 1 : pl - 1 + n].float()
            if need_img_feats:
                captured_img[i] = h[0, :pl][img_mask_prompt].float()

    h_norm = F.rms_norm(h[0, pl - 1 : pl - 1 + n], (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)
    s_arg, s_probs = tdq.verifier_targets(h_norm, output_weight, vocab_ids, need_probs=need_probs)
    text_feats = torch.cat([captured_text[i] for i in feature_layers], dim=-1)
    img_feats = torch.cat([captured_img[i] for i in feature_layers], dim=-1) if need_img_feats else None
    return text_feats, img_feats, y_orig, s_arg, s_probs


@torch.no_grad()
def evaluate_eagle(
    draft: EagleLabHead,
    val_cache: list[tuple[str, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]],
    steps: int,
    device: torch.device,
    *,
    transcript_chain: bool = False,
    tail_start: int | None = None,
) -> dict:
    """Deployment-exact W4G32-Asym + Q8-KV evaluation across adaptive or long-context validation views."""
    confidence = 0.45
    eval_draft = copy.deepcopy(draft, {id(draft.embedding): draft.embedding}).eval()
    for layer in eval_draft.modules():
        if isinstance(layer, nn.Linear):
            layer.weight.copy_(tdq.deployment_weight(layer.weight))

    by_view: dict[str, dict] = {}
    all_runs, all_confs, all_hits = [], [], []
    tail_runs, tail_confs, tail_hits = [], [], []
    correct = torch.zeros(steps)
    counted = torch.zeros(steps)
    in_vocab = 0
    total_toks = 0
    vocab_set = torch.zeros(65536, dtype=torch.bool, device=device)
    vocab_set[eval_draft.vocab_ids] = True

    with torch.autocast(device.type, enabled=False):
        for view, text_feats, img_feats, y_orig, s_arg in val_cache:
            text_feats = text_feats.to(device, non_blocking=True)
            img_feats = img_feats.to(device, non_blocking=True) if img_feats is not None else None
            y_orig = y_orig.to(device, non_blocking=True)
            s_arg = s_arg.to(device, non_blocking=True)
            n = y_orig.shape[0]
            if n < 8:
                continue
            in_vocab += int(vocab_set[s_arg].sum().item())
            total_toks += n
            in_tokens = torch.cat([y_orig, torch.full((steps + 1,), -1, dtype=torch.long, device=device)])
            tg_tokens = torch.cat([s_arg, torch.full((steps + 1,), -1, dtype=torch.long, device=device)])
            v_runs, v_confs, v_hits = [], [], []
            for start in range(0, n - 1, 1024):
                width = min(1024, n - 1 - start)
                logits, _ = unroll_eagle(
                    eval_draft,
                    text_feats,
                    in_tokens,
                    None if transcript_chain else tg_tokens,
                    img_feats,
                    start,
                    width,
                    steps,
                    self_feed=False,
                    causal_upper_prefix=transcript_chain,
                )
                window = torch.arange(start, start + width, device=device)
                ok_prev = torch.ones(width, dtype=torch.bool, device=device)
                run = torch.zeros(width, device=device)
                step_conf, step_hit = [], []
                for j, lg in enumerate(logits):
                    tg = tg_tokens[window + j + 1]
                    valid = tg >= 0
                    pred = eval_draft.vocab_ids[lg.argmax(-1)]
                    hit = (pred == tg) & valid
                    step_conf.append(lg.float().softmax(-1).amax(-1).masked_fill(~valid, 0.0))
                    step_hit.append(ok_prev & hit)
                    correct[j] += hit.sum().item()
                    counted[j] += valid.sum().item()
                    ok_prev = ok_prev & hit
                    run += ok_prev.float()
                    ok_prev = ok_prev & (tg == in_tokens[window + j + 1])
                v_runs.append(run.cpu())
                v_confs.append(torch.stack(step_conf, 1).cpu())
                v_hits.append(torch.stack(step_hit, 1).cpu())
            vr, vc, vh = torch.cat(v_runs), torch.cat(v_confs), torch.cat(v_hits)
            all_runs.append(vr)
            all_confs.append(vc)
            all_hits.append(vh)
            if tail_start is not None and vr.shape[0] > tail_start:
                tail_runs.append(vr[tail_start:])
                tail_confs.append(vc[tail_start:])
                tail_hits.append(vh[tail_start:])
            bucket = by_view.setdefault(view, {"runs": [], "confs": [], "hits": []})
            bucket["runs"].append(vr)
            bucket["confs"].append(vc)
            bucket["hits"].append(vh)

    runs = torch.cat(all_runs)
    confs = torch.cat(all_confs)
    hits = torch.cat(all_hits)
    acc = [round(x, 4) for x in (correct / counted.clamp(min=1)).tolist()]
    reach = [round(float((runs >= j).float().mean().item()), 4) for j in range(1, steps + 1)]
    gated = gated_speedups(confs, hits, single=5.0, rows=(1.2, 0.8), draft_ms=0.5)
    props = (confs >= confidence).int().cumprod(1)
    ver_045 = float((props * hits).sum(1).float().mean().item())
    prop_045 = float(props.sum(1).float().mean().item())

    per_view = {}
    for v, b in by_view.items():
        vr = torch.cat(b["runs"])
        vc = torch.cat(b["confs"])
        vh = torch.cat(b["hits"])
        vp = (vc >= confidence).int().cumprod(1)
        pv = {
            "mean_accept": round(float(vr.mean().item()), 4),
            "verified_045": round(float((vp * vh).sum(1).float().mean().item()), 4),
            "proposed_045": round(float(vp.sum(1).float().mean().item()), 4),
        }
        if tail_start is not None and any(r.shape[0] > tail_start for r in b["runs"]):
            t_vr = torch.cat([r[tail_start:] for r in b["runs"] if r.shape[0] > tail_start])
            t_vc = torch.cat([c[tail_start:] for c in b["confs"] if c.shape[0] > tail_start])
            t_vh = torch.cat([h[tail_start:] for h in b["hits"] if h.shape[0] > tail_start])
            t_vp = (t_vc >= confidence).int().cumprod(1)
            pv["tail_2k_ver_045"] = round(float((t_vp * t_vh).sum(1).float().mean().item()), 4)
            pv["tail_2k_mean_accept"] = round(float(t_vr.mean().item()), 4)
        per_view[v] = pv

    out = {
        "mean_accept": round(float(runs.mean().item()), 4),
        "verified_045": round(ver_045, 4),
        "proposed_045": round(prop_045, 4),
        "acc": acc,
        "reach": reach,
        "vocab_coverage": round(in_vocab / max(total_toks, 1), 5),
        "per_view": per_view,
        "gated": gated,
    }
    if tail_start is not None:
        if tail_runs:
            tr = torch.cat(tail_runs)
            tc = torch.cat(tail_confs)
            th = torch.cat(tail_hits)
            tp = (tc >= confidence).int().cumprod(1)
            out["tail_2k_ver_045"] = round(float((tp * th).sum(1).float().mean().item()), 4)
            out["tail_2k_mean_accept"] = round(float(tr.mean().item()), 4)
            out["tail_2k_tokens"] = int(tr.numel())
        else:
            out["tail_2k_ver_045"] = 0.0
            out["tail_2k_mean_accept"] = 0.0
            out["tail_2k_tokens"] = 0
    return out


def export_v5_safetensors(draft: EagleLabHead, out_path: pathlib.Path, extra_meta: dict[str, str]):
    """Export FP32 safetensors (`v1` or `v2` schema) and prepack W4G32-Asym when `1L, vis_mode=none`."""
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
        "draft_window": str(draft.draft_window),
        "image": "false" if draft.vis_mode == "none" else "pooled",
        "trainable_params": str(n_params),
        "est_w4_mb": f"{w4_bytes_est / (1024 * 1024):.2f}",
    }
    if not is_v1:
        meta["n_feat_layers"] = str(len(draft.feature_layers))
    sink_tokens = int(getattr(draft, "draft_sink_tokens", 0))
    if sink_tokens > 0:
        meta["draft_sink_tokens"] = str(sink_tokens)
    meta.update(extra_meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial")
    save_file(tensors, str(tmp), metadata=meta)
    tmp.replace(out_path)

    if draft.num_layers == 1 and draft.vis_mode == "none":
        w4_path = out_path.with_name(f"{out_path.stem}-w4{out_path.suffix}")
        pack_draft_head.pack(out_path, w4_path)


def build_validation_caches(
    val_base,
    long_val_records,
    max_total,
    max_gen,
    student,
    mod,
    config,
    tokenizer,
    feature_layers,
    vocab_ids_gpu,
    output_weight,
    device,
    need_img_feats,
):
    caches = []
    for records, views, total, gen, on_cpu in (
        (val_base, VAL_VIEWS, max_total, max_gen, False),
        (long_val_records, LONG_VAL_VIEWS, max(max_total, 14336), max(max_gen, 6144), True),
    ):
        expanded = [dict(r, view=view) for r in records for view in views]
        ds = AdaptiveDraftDataset(expanded, mod, config, tokenizer, total, gen)
        cache = []
        for i in range(len(ds)):
            it = ds[i]
            if it is None:
                continue
            tf, imf, y_orig, s_arg, _ = extract_student_features_sparse(
                student,
                mod,
                it,
                feature_layers,
                vocab_ids_gpu,
                output_weight,
                device,
                need_probs=False,
                need_img_feats=need_img_feats,
            )
            if on_cpu:
                tf = tf.cpu()
                imf = imf.cpu() if imf is not None else None
                y_orig = y_orig.cpu()
                s_arg = s_arg.cpu()
            cache.append((it["view"], tf, imf, y_orig, s_arg))
        caches.append(cache)
    return caches[0], caches[1]


def evaluate_training_step(
    draft, val_cache, long_val_cache, steps, device, run, step, *,
    blend_tail=False, best_so_far=None,
):
    metrics = evaluate_eagle(draft, val_cache, steps, device)
    selection = metrics["verified_045"]
    long_tag = ""
    if long_val_cache:
        long = evaluate_eagle(draft, long_val_cache, steps, device, tail_start=2048)
        metrics.update(
            long_ver_045=long["verified_045"],
            long_mean_accept=long["mean_accept"],
            tail_2k_ver_045=long["tail_2k_ver_045"],
            tail_2k_mean_accept=long["tail_2k_mean_accept"],
            tail_2k_tokens=long["tail_2k_tokens"],
            long_val=long,
        )
        long_tag = (
            f" || LONG long_ver@0.45={long['verified_045']:.4f} "
            f"tail_2k_ver@0.45={long['tail_2k_ver_045']:.4f} "
            f"long_mean={long['mean_accept']:.4f} tail_2k_mean={long['tail_2k_mean_accept']:.4f}"
        )
        if blend_tail:
            metrics["long_vocab_coverage"] = long["vocab_coverage"]
            selection = 0.5 * selection + 0.5 * long["tail_2k_ver_045"]
    if blend_tail:
        metrics["selection_score"] = round(selection, 5)
    best_tag = f" (best={best_so_far:.4f})" if best_so_far is not None else ""
    selection_tag = f" sel={selection:.4f}" if blend_tail else ""
    print(
        f"[step {step:4d}] VAL ver@0.45={metrics['verified_045']:.4f}{selection_tag}{best_tag} "
        f"mean_acc={metrics['mean_accept']:.4f} acc={metrics['acc']} views={metrics['per_view']}{long_tag}",
        flush=True,
    )
    with (run / "metrics.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps({"step": step, **metrics}) + "\n")
    return metrics, selection


def step_metadata(meta_base, step, metrics):
    out_meta = {
        **meta_base,
        "step": str(step),
        "verified_045": f"{metrics['verified_045']:.4f}",
        "mean_accept": f"{metrics['mean_accept']:.4f}",
    }
    if "selection_score" in metrics:
        out_meta["selection_score"] = f"{metrics['selection_score']:.5f}"
    if "long_ver_045" in metrics:
        out_meta["long_ver_045"] = f"{metrics['long_ver_045']:.4f}"
        out_meta["tail_2k_ver_045"] = f"{metrics['tail_2k_ver_045']:.4f}"
    return out_meta


def evaluate_and_save(draft, val_cache, long_val_cache, steps, device, run, step, meta_base, best_sel, *, blend_tail=False):
    metrics, selection = evaluate_training_step(
        draft, val_cache, long_val_cache, steps, device, run, step,
        blend_tail=blend_tail, best_so_far=best_sel,
    )
    metadata = step_metadata(meta_base, step, metrics)
    export_v5_safetensors(draft, run / "last-draft-head.safetensors", metadata)
    if selection > best_sel:
        export_v5_safetensors(draft, run / "best-draft-head.safetensors", metadata)
        print(f"[step {step:4d}] -> saved NEW BEST ({selection:.4f})", flush=True)
        return selection
    return best_sel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--master", type=pathlib.Path, default=None, help="Optional FP32 master student checkpoint for img_projector, norm, and sinks")
    p.add_argument("--overlay", type=pathlib.Path, required=True, help="Bit-exact W4/W8 target overlay safetensors")
    p.add_argument("--init-safetensors", type=pathlib.Path, required=True, help="Warm-start draft-head.safetensors")
    p.add_argument("--index", type=pathlib.Path, required=True, help="JSONL training index")
    p.add_argument("--long-val-json", type=pathlib.Path, default=None, help="Optional long-context validation JSON/JSONL (evaluated at 1536 and 1280-safe)")
    p.add_argument("--exclude-json", type=pathlib.Path, default=None, help="Optional JSON/JSONL of page IDs to exclude from training")
    p.add_argument("--longctx-upsample", action="store_true", help="Use V5.1 long-context sampling weights (3.5x >2k, 8x >3k, 16x >4k)")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--layers", type=str, default="2,11,19", help="Target feature layers (e.g. '2,11,19' or '2,11,19,21')")
    p.add_argument("--num-layers", type=int, default=1, help="Number of stacked EAGLE-3 decoder blocks")
    p.add_argument("--vis-mode", choices=["none", "prefix", "xattn"], default="none")
    p.add_argument("--vis-tokens", type=int, default=128)
    p.add_argument("--max-pages", type=int, default=12000)
    p.add_argument("--max-gen-tokens", type=int, default=2048)
    p.add_argument("--max-total-tokens", type=int, default=10240)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--step-decay", type=float, default=0.85)
    p.add_argument("--window", type=int, default=384)
    p.add_argument("--draft-window", type=int, default=0, help="Sliding window over verified base KV positions (0 = unlimited)")
    p.add_argument("--windows-per-page", type=int, default=3)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3.5e-5)
    p.add_argument("--new-lr-mult", type=float, default=1.0, help="LR multiplier for newly initialized layers")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--self-feed-prob", type=float, default=0.25, help="Probability of self-feeding drafter predictions at steps >= 2")
    p.add_argument("--suppress-weight", type=float, default=0.05, help="Confidence suppression weight on mismatched self-feed branches")
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261155)
    p.add_argument("--require-gpu-substr", type=str, default=None, help="Optional required substring in active CUDA device name")
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    if args.require_gpu_substr and args.require_gpu_substr not in dev_name:
        raise RuntimeError(f"Active CUDA device {dev_name!r} does not match --require-gpu-substr={args.require_gpu_substr!r}")
    print(f"[eagle-v5] active CUDA device: {dev_name}", flush=True)
    torch.set_float32_matmul_precision("highest")
    torch._inductor.config.triton.cudagraphs = False

    feature_layers = tuple(int(x) for x in args.layers.split(",") if x.strip())
    need_img_feats = args.vis_mode != "none"

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    mod, config, student = load_frozen_student_overlay(args.model_dir, args.overlay, device, master_path=args.master)

    with safe_open(str(args.init_safetensors), framework="pt") as f:
        init_state = {k: f.get_tensor(k) for k in f.keys()}
        source_layers = tuple(int(x) for x in (f.metadata() or {}).get("layers", "").split(",") if x.strip())
    vocab_ids_gpu = init_state["vocab_ids"].long().to(device)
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
        draft_window=args.draft_window,
    ).to(device)
    draft.warm_start_from_v1(init_state, target_layers=student.model.layers, source_layers=source_layers)
    del init_state

    n_trainable = sum(p.numel() for p in draft.parameters() if p.requires_grad)
    w4_mb = sum(
        (p.numel() * 0.5625) if (p.ndim == 2 and p.shape[1] % 32 == 0) else (p.numel() * 4)
        for p in draft.parameters()
        if p.requires_grad
    ) / (1024 * 1024)
    print(
        f"[eagle-v5] run={args.run} layers={feature_layers} num_layers={args.num_layers} "
        f"vis={args.vis_mode}({args.vis_tokens}) params={n_trainable/1e6:.2f}M est_w4={w4_mb:.2f}MB "
        f"steps={args.steps} decay={args.step_decay} lr={args.lr} self_feed={args.self_feed_prob} "
        f"draft_window={args.draft_window}",
        flush=True,
    )

    exclude_ids: set[str] = set()
    if args.exclude_json is not None:
        exclude_ids.update(str(r["id"]) for r in v51.load_long_val_records(args.exclude_json))
    long_val_records: list[dict] = []
    if args.long_val_json is not None:
        long_val_records = v51.load_long_val_records(args.long_val_json)
        exclude_ids.update(str(r["id"]) for r in long_val_records)

    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    train_pool, val_base = paired_split(records, args.val_pages, seed=20261135)
    seen_ids: set[str] = set()
    excluded_seen: set[str] = set()
    train_records = []
    for r in train_pool:
        rid = str(r["id"])
        if rid in exclude_ids:
            excluded_seen.add(rid)
            continue
        if rid not in seen_ids:
            seen_ids.add(rid)
            train_records.append(r)

    num_mask = v4.build_numeric_vocab_mask(tokenizer, config.vocab_size, device)
    if args.longctx_upsample:
        sample_weights, w_stats = v51.build_v51_sampling_weights(
            train_records, num_mask, config.vocab_size
        )
        num_boosted = w_stats["num_boosted"]
        stress_boosted = w_stats["stress_boosted"]
        upsample_str = (
            f", >2048={w_stats['cnt_gt_2048']}[{100*w_stats['share_gt_2048']:.1f}%]"
            f", >3072={w_stats['cnt_gt_3072']}[{100*w_stats['share_gt_3072']:.1f}%]"
            f", >4096={w_stats['cnt_gt_4096']}[{100*w_stats['share_gt_4096']:.1f}%]"
        )
    else:
        sample_weights, num_boosted, stress_boosted = v5.build_v5_sampling_weights(
            train_records, num_mask, config.vocab_size
        )
        upsample_str = ""
    n_epoch_pages = args.max_pages if args.max_pages > 0 else len(train_records)

    val_cache, long_val_cache = build_validation_caches(
        val_base, long_val_records, args.max_total_tokens, args.max_gen_tokens,
        student, mod, config, tokenizer, feature_layers, vocab_ids_gpu,
        output_weight, device, need_img_feats,
    )

    torch.cuda.empty_cache()
    print(
        f"[eagle-v5] train_pool={len(train_records)} excluded={len(excluded_seen)} sample_pages={n_epoch_pages} "
        f"(num>=0.12 2.0x: {num_boosted}, stress 1.8x: {stress_boosted}{upsample_str}) "
        f"| val_views={len(val_cache)} | long_val_views={len(long_val_cache)}",
        flush=True,
    )

    meta_base = {
        "target_overlay": args.overlay.name,
        "steps_trained": str(args.steps),
        "step_decay": str(args.step_decay),
        "kl_weight": str(args.kl_weight),
        "self_feed_prob": str(args.self_feed_prob),
        "draft_qat": "true",
    }
    if args.master is not None:
        meta_base["target_master"] = args.master.name



    m0, best_sel = evaluate_training_step(
        draft, val_cache, long_val_cache, args.steps, device, args.run, 0,
    )
    if args.eval_only:
        (args.run / "summary.json").write_text(json.dumps(m0, indent=2), encoding="utf8")
        return

    export_v5_safetensors(
        draft,
        args.run / "best-draft-head.safetensors",
        step_metadata(meta_base, 0, m0),
    )

    qat = EagleDraftQAT(draft)
    new_params, base_params = [], []
    for name, param in draft.named_parameters():
        if not param.requires_grad:
            continue
        is_new = (
            name.startswith("vis_kv.")
            or ".q2." in name
            or ".o2." in name
            or (name.startswith("blocks.") and not name.startswith("blocks.0."))
            or (name == "fc.weight" and len(feature_layers) > 3)
        )
        (new_params if is_new else base_params).append(param)
    trainable = base_params + new_params
    param_groups = [{"params": base_params, "lr": args.lr}]
    if new_params:
        param_groups.append({"params": new_params, "lr": args.lr * args.new_lr_mult})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    total_steps = math.ceil(n_epoch_pages / args.accum)
    wu = max(args.warmup, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / wu) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s / max(total_steps, 1), 1.0)))),
    )

    train_ds = AdaptiveDraftDataset(train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens)
    sampler = WeightedRandomSampler(sample_weights, num_samples=n_epoch_pages, replacement=True)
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
    weights = torch.tensor([args.step_decay**j for j in range(args.steps)], device=device)
    step = 0
    seen = 0
    acc_loss = 0.0
    self_feed_win = 0
    total_win = 0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)


    for item in loader:
        if item is None:
            continue
        text_feats, img_feats, y_orig, s_arg, s_probs = extract_student_features_sparse(
            student,
            mod,
            item,
            feature_layers,
            vocab_ids_gpu,
            output_weight,
            device,
            need_probs=(args.kl_weight > 0.0),
            need_img_feats=need_img_feats,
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
            use_self_feed = args.self_feed_prob > 0.0 and random.random() < args.self_feed_prob
            self_feed_win += int(use_self_feed)
            total_win += 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = qat.quantized_forward(
                    text_feats,
                    in_tokens,
                    tg_tokens,
                    img_feats,
                    start,
                    width,
                    args.steps,
                    self_feed=use_self_feed,
                )
                loss = compute_v5_loss(
                    logits,
                    draft.vocab_ids,
                    tg_tokens,
                    t2d,
                    s_probs,
                    window,
                    n,
                    weights,
                    kl_weight=args.kl_weight,
                    self_feed=use_self_feed,
                    suppress_weight=args.suppress_weight,
                ) / n_win
            (loss / args.accum).backward()
            acc_loss += float(loss.detach().item())

        seen += 1
        if seen % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                dt = time.time() - t0
                denom = args.accum * (args.log_every if step > 1 else 1)
                sf_pct = 100.0 * self_feed_win / max(total_win, 1)
                print(
                    f"[step {step:4d}/{total_steps}] pages={seen} lr={sched.get_last_lr()[0]:.2e} "
                    f"loss={acc_loss / denom:.4f} sf={sf_pct:.1f}% {seen / max(dt, 1e-6):.2f} pages/s",
                    flush=True,
                )
                acc_loss = 0.0
                self_feed_win = 0
                total_win = 0
            if step % args.eval_every == 0 or step == total_steps:
                best_sel = evaluate_and_save(
                    draft, val_cache, long_val_cache, args.steps, device, args.run,
                    step, meta_base, best_sel,
                )

    if seen % args.accum != 0:
        for param in trainable:
            if param.grad is not None:
                param.grad.mul_(args.accum / (seen % args.accum))
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        best_sel = evaluate_and_save(
            draft, val_cache, long_val_cache, args.steps, device, args.run,
            step, meta_base, best_sel,
        )
    elif step > 0 and step % args.eval_every != 0 and step != total_steps:
        best_sel = evaluate_and_save(
            draft, val_cache, long_val_cache, args.steps, device, args.run,
            step, meta_base, best_sel,
        )


if __name__ == "__main__":
    main()
