#!/usr/bin/env python3
"""V3-Sparse Mode-Seeking QAT Trainer (Bet 2 + Bet 3A) for Falcon-OCR on RTX 5090.

Key upgrades over V2 / v3-1280-paired:
  1. Multi-view sparse + dense curriculum against the FULL UNQUANTIZED 1536px stock teacher:
       - 25% uncropped 1536px anchor (locks full-res geometry & dense tables)
       - 25% 1280 + 24px crop (dense)
       - 25% 1280 + 24px crop + --prune-patches safe   (delta=24, halo=1, stride=4; ~25% fewer patches)
       - 25% 1280 + 24px crop + --prune-patches aggr   (delta=24, halo=0, stride=3; ~42% fewer patches)
     All sparse views preserve exact original 2D spatial RoPE [h, w] coordinates matching Rust
     `src/preprocess/mod.rs::blank_patch_keep_mask` bit-for-bit!
  2. Mode-seeking greedy-aligned distillation loss (prevents forward-KL tail smoothing & loops):
       loss = 0.50 * FKL(p_T || p_S) + 0.30 * RKL(p_S || p_T) + 0.20 * CE(s_logits, argmax_T)
              + 0.05 * FeatureMSE(layers 2, 11, 19, 21)
  3. Preserves long transcripts up to 3,072 tokens (no 1,536-token truncation) and saves every
     eval-step overlay (`step_XXXX_w4_mixed.safetensors`) so checkpoint selection can use LIVE
     native Rust greedy OCR CER + repetition count on the held-out internal dev pages!
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import einops as E
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
from research.qat.crop_views import paired_split, student_image  # noqa: E402

FEAT_LAYERS = (2, 11, 19, 21)
VIEWS = ("1536", "1280-crop", "1280-crop-safe", "1280-crop-aggr")
VIEW_PROBS = (0.30, 0.20, 0.25, 0.25)


def dilate_mask_2d(mask: np.ndarray, halo: int) -> np.ndarray:
    if halo <= 0:
        return mask
    h, w = mask.shape
    out = mask.copy()
    for dy in range(-halo, halo + 1):
        for dx in range(-halo, halo + 1):
            if dy == 0 and dx == 0:
                continue
            out[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)] |= mask[
                max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)
            ]
    return out


def compute_keep_patch_mask_from_pv(pv: torch.Tensor, pm: torch.Tensor, mode: str) -> np.ndarray | None:
    """Bit-exact Python match to Rust `src/preprocess/mod.rs::blank_patch_keep_mask`."""
    if mode not in ("safe", "aggr", "aggressive"):
        return None
    pm_2d = pm[0, 0].bool().numpy()
    ys = np.flatnonzero(pm_2d.any(axis=1))
    xs = np.flatnonzero(pm_2d.any(axis=0))
    if ys.size == 0 or xs.size == 0:
        return None
    H_v = int(ys[-1] + 1)
    W_v = int(xs[-1] + 1)
    gh, gw = H_v // 16, W_v // 16
    if gh == 0 or gw == 0:
        return None
    # Round normalized [-1, 1] floats back to exact [0, 255] integers before BT.601 luma
    # (`np.rint` prevents float32 round-trip values like 254.99998 from truncating to 254).
    rgb = np.rint((pv[0, 0, :H_v, :W_v].float().numpy() * 0.5 + 0.5) * 255.0).clip(0.0, 255.0).astype(np.uint32)
    luma = (
        (rgb[..., 0] * 19595
         + rgb[..., 1] * 38470
         + rgb[..., 2] * 7471
         + 0x8000) >> 16
    ).astype(np.int16)
    # Exact 256-bin integer histogram cumulative rank matching Rust `blank_patch_keep_mask`.
    hist = np.bincount(luma.ravel(), minlength=256)
    rank = (H_v * W_v * 9) // 10
    bg = int(np.flatnonzero(np.cumsum(hist) > rank)[0])
    if bg < 160:
        return None
    patches = luma[: gh * 16, : gw * 16].reshape(gh, 16, gw, 16).transpose(0, 2, 1, 3)
    min_v = patches.min(axis=(2, 3))
    max_v = patches.max(axis=(2, 3))
    ink = (min_v <= bg - 24) | ((max_v - min_v) >= 24)
    halo, stride = (1, 4) if mode == "safe" else (0, 3)
    keep = dilate_mask_2d(ink, halo)
    if stride > 0:
        keep[::stride, ::stride] = True
    kept = int(keep.sum())
    n_tot = gh * gw
    if kept == 0 or kept == n_tot:
        return None
    return keep.reshape(-1)


def _has_box2_step(grid: np.ndarray, limit: int) -> np.ndarray:
    """Vectorized check over `(gh, gw, 15, 15)` for `dx/dy in {1, 2}` > `limit`."""
    bad = np.zeros(grid.shape[:2], dtype=bool)
    bad |= (np.abs(grid[:, :, :, 1:] - grid[:, :, :, :-1]) > limit).any(axis=(2, 3))
    bad |= (np.abs(grid[:, :, 1:, :] - grid[:, :, :-1, :]) > limit).any(axis=(2, 3))
    bad |= (np.abs(grid[:, :, :, 2:] - grid[:, :, :, :-2]) > limit).any(axis=(2, 3))
    bad |= (np.abs(grid[:, :, 2:, :] - grid[:, :, :-2, :]) > limit).any(axis=(2, 3))
    return bad


def compute_keep_patch_mask_scansafe_from_pv(pv: torch.Tensor, pm: torch.Tensor) -> np.ndarray | None:
    """Bit-exact Python match to Rust `src/preprocess/mod.rs::BlankPatchPrune::ScanSafe`."""
    pm_2d = pm[0, 0].bool().numpy()
    ys = np.flatnonzero(pm_2d.any(axis=1))
    xs = np.flatnonzero(pm_2d.any(axis=0))
    if ys.size == 0 or xs.size == 0:
        return None
    h_v = int(ys[-1] + 1)
    w_v = int(xs[-1] + 1)
    gh, gw = h_v // 16, w_v // 16
    if gh == 0 or gw == 0:
        return None

    rgb = np.rint((pv[0, 0, :h_v, :w_v].float().numpy() * 0.5 + 0.5) * 255.0).clip(0.0, 255.0).astype(np.int32)
    luma = ((rgb[..., 0] * 19595 + rgb[..., 1] * 38470 + rgb[..., 2] * 7471 + 0x8000) >> 16).astype(np.int32)

    hist = np.bincount(luma.ravel(), minlength=256)
    rank_50 = (h_v * w_v) // 2
    p50 = int(np.flatnonzero(np.cumsum(hist) > rank_50)[0])
    if p50 < 85:
        return None

    # 3x3 impulse despeckle matching `is_scan_safe_ink_patch`
    nbr_sum = np.zeros((h_v, w_v), dtype=np.int32)
    nbr_cnt = np.zeros((h_v, w_v), dtype=np.int32)
    nbr_min = np.full((h_v, w_v), 255, dtype=np.int32)
    nbr_max = np.zeros((h_v, w_v), dtype=np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            y0, y1 = max(0, -dy), min(h_v, h_v - dy)
            x0, x1 = max(0, -dx), min(w_v, w_v - dx)
            dy0, dy1 = max(0, dy), min(h_v, h_v + dy)
            dx0, dx1 = max(0, dx), min(w_v, w_v + dx)
            sub = luma[y0:y1, x0:x1]
            nbr_sum[dy0:dy1, dx0:dx1] += sub
            nbr_cnt[dy0:dy1, dx0:dx1] += 1
            nbr_min[dy0:dy1, dx0:dx1] = np.minimum(nbr_min[dy0:dy1, dx0:dx1], sub)
            nbr_max[dy0:dy1, dx0:dx1] = np.maximum(nbr_max[dy0:dy1, dx0:dx1], sub)
    nbr_mean = (nbr_sum + (nbr_cnt >> 1)) // np.maximum(nbr_cnt, 1)
    replace = (nbr_cnt > 0) & ((nbr_max - nbr_min) <= 18) & (np.abs(luma - nbr_mean) > 18)
    clean = np.where(replace, nbr_mean, luma)

    clean_p = clean[: gh * 16, : gw * 16].reshape(gh, 16, gw, 16).transpose(0, 2, 1, 3)
    sorted_p = np.sort(clean_p.reshape(gh, gw, 256), axis=-1)
    p10 = sorted_p[..., 25]
    p90 = sorted_p[..., 230]
    ink = (p90 - p10) > 16

    sum2 = clean_p[:, :, :-1, :-1] + clean_p[:, :, :-1, 1:] + clean_p[:, :, 1:, :-1] + clean_p[:, :, 1:, 1:]
    ink |= _has_box2_step(sum2, 18 * 4)

    rg = (rgb[: gh * 16, : gw * 16, 0] - rgb[: gh * 16, : gw * 16, 1]).reshape(gh, 16, gw, 16).transpose(0, 2, 1, 3)
    bg = (rgb[: gh * 16, : gw * 16, 2] - rgb[: gh * 16, : gw * 16, 1]).reshape(gh, 16, gw, 16).transpose(0, 2, 1, 3)
    rg2 = rg[:, :, :-1, :-1] + rg[:, :, :-1, 1:] + rg[:, :, 1:, :-1] + rg[:, :, 1:, 1:]
    bg2 = bg[:, :, :-1, :-1] + bg[:, :, :-1, 1:] + bg[:, :, 1:, :-1] + bg[:, :, 1:, 1:]
    ink |= _has_box2_step(rg2, 96) | _has_box2_step(bg2, 96)

    keep = dilate_mask_2d(ink, 1)
    keep[::4, ::4] = True
    kept = int(keep.sum())
    if kept == 0 or kept == gh * gw:
        return None
    return keep.reshape(-1)


def extract_valid_patches(config, pv: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
    c = config
    patches = E.rearrange(
        pv,
        "n (t pt) (h ph) (w pw) c -> n (t h w) (pt ph pw c)",
        pt=c.temporal_patch_size, ph=c.spatial_patch_size, pw=c.spatial_patch_size,
    )
    patch_mask = E.rearrange(
        pm,
        "n (t pt) (h ph) (w pw) -> (n t h w) (pt ph pw)",
        pt=c.temporal_patch_size, ph=c.spatial_patch_size, pw=c.spatial_patch_size,
    ).any(dim=-1)
    return E.rearrange(patches, "n p c -> (n p) c")[patch_mask].contiguous()


def pack_sparse_view(config, batch: dict, extra_ids: list[int], prune_mode: str | None) -> dict:
    prompt_tokens = batch["tokens"]
    pos_t = batch["pos_t"]
    pos_hw = batch["pos_hw"]
    pv = batch["pixel_values"]
    pm = batch["pixel_mask"]
    valid_patches = extract_valid_patches(config, pv, pm)

    if prune_mode is not None:
        km = (
            compute_keep_patch_mask_scansafe_from_pv(pv, pm)
            if prune_mode == "scansafe"
            else compute_keep_patch_mask_from_pv(pv, pm, prune_mode)
        )
        if km is not None:
            km_t = torch.from_numpy(km)
            if km_t.numel() != valid_patches.shape[0]:
                raise ValueError(
                    f"keep_mask length ({km_t.numel()}) != valid_patches count ({valid_patches.shape[0]})"
                )
            valid_patches = valid_patches[km_t].contiguous()
            tok_1d = prompt_tokens[0]
            is_img = (tok_1d == config.img_id)
            if int(is_img.sum().item()) != km_t.numel():
                raise ValueError(
                    f"prompt img_id count ({int(is_img.sum().item())}) != keep_mask length ({km_t.numel()})"
                )
            keep_tok = torch.ones_like(is_img)
            img_idx = torch.nonzero(is_img, as_tuple=False).squeeze(-1)
            keep_tok[img_idx] = km_t
            prompt_tokens = prompt_tokens[:, keep_tok].contiguous()
            pos_t = pos_t[:, keep_tok].contiguous()
            pos_hw = pos_hw[:, keep_tok].contiguous()

    prompt_len = prompt_tokens.shape[1]
    extra_len = len(extra_ids)
    extra = torch.tensor([extra_ids], dtype=prompt_tokens.dtype)
    tokens_all = torch.cat([prompt_tokens, extra], dim=1)
    last_t = int(pos_t[0, -1])
    pos_t_all = torch.cat([pos_t, torch.arange(last_t + 1, last_t + 1 + extra_len, dtype=pos_t.dtype)[None]], dim=1)
    pos_hw_all = torch.cat([pos_hw, torch.full((1, extra_len, pos_hw.shape[2]), float("nan"), dtype=pos_hw.dtype)], dim=1)
    return {
        "tokens": tokens_all,
        "pos_t": pos_t_all,
        "pos_hw": pos_hw_all,
        "valid_patches": valid_patches,
        "prompt_len": prompt_len,
    }


def forward_sparse_hidden_and_feats(
    wrapper: v2.QATFalconV2,
    tokens: torch.Tensor,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    valid_patches: torch.Tensor,
    prompt_len: int,
    prefill_mask,
    decode_mask,
    full_mask,
    capture_layers: tuple[int, ...] = FEAT_LAYERS,
    *,
    ckpt_seq_threshold: int = 0,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Same compiled layers as QATFalconV2, taking pre-filtered `valid_patches` (N_kept, 768) directly."""
    m = wrapper.model
    c = m.config
    h = m.tok_embeddings(tokens).to(torch.bfloat16)
    valid_feats = F.linear(valid_patches.to(torch.bfloat16), m.img_projector.weight.to(torch.bfloat16))
    img_mask_h = E.repeat(tokens == c.img_id, "b s -> b s d", d=h.size(-1))
    h = torch.masked_scatter(h, img_mask_h, valid_feats)

    use_ckpt = (
        not wrapper.is_teacher
        and torch.is_grad_enabled()
        and ckpt_seq_threshold > 0
        and tokens.shape[1] >= ckpt_seq_threshold
    )
    feats: dict[int, torch.Tensor] = {}
    for i in range(c.n_layers):
        layer = m.layers[str(i)]
        a, f = layer.attention, layer.feed_forward
        if wrapper.is_teacher:
            h = tq._compiled_teacher_layer(
                h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight, cos_all, sin_all, full_mask
            )
        else:
            kv_mode = 2 if i in wrapper.kv_q8_layers else 1
            w_mode = wrapper.weight_modes[i]
            args = (
                h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight,
                cos_all, sin_all, prompt_len, prefill_mask, decode_mask,
                wrapper.rot_mats_t, wrapper.rot_mats, w_mode, kv_mode,
            )
            if use_ckpt:
                h = checkpoint(tq._compiled_student_layer_split, *args, use_reentrant=False)
            else:
                h = tq._compiled_student_layer_split(*args)
        if i in capture_layers:
            feats[i] = h

    h_out = F.rms_norm(h, (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)
    return h_out, feats


def mode_seeking_loss(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    s_hidden: torch.Tensor,
    t_hidden: torch.Tensor,
    num_mask: torch.Tensor | None = None,
    *,
    bf16_student_head: bool = False,
    digit_boost: float = 1.0,
    stop_ids: tuple[int, ...] = (),
    stop_boost: float = 1.0,
    final_stop_boost: float = 1.0,
    term_mask: torch.Tensor | None = None,
    tail_term_boost: float = 1.0,
    premature_stop_w: float = 0.0,
    dec_prefix: torch.Tensor | None = None,
    cycle_periods: tuple[int, ...] = (),
    fkl_w: float = 0.50,
    rkl_w: float = 0.30,
    hard_ce_w: float = 0.20,
    unlikelihood_w: float = 0.0,
    chunk: int = 128,
) -> tuple[torch.Tensor, float, float, float, int, int, int, int]:
    n = s_hidden.shape[0]
    t_w_out = getattr(teacher, "fp32_output_weight", None)
    if t_w_out is None:
        fallback_model = student.model if num_mask is None else teacher.model
        t_w_out = fallback_model.output.weight
    t_w_out = t_w_out.float()
    s_w_out = t_w_out
    if bf16_student_head:
        s_w_out = getattr(student, "bf16_output_weight", None)
        if s_w_out is None:
            s_w_out = t_w_out.bfloat16().float()

    stop_ids = tuple(token for token in stop_ids if token >= 0)
    use_prem_stop = premature_stop_w > 0.0 and bool(stop_ids)
    use_ul = bool(cycle_periods) and unlikelihood_w > 0.0 and dec_prefix is not None and dec_prefix.numel() >= 2
    total_loss = None
    total_ul = None
    total_prem_ul = None
    weight_sum = 0.0
    fkl_sum = 0.0
    flips = 0
    num_flips = 0
    num_toks = 0

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sh = s_hidden[s:e]
        th = t_hidden[s:e]
        idx = torch.arange(s, e, device=s_hidden.device)
        with torch.no_grad():
            t_lg = F.linear(th.float(), t_w_out).float()
            t_logp = F.log_softmax(t_lg, dim=-1)
            t_p = t_logp.exp()
            t_arg = t_lg.argmax(dim=-1)
            is_num = num_mask[t_arg] if num_mask is not None else torch.zeros_like(t_arg, dtype=torch.bool)
            tok_w = torch.where(is_num, digit_boost, 1.0)
            is_stop = torch.zeros_like(t_arg, dtype=torch.bool)
            for token in stop_ids:
                is_stop |= t_arg == token
            if stop_boost > 1.0:
                tok_w = torch.where(is_stop, torch.clamp(tok_w, min=stop_boost), tok_w)
            if final_stop_boost > 1.0:
                is_final_stop = (idx == n - 1) & is_stop
                tok_w = torch.where(is_final_stop, torch.clamp(tok_w, min=final_stop_boost), tok_w)
            if term_mask is not None and tail_term_boost > 1.0:
                is_tail_term = (idx >= 2048) & term_mask[t_arg]
                tok_w = torch.where(is_tail_term, torch.clamp(tok_w, min=tail_term_boost), tok_w)
            non_stop = ~is_stop

        s_lg = F.linear(sh.float(), s_w_out).float()
        s_logp = F.log_softmax(s_lg, dim=-1)
        s_p = s_logp.exp()

        fkl_tok = (t_p * (t_logp - s_logp)).sum(dim=-1)
        rkl_tok = (s_p * (s_logp - t_logp)).sum(dim=-1)
        hce_tok = F.cross_entropy(s_lg, t_arg, reduction="none")

        comb = (fkl_w * fkl_tok + rkl_w * rkl_tok + hard_ce_w * hce_tok) * tok_w
        chunk_sum = comb.sum()
        total_loss = chunk_sum if total_loss is None else total_loss + chunk_sum
        weight_sum += float(tok_w.sum().item())

        if use_prem_stop and non_stop.any():
            stop_p = torch.zeros_like(s_p[:, 0])
            for token in stop_ids:
                stop_p = stop_p + s_p[:, token]
            prem_chunk = ((-torch.log(1.0 - stop_p.clamp(max=0.99))) * non_stop.float()).sum()
            total_prem_ul = prem_chunk if total_prem_ul is None else total_prem_ul + prem_chunk

        if use_ul:
            with torch.no_grad():
                cand_toks = []
                cand_valid = []
                max_pref = dec_prefix.numel() - 1
                for p in cycle_periods:
                    valid_t = idx >= (2 * p)
                    is_cyc = valid_t.clone()
                    for r in range(p):
                        a_idx = (idx - p + r).clamp(min=0, max=max_pref)
                        b_idx = (idx - 2 * p + r).clamp(min=0, max=max_pref)
                        is_cyc &= dec_prefix[a_idx] == dec_prefix[b_idx]
                    tok_1p = dec_prefix[(idx - p).clamp(min=0, max=max_pref)]
                    is_cyc &= t_arg != tok_1p
                    cand_toks.append(tok_1p)
                    cand_valid.append(is_cyc)
                ct = torch.stack(cand_toks, dim=-1)
                cv = torch.stack(cand_valid, dim=-1)
                for k in range(1, len(cycle_periods)):
                    dup = (cv[:, :k] & (ct[:, :k] == ct[:, k : k + 1])).any(dim=1)
                    cv[:, k] &= ~dup
            if cv.any():
                bad_p = s_p.gather(-1, ct).clamp(max=0.999)
                ul_chunk = ((-torch.log(1.0 - bad_p)) * cv.float()).sum()
                total_ul = ul_chunk if total_ul is None else total_ul + ul_chunk

        with torch.no_grad():
            fkl_sum += float(fkl_tok.sum().item())
            diff = s_lg.argmax(dim=-1) != t_arg
            flips += int(diff.sum().item())
            num_flips += int((diff & is_num).sum().item())
            num_toks += int(is_num.sum().item())

    distill_loss = total_loss / max(weight_sum, 1.0)
    if total_ul is not None:
        ul_loss = total_ul / max(n, 1)
        distill_loss = distill_loss + unlikelihood_w * ul_loss
        ul_val = float(ul_loss.detach().item())
    else:
        ul_val = 0.0
    if total_prem_ul is not None:
        prem_loss = total_prem_ul / max(n, 1)
        distill_loss = distill_loss + premature_stop_w * prem_loss
        prem_val = float(prem_loss.detach().item())
    else:
        prem_val = 0.0
    return distill_loss, fkl_sum, ul_val, prem_val, flips, n, num_flips, num_toks


class SparseMultiViewDataset(Dataset):
    views = VIEWS
    view_probs = VIEW_PROBS
    view_specs = {
        "1280-crop": (1280, True, None),
        "1280-crop-safe": (1280, True, "safe"),
        "1280-crop-aggr": (1280, True, "aggr"),
    }
    force_rgb = True
    student_min_dimension = 64
    build_student_image = staticmethod(student_image)
    augment_image = staticmethod(v2.maybe_augment_camera)

    def __init__(
        self,
        records: list[dict],
        mod,
        config,
        tokenizer,
        max_total_tokens: int,
        max_gen_tokens: int,
        fixed_view: str | None = None,
        aug_prob: float = 0.0,
    ):
        self.records = records
        self.mod = mod
        self.config = config
        self.tokenizer = tokenizer
        self.max_total_tokens = max_total_tokens
        self.max_gen_tokens = max_gen_tokens
        self.fixed_view = fixed_view
        self.aug_prob = aug_prob

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        try:
            image = Image.open(r["path"])
            image.load()
            if self.force_rgb or self.aug_prob > 0.0:
                image = image.convert("RGB")
            if self.aug_prob > 0.0:
                image = self.augment_image(image, self.aug_prob)
            # Teacher ALWAYS sees full uncropped 1536px!
            t_batch = self.mod.process_batch(
                self.tokenizer, self.config, [(image, tq.PROMPT)],
                max_length=self.config.max_seq_len, min_dimension=64, max_dimension=1536,
            )
        except Exception:
            return None

        t_pl = t_batch["tokens"].shape[1]
        max_gen = min(self.max_gen_tokens, self.max_total_tokens - t_pl)
        if max_gen < 8:
            return None
        y = r["token_ids"][:max_gen]
        extra_ids = list(y[:-1])
        if len(extra_ids) < 256:
            extra_ids.extend([0] * (256 - len(extra_ids)))

        t_view = pack_sparse_view(self.config, t_batch, extra_ids, prune_mode=None)
        view_name = self.fixed_view if self.fixed_view is not None else random.choices(self.views, weights=self.view_probs, k=1)[0]

        if view_name == "1536":
            same_view = True
            s_view = None
        else:
            same_view = False
            dim, crop_first, prune_mode = self.view_specs[view_name]
            try:
                img_s = self.build_student_image(self.mod, image, dim, crop_first)
                s_batch = self.mod.process_batch(
                    self.tokenizer, self.config, [(img_s, tq.PROMPT)],
                    max_length=self.config.max_seq_len,
                    min_dimension=self.student_min_dimension,
                    max_dimension=max(dim, *img_s.size),
                )
                s_view = pack_sparse_view(self.config, s_batch, extra_ids, prune_mode=prune_mode)
            except Exception:
                return None

        return {
            "id": r["id"],
            "view_name": view_name,
            "t_view": t_view,
            "s_view": s_view,
            "same_view": same_view,
            "n_y": len(y),
        }


def paired_validation_hidden(student, teacher, mod, item, img_cls_id, img_end_id, device):
    tv = item["t_view"]
    t_tok = tv["tokens"].to(device)
    t_pt = tv["pos_t"].to(device)
    t_phw = tv["pos_hw"].to(device)
    t_vp = tv["valid_patches"].to(device)
    t_pl = tv["prompt_len"]
    n_y = item["n_y"]

    t_cos, t_sin = tq.precompute_rope_real(mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, t_pt, t_phw)
    t_fm = tq.make_full_mask(t_tok[0], img_cls_id, img_end_id, device)
    t_h, _ = forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, ())

    if item["same_view"] or item["s_view"] is None:
        s_tok, s_cos, s_sin, s_vp, s_pl, s_fm = t_tok, t_cos, t_sin, t_vp, t_pl, t_fm
    else:
        sv = item["s_view"]
        s_tok = sv["tokens"].to(device)
        s_pt = sv["pos_t"].to(device)
        s_phw = sv["pos_hw"].to(device)
        s_vp = sv["valid_patches"].to(device)
        s_pl = sv["prompt_len"]
        s_cos, s_sin = tq.precompute_rope_real(mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, s_pt, s_phw)
        s_fm = tq.make_full_mask(s_tok[0], img_cls_id, img_end_id, device)

    s_gl = s_tok.shape[1] - s_pl
    s_pm = tq.make_prefill_mask(s_tok[0, :s_pl], img_cls_id, img_end_id, device)
    s_dm = tq.make_decode_mask(s_pl, s_gl, device)
    s_h, _ = forward_sparse_hidden_and_feats(student, s_tok, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, ())

    t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]
    s_sel = s_h[0, s_pl - 1 : s_pl - 1 + n_y]
    return s_sel, t_sel


@torch.no_grad()
def eval_4views(student, teacher, mod, val_by_view: dict[str, list[dict]], img_cls_id: int, img_end_id: int, device: torch.device):
    student.eval()
    out = {}
    parts = []
    for vn in VIEWS:
        fkl_tot = 0.0
        flips = 0
        dec_flips = 0
        toks = 0
        dec_toks = 0
        for item in val_by_view[vn]:
            s_sel, t_sel = paired_validation_hidden(student, teacher, mod, item, img_cls_id, img_end_id, device)
            _, fkl_s, _, _, fl, n, _, _ = mode_seeking_loss(student, teacher, s_sel, t_sel)
            fkl_tot += fkl_s; flips += fl; toks += n
            if n > 1:
                _, _, _, _, dfl, dn, _, _ = mode_seeking_loss(student, teacher, s_sel[1:], t_sel[1:])
                dec_flips += dfl; dec_toks += dn
        kl_v = fkl_tot / max(toks, 1)
        df_v = 100.0 * dec_flips / max(dec_toks, 1)
        out[vn] = {"kl": kl_v, "dec_flip": df_v}
        parts.append(f"{vn}: kl={kl_v:.5f} df={df_v:.2f}%")
    student.train()
    mean_df = sum(out[vn]["dec_flip"] for vn in VIEWS) / len(VIEWS)
    mean_kl = sum(out[vn]["kl"] for vn in VIEWS) / len(VIEWS)
    return mean_df, mean_kl, out, " | ".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--init-from", type=pathlib.Path, required=True)
    p.add_argument("--index", type=pathlib.Path, required=True)
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--w8-layers", type=str, default="5,6,7,8")
    p.add_argument("--kv-q8-layers", type=str, default=None, help="Q8 KV layers (default: warm-start policy, otherwise none)")
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--fkl-w", type=float, default=0.50)
    p.add_argument("--rkl-w", type=float, default=0.30)
    p.add_argument("--hard-ce-w", type=float, default=0.20)
    p.add_argument("--feat-weight", type=float, default=0.05)
    p.add_argument("--aug-prob", type=float, default=0.08)
    p.add_argument("--max-total-tokens", type=int, default=12288)
    p.add_argument("--max-gen-tokens", type=int, default=3072)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261135)
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._inductor.config.triton.cudagraphs = False

    w8_layers = {int(x) for x in args.w8_layers.split(",") if x.strip()}
    print(
        f"[v3-sparse] run={args.run} w8={sorted(w8_layers)} lr={args.lr} warmup={args.warmup} "
        f"loss=({args.fkl_w} FKL + {args.rkl_w} RKL + {args.hard_ce_w} HCE + {args.feat_weight} Feat) "
        f"steps={args.max_steps} accum={args.accum}",
        flush=True,
    )

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)

    # Full unquantized stock BF16 teacher, retaining exact FP32 LM head weights for distillation
    # Recorded in every exported overlay (see `tq.overlay_provenance`).
    source_sha256 = tq.file_sha256(args.model_dir / "model.safetensors")
    source = load_file(str(args.model_dir / "model.safetensors"))
    fp32_output_weight = source["output.weight"].to(device=device, dtype=torch.float32)
    t_model = mod.FalconOCRForCausalLM(config)
    t_model.load_state_dict(source, strict=True, assign=True)
    for _, param in t_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.bfloat16)
        param.requires_grad_(False)
    t_model.freqs_cis_golden = source["freqs_cis_golden"].float().to(device)
    t_model._weights_fused = False
    t_model._ensure_device_buffers()
    t_model.eval()
    teacher = v2.QATFalconV2(t_model, mod, set(), set(), rot_mats, lsq=None, is_teacher=True).eval()
    teacher.fp32_output_weight = fp32_output_weight

    # FP32 master-weight student warm-started from V2
    from safetensors import safe_open
    with safe_open(str(args.init_from), framework="pt") as ckpt:
        init_meta = ckpt.metadata() or {}
    kv_q8_str = args.kv_q8_layers if args.kv_q8_layers is not None else init_meta.get("kv_q8_layers", "")
    kv_q8_layers = {int(x) for x in kv_q8_str.split(",") if x.strip()}
    s_src = load_file(str(args.init_from))
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(s_src, strict=True, assign=True)
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
    s_model.freqs_cis_golden = s_src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.train()

    # Freeze tok_embeddings, output, and img_projector (keep vision frontend stable!)
    trainable = []
    for name, param in s_model.named_parameters():
        if name.startswith(("tok_embeddings.", "output.", "img_projector.")):
            param.requires_grad_(False)
        else:
            trainable.append(param)
    student = v2.QATFalconV2(s_model, mod, w8_layers, kv_q8_layers, rot_mats, lsq=None, is_teacher=False).train()
    print(f"[v3-sparse] trainable body params: {sum(p.numel() for p in trainable):,}", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    scheduler = tq.cosine_scheduler(optimizer, args, floor=0.05)

    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    # Deterministic stratified split (separate from held-out eval sets!)
    train_paired, val_records = paired_split(records, args.val_pages, args.seed)
    # Deduplicate train_paired back to unique pages (we sample 4 views dynamically)
    train_records = [r for r in train_paired if not r.get("crop_view", False)]
    # Save internal dev page list for live native Rust greedy-OCR checkpoint selection!
    dev_manifest = args.run / "internal_dev_pages.json"
    dev_manifest.write_text(json.dumps([{"id": r["id"], "path": r["path"], "token_ids": r["token_ids"]} for r in val_records]), encoding="utf-8")
    print(f"[v3-sparse] train={len(train_records)} unique pages | internal_val={len(val_records)} pages", flush=True)

    val_by_view = {}
    for vn in VIEWS:
        vds = SparseMultiViewDataset(val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=vn, aug_prob=0.0)
        val_by_view[vn] = [x for i in range(len(vds)) if (x := vds[i]) is not None]

    metrics_path = args.run / "metrics.jsonl"
    meta = {"w8_layers": args.w8_layers, "mode": "v3-sparse-mode-seeking"}

    best_df, best_kl, v0_map, v0_str = eval_4views(student, teacher, mod, val_by_view, config.image_cls_token_id, config.img_end_id, device)
    print(f"[step     0] VAL {v0_str} || mean_df={best_df:.2f}% mean_kl={best_kl:.5f}", flush=True)
    with metrics_path.open("a") as f:
        f.write(json.dumps({"step": 0, "mean_df": best_df, "mean_kl": best_kl, "views": v0_map}) + "\n")

    sample_weights = v2.build_sampling_weights(train_records, english_focus=True)
    train_ds = SparseMultiViewDataset(
        train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=None, aug_prob=args.aug_prob
    )

    step = 0
    micro = 0
    acc_fkl = 0.0
    acc_feat = 0.0
    acc_flips = 0
    acc_toks = 0
    log_pages = 0
    t_log = time.time()
    optimizer.zero_grad(set_to_none=True)
    epoch = 0

    while step < args.max_steps:
        epoch += 1
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_records), replacement=True)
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
                continue
            tv = item["t_view"]
            t_tok = tv["tokens"].to(device, non_blocking=True)
            t_pt = tv["pos_t"].to(device, non_blocking=True)
            t_phw = tv["pos_hw"].to(device, non_blocking=True)
            t_vp = tv["valid_patches"].to(device, non_blocking=True)
            t_pl = tv["prompt_len"]
            n_y = item["n_y"]

            t_cos, t_sin = tq.precompute_rope_real(mod, t_model.freqs_cis, t_model.freqs_cis_golden, t_pt, t_phw)
            t_fm = tq.make_full_mask(t_tok[0], config.image_cls_token_id, config.img_end_id, device)

            same_view = item["same_view"] or item["s_view"] is None
            if same_view:
                s_tok, s_cos, s_sin, s_vp, s_pl, s_fm = t_tok, t_cos, t_sin, t_vp, t_pl, t_fm
            else:
                sv = item["s_view"]
                s_tok = sv["tokens"].to(device, non_blocking=True)
                s_pt = sv["pos_t"].to(device, non_blocking=True)
                s_phw = sv["pos_hw"].to(device, non_blocking=True)
                s_vp = sv["valid_patches"].to(device, non_blocking=True)
                s_pl = sv["prompt_len"]
                s_cos, s_sin = tq.precompute_rope_real(mod, t_model.freqs_cis, t_model.freqs_cis_golden, s_pt, s_phw)
                s_fm = tq.make_full_mask(s_tok[0], config.image_cls_token_id, config.img_end_id, device)

            s_gl = s_tok.shape[1] - s_pl
            s_pm = tq.make_prefill_mask(s_tok[0, :s_pl], config.image_cls_token_id, config.img_end_id, device)
            s_dm = tq.make_decode_mask(s_pl, s_gl, device)

            cap = FEAT_LAYERS if args.feat_weight > 0.0 else ()
            with torch.no_grad():
                t_h, t_feats = forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, cap)
            s_h, s_feats = forward_sparse_hidden_and_feats(student, s_tok, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, cap)

            t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]
            s_sel = s_h[0, s_pl - 1 : s_pl - 1 + n_y]
            distill_loss, fkl_s, _, _, fl, n, _, _ = mode_seeking_loss(
                student, teacher, s_sel, t_sel,
                fkl_w=args.fkl_w, rkl_w=args.rkl_w, hard_ce_w=args.hard_ce_w,
            )
            if args.feat_weight > 0.0:
                if same_view:
                    floss = v2.feature_mse_loss(s_feats, t_feats, 0, 0, t_pl - 1 + n_y)
                else:
                    floss = v2.feature_mse_loss(s_feats, t_feats, s_pl - 1, t_pl - 1, n_y)
                loss = distill_loss + args.feat_weight * floss
                acc_feat += float(floss.detach().item())
            else:
                loss = distill_loss
            (loss / args.accum).backward()

            acc_fkl += fkl_s
            acc_flips += fl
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
                    print(
                        f"[step {step:4d}/{args.max_steps}] ep={epoch} lr={lr:.2e} fkl={acc_fkl/max(acc_toks,1):.5f} "
                        f"feat={acc_feat/max(log_pages,1):.4f} flip={100*acc_flips/max(acc_toks,1):.2f}% "
                        f"gnorm={grad_norm:.2f} {pages_s:.2f} pages/s",
                        flush=True,
                    )
                    acc_fkl = 0.0; acc_feat = 0.0; acc_flips = 0; acc_toks = 0; log_pages = 0
                    t_log = time.time()

                if step % args.eval_every == 0 or step == args.max_steps:
                    mean_df, mean_kl, vmap, vstr = eval_4views(
                        student, teacher, mod, val_by_view, config.image_cls_token_id, config.img_end_id, device
                    )
                    print(f"[step {step:4d}] VAL {vstr} || mean_df={mean_df:.2f}% mean_kl={mean_kl:.5f}", flush=True)
                    with metrics_path.open("a") as f:
                        f.write(json.dumps({"step": step, "mean_df": mean_df, "mean_kl": mean_kl, "views": vmap}) + "\n")
                    # Save step-tagged overlay for live greedy-OCR checkpoint selection!
                    v2.save_mixed_overlay(student, args.run / f"step_{step:04d}_w4_mixed.safetensors", source_sha256)
                    v2.save_student_fp32(student, args.run / "last_model.safetensors", {**meta, "step": str(step)})
                    v2.save_mixed_overlay(student, args.run / "last_w4_mixed.safetensors", source_sha256)
                    if mean_df < best_df:
                        best_df = mean_df
                        v2.save_student_fp32(student, args.run / "best_model.safetensors", {**meta, "step": str(step)})
                        v2.save_mixed_overlay(student, args.run / "best_w4_mixed.safetensors", source_sha256)
                        print(f"[step {step:4d}] -> saved new BEST by dec_flip ({best_df:.2f}%)", flush=True)
                    t_log = time.time()

                if step >= args.max_steps:
                    break


if __name__ == "__main__":
    main()
