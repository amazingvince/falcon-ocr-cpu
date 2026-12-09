#!/usr/bin/env python3
"""V5.2 CPU-Agnostic QAT Trainer & 22-Layer KV-Q8 Sensitivity Sweep for Falcon-OCR.

Upgrades over V5.1 (`train_qat_v51_longctx.py`):
  1. `--sweep-kv-q8` mode: evaluates V5.1 `best_model.safetensors` on 16 pages of
     `long_val_36.json` (`1536` view) across baseline (`kv_q8_layers=set()`) and each
     single-layer promotion `kv_q8_layers={i}` for `i in 0..21`, saving rankings by
     `long_kl` / `tail_3k_df` reduction to `kv_q8_sensitivity.json`.
  2. `--kv-q8-layers`: trains and exports exact `Q8` KV on the top 3 sensitive layers
     and `Q4Rot` on the remaining 19 layers (`0` bytes extra disk size).
  3. BF16-rounded student `output.weight` (`fp32_out.bfloat16().float()`) while keeping
     the teacher on exact `fp32_output_weight`, eliminating train-vs-pack BF16 head drift.
  4. `ScanSafe` sparse training views (`1280-scansafe`, `1024-scansafe` at 15% total
     probability) matching Rust `BlankPatchPrune::ScanSafe` (`2x2` box-sum gradient <= 18,
     `p90 - p10 <= 16`, `halo=1, stride=4`) paired with synthetic gray/tinted/speckled
     scan augmentation (`aug_prob=0.20`, white scale `uniform(0.62, 0.92)` + grain).
  5. Final-token-only EOS boost (`final_eos_boost=3.0` ONLY at `idx == n - 1` when
     `t_arg in {eos_id, eoq_id}`) plus gentle premature-stop unlikelihood
     (`-0.15 * log(1 - clamp(p_eos + p_eoq, max=0.99))`) at all non-stop positions,
     preserving period `(1, 2, 3, 4, 6, 8, 12, 16)` cycle unlikelihood.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as v3  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
import research.qat.train_qat_v5 as v5  # noqa: E402
import research.qat.train_qat_v51_longctx as v51  # noqa: E402
from research.qat.crop_views import margin_box_adaptive  # noqa: E402

CYCLE_PERIODS = v51.CYCLE_PERIODS
LONG_VAL_VIEWS = v51.LONG_VAL_VIEWS

# (view_name, target_dim, crop_first, prune_mode, train_prob)
# Includes 15% ScanSafe views (8% 1280-scansafe + 7% 1024-scansafe).
V52_SPECS = [
    ("1536", 1536, False, None, 0.18),
    ("1536-safe", 1536, True, "safe", 0.08),
    ("1280-safe", 1280, True, "safe", 0.16),
    ("1280-scansafe", 1280, True, "scansafe", 0.08),
    ("1280-aggr", 1280, True, "aggr", 0.12),
    ("1024-safe", 1024, True, "safe", 0.13),
    ("1024-scansafe", 1024, True, "scansafe", 0.07),
    ("1024-aggr", 1024, True, "aggr", 0.08),
    ("768-safe", 768, True, "safe", 0.10),
]
V52_BY_NAME = {name: (dim, crop, prune) for name, dim, crop, prune, _ in V52_SPECS}
V52_NAMES = [s[0] for s in V52_SPECS]
V52_PROBS = [s[4] for s in V52_SPECS]
VAL_VIEWS_V5 = v5.VAL_VIEWS_V5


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

    keep = v3.dilate_mask_2d(ink, 1)
    keep[::4, ::4] = True
    kept = int(keep.sum())
    if kept == 0 or kept == gh * gw:
        return None
    return keep.reshape(-1)


def pack_sparse_view_v52(config, batch: dict, extra_ids: list[int], prune_mode: str | None) -> dict:
    """Variant of `v3.pack_sparse_view` adding `prune_mode == 'scansafe'`."""
    if prune_mode != "scansafe":
        return v3.pack_sparse_view(config, batch, extra_ids, prune_mode)

    prompt_tokens = batch["tokens"]
    pos_t = batch["pos_t"]
    pos_hw = batch["pos_hw"]
    pv = batch["pixel_values"]
    pm = batch["pixel_mask"]
    valid_patches = v3.extract_valid_patches(config, pv, pm)

    km = compute_keep_patch_mask_scansafe_from_pv(pv, pm)
    if km is not None:
        km_t = torch.from_numpy(km)
        if km_t.numel() != valid_patches.shape[0]:
            raise ValueError(f"keep_mask length ({km_t.numel()}) != valid_patches count ({valid_patches.shape[0]})")
        valid_patches = valid_patches[km_t].contiguous()
        tok_1d = prompt_tokens[0]
        is_img = tok_1d == config.img_id
        if int(is_img.sum().item()) != km_t.numel():
            raise ValueError(f"prompt img_id count ({int(is_img.sum().item())}) != keep_mask length ({km_t.numel()})")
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
    pos_hw_all = torch.cat(
        [pos_hw, torch.full((1, extra_len, pos_hw.shape[2]), float("nan"), dtype=pos_hw.dtype)], dim=1
    )
    return {
        "tokens": tokens_all,
        "pos_t": pos_t_all,
        "pos_hw": pos_hw_all,
        "valid_patches": valid_patches,
        "prompt_len": prompt_len,
    }


def maybe_augment_scan_and_camera(img: Image.Image, prob: float) -> Image.Image:
    """Synthetic gray/tinted/speckled scan augmentation (white scaled by `uniform(0.62, 0.92)` + grain)
    mixed with mild camera/JPEG perturbation at overall probability `prob`.
    """
    if prob <= 0.0 or random.random() >= prob:
        return img
    img = img.convert("RGB")
    if random.random() < 0.70:
        arr = np.asarray(img, dtype=np.float32)
        white_scale = random.uniform(0.62, 0.92)
        tint = np.array(
            [
                white_scale * random.uniform(0.96, 1.04),
                white_scale * random.uniform(0.96, 1.04),
                white_scale * random.uniform(0.96, 1.04),
            ],
            dtype=np.float32,
        )
        arr = arr * tint[None, None, :]
        sigma = random.uniform(1.5, 5.5)
        noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(np.rint(arr + noise), 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        if random.random() < 0.45:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(68, 92))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img
    return v2.maybe_augment_camera(img, 1.0)


class AdaptiveMultiViewV52Dataset(Dataset):
    """V5.2 dataset adding `1280-scansafe` / `1024-scansafe` and gray/tinted scan aug."""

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
            raw_image = Image.open(r["path"])
            raw_image.load()
            image = raw_image.convert("RGB") if self.aug_prob > 0.0 else raw_image
            if self.aug_prob > 0.0:
                image = maybe_augment_scan_and_camera(image, self.aug_prob)
            t_batch = self.mod.process_batch(
                self.tokenizer,
                self.config,
                [(image, tq.PROMPT)],
                max_length=self.config.max_seq_len,
                min_dimension=64,
                max_dimension=1536,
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

        t_view = v3.pack_sparse_view(self.config, t_batch, extra_ids, prune_mode=None)
        view_name = self.fixed_view if self.fixed_view is not None else random.choices(V52_NAMES, weights=V52_PROBS, k=1)[0]

        if view_name == "1536":
            same_view = True
            s_view = None
        else:
            same_view = False
            dim, crop_first, prune_mode = V52_BY_NAME[view_name]
            try:
                img_s = v4.crop_first_student_image(
                    self.mod, image, dim, crop_first, crop_detector=margin_box_adaptive,
                )
                s_batch = self.mod.process_batch(
                    self.tokenizer,
                    self.config,
                    [(img_s, tq.PROMPT)],
                    max_length=self.config.max_seq_len,
                    min_dimension=16,
                    max_dimension=max(dim, max(img_s.size)),
                )
                s_view = pack_sparse_view_v52(self.config, s_batch, extra_ids, prune_mode=prune_mode)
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


def v52_mode_seeking_loss(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    s_hidden: torch.Tensor,
    t_hidden: torch.Tensor,
    num_mask: torch.Tensor,
    eos_id: int = -1,
    eoq_id: int = -1,
    dec_prefix: torch.Tensor | None = None,
    digit_boost: float = 2.5,
    final_eos_boost: float = 3.0,
    premature_stop_w: float = 0.15,
    fkl_w: float = 0.50,
    rkl_w: float = 0.30,
    hard_ce_w: float = 0.20,
    unlikelihood_w: float = 0.15,
    chunk: int = 128,
) -> tuple[torch.Tensor, float, float, float, int, int, int, int]:
    """V5.2 mode-seeking loss:
    - Exact `fp32_output_weight` for teacher logits; BF16-rounded `bf16_output_weight`
      for student logits (matching packed `--head-dtype bf16`).
    - NO unconditional `2.0x` boost on `eos_id`/`eoq_id` at `idx < n - 1` and NO `</tr>` boost.
    - `final_eos_boost = 3.0` ONLY at `idx == n - 1` when `t_arg in {eos_id, eoq_id}`.
    - Premature-stop unlikelihood (`-0.15 * log(1 - clamp(p_eos + p_eoq, max=0.99))`)
      at all non-stop positions (`t_arg not in {eos_id, eoq_id}`), plus cycle
      unlikelihood over `(1, 2, 3, 4, 6, 8, 12, 16)`.
    """
    n = s_hidden.shape[0]
    t_w_out = getattr(teacher, "fp32_output_weight", None)
    if t_w_out is None:
        t_w_out = teacher.model.output.weight.float()
    s_w_out = getattr(student, "bf16_output_weight", None)
    if s_w_out is None:
        s_w_out = t_w_out.bfloat16().float()

    use_ul = unlikelihood_w > 0.0 and dec_prefix is not None and dec_prefix.numel() >= 2
    use_prem_stop = premature_stop_w > 0.0 and (eos_id >= 0 or eoq_id >= 0)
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
            is_num = num_mask[t_arg]
            tok_w = torch.where(is_num, digit_boost, 1.0)
            is_stop = torch.zeros_like(t_arg, dtype=torch.bool)
            if eos_id >= 0:
                is_stop |= t_arg == eos_id
            if eoq_id >= 0:
                is_stop |= t_arg == eoq_id
            if final_eos_boost > 1.0:
                is_final_stop = (idx == (n - 1)) & is_stop
                tok_w = torch.where(is_final_stop, torch.clamp(tok_w, min=final_eos_boost), tok_w)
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
            if eos_id >= 0:
                stop_p = stop_p + s_p[:, eos_id]
            if eoq_id >= 0:
                stop_p = stop_p + s_p[:, eoq_id]
            prem_chunk = ((-torch.log(1.0 - stop_p.clamp(max=0.99))) * non_stop.float()).sum()
            total_prem_ul = prem_chunk if total_prem_ul is None else total_prem_ul + prem_chunk

        if use_ul:
            with torch.no_grad():
                cand_toks = []
                cand_valid = []
                max_pref = dec_prefix.numel() - 1
                for p in CYCLE_PERIODS:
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
                for k in range(1, len(CYCLE_PERIODS)):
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


@torch.no_grad()
def eval_v52_views(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    mod,
    val_by_view: dict[str, list[dict]],
    num_mask: torch.Tensor,
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
):
    """Evaluate across all 7 adaptive views using student's BF16-rounded head vs FP32 teacher."""
    student.eval()
    out = {}
    parts = []
    for vn in VAL_VIEWS_V5:
        fkl_tot = 0.0
        all_toks = 0
        dec_flips = dec_toks = 0
        num_flips = num_toks = 0
        for item in val_by_view[vn]:
            tv = item["t_view"]
            t_tok = tv["tokens"].to(device)
            t_pt = tv["pos_t"].to(device)
            t_phw = tv["pos_hw"].to(device)
            t_vp = tv["valid_patches"].to(device)
            t_pl = tv["prompt_len"]
            n_y = item["n_y"]

            t_cos, t_sin = tq.precompute_rope_real(mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, t_pt, t_phw)
            t_fm = tq.make_full_mask(t_tok[0], img_cls_id, img_end_id, device)
            t_h, _ = v3.forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, ())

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
            s_h, _ = v3.forward_sparse_hidden_and_feats(student, s_tok, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, ())

            t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]
            s_sel = s_h[0, s_pl - 1 : s_pl - 1 + n_y]
            _, fkl_s, _, _, _, nt_all, _, _ = v52_mode_seeking_loss(
                student, teacher, s_sel, t_sel, num_mask,
                digit_boost=1.0, final_eos_boost=1.0, premature_stop_w=0.0, unlikelihood_w=0.0,
            )
            fkl_tot += fkl_s
            all_toks += nt_all
            if n_y > 1:
                _, _, _, _, dfl, dn, nfl, ntn = v52_mode_seeking_loss(
                    student, teacher, s_sel[1:], t_sel[1:], num_mask,
                    digit_boost=1.0, final_eos_boost=1.0, premature_stop_w=0.0, unlikelihood_w=0.0,
                )
                dec_flips += dfl
                dec_toks += dn
                num_flips += nfl
                num_toks += ntn
        kl_v = fkl_tot / max(all_toks, 1)
        df_v = 100.0 * dec_flips / max(dec_toks, 1)
        nf_v = 100.0 * num_flips / max(num_toks, 1)
        out[vn] = {"kl": kl_v, "dec_flip": df_v, "num_flip": nf_v}
        parts.append(f"{vn}: df={df_v:.2f}% nf={nf_v:.2f}%")
    student.train()
    mean_df = sum(out[vn]["dec_flip"] for vn in VAL_VIEWS_V5) / len(VAL_VIEWS_V5)
    mean_nf = sum(out[vn]["num_flip"] for vn in VAL_VIEWS_V5) / len(VAL_VIEWS_V5)
    mean_kl = sum(out[vn]["kl"] for vn in VAL_VIEWS_V5) / len(VAL_VIEWS_V5)
    score = mean_df + 0.5 * mean_nf
    return score, mean_df, mean_nf, mean_kl, out, " | ".join(parts)


@torch.no_grad()
def eval_long_val_v52(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    mod,
    long_val_by_view: dict[str, list[dict]],
    num_mask: torch.Tensor,
    stop_ids: set[int],
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
    views: tuple[str, ...] = LONG_VAL_VIEWS,
    chunk: int = 128,
) -> dict:
    """Evaluate `long_val_36` using student's BF16-rounded head vs FP32 teacher,
    tracking `long_df`, `tail_3k_df`, `long_nf`, `long_kl`, `eos_flip`, and `prem_stop`.
    """
    student.eval()
    t_w_out = getattr(teacher, "fp32_output_weight", None)
    if t_w_out is None:
        t_w_out = teacher.model.output.weight.float()
    s_w_out = getattr(student, "bf16_output_weight", None)
    if s_w_out is None:
        s_w_out = t_w_out.bfloat16().float()

    per_view: dict[str, dict[str, float]] = {}
    tot_dec_flips = tot_dec_toks = 0
    tot_tail_flips = tot_tail_toks = 0
    tot_num_flips = tot_num_toks = 0
    tot_eos_flips = tot_eos_count = 0
    stop_tokens = torch.tensor(sorted(stop_ids), dtype=torch.long, device=device)
    tot_prem_stops = 0
    tot_fkl = 0.0
    tot_kl_toks = 0

    for vn in views:
        v_dec_flips = v_dec_toks = 0
        v_tail_flips = v_tail_toks = 0
        v_num_flips = v_num_toks = 0
        v_eos_flips = v_eos_count = 0
        v_prem_stops = 0
        v_fkl = 0.0
        v_kl_toks = 0

        for item in long_val_by_view.get(vn, ()):
            tv = item["t_view"]
            t_tok = tv["tokens"].to(device)
            t_pt = tv["pos_t"].to(device)
            t_phw = tv["pos_hw"].to(device)
            t_vp = tv["valid_patches"].to(device)
            t_pl = tv["prompt_len"]
            n_y = item["n_y"]

            t_cos, t_sin = tq.precompute_rope_real(
                mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, t_pt, t_phw
            )
            t_fm = tq.make_full_mask(t_tok[0], img_cls_id, img_end_id, device)
            t_h, _ = v3.forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, ())

            if item["same_view"] or item["s_view"] is None:
                s_tok, s_cos, s_sin, s_vp, s_pl, s_fm = t_tok, t_cos, t_sin, t_vp, t_pl, t_fm
            else:
                sv = item["s_view"]
                s_tok = sv["tokens"].to(device)
                s_pt = sv["pos_t"].to(device)
                s_phw = sv["pos_hw"].to(device)
                s_vp = sv["valid_patches"].to(device)
                s_pl = sv["prompt_len"]
                s_cos, s_sin = tq.precompute_rope_real(
                    mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, s_pt, s_phw
                )
                s_fm = tq.make_full_mask(s_tok[0], img_cls_id, img_end_id, device)

            s_gl = s_tok.shape[1] - s_pl
            s_pm = tq.make_prefill_mask(s_tok[0, :s_pl], img_cls_id, img_end_id, device)
            s_dm = tq.make_decode_mask(s_pl, s_gl, device)
            s_h, _ = v3.forward_sparse_hidden_and_feats(
                student, s_tok, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, ()
            )

            t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]
            s_sel = s_h[0, s_pl - 1 : s_pl - 1 + n_y]

            t_args = torch.empty(n_y, dtype=torch.long, device=device)
            s_args = torch.empty(n_y, dtype=torch.long, device=device)
            for s in range(0, n_y, chunk):
                e = min(s + chunk, n_y)
                t_lg = F.linear(t_sel[s:e].float(), t_w_out).float()
                t_logp = F.log_softmax(t_lg, dim=-1)
                t_p = t_logp.exp()
                t_args[s:e] = t_lg.argmax(dim=-1)

                s_lg = F.linear(s_sel[s:e].float(), s_w_out).float()
                s_logp = F.log_softmax(s_lg, dim=-1)
                s_args[s:e] = s_lg.argmax(dim=-1)
                v_fkl += float((t_p * (t_logp - s_logp)).sum().item())
            v_kl_toks += n_y

            if n_y > 1:
                diff = s_args[1:] != t_args[1:]
                is_num = num_mask[t_args[1:]]
                v_dec_flips += int(diff.sum().item())
                v_dec_toks += n_y - 1
                v_num_flips += int((diff & is_num).sum().item())
                v_num_toks += int(is_num.sum().item())
                student_stops = torch.isin(s_args[:-1], stop_tokens)
                teacher_stops = torch.isin(t_args[:-1], stop_tokens)
                v_prem_stops += int((student_stops & ~teacher_stops).sum().item())

            if n_y > 3072:
                tail_diff = s_args[3072:] != t_args[3072:]
                v_tail_flips += int(tail_diff.sum().item())
                v_tail_toks += n_y - 3072

            if n_y > 0:
                t_last = int(t_args[-1].item())
                s_last = int(s_args[-1].item())
                if not stop_ids or t_last in stop_ids:
                    v_eos_count += 1
                    if s_last != t_last:
                        v_eos_flips += 1

        per_view[vn] = {
            "long_df": 100.0 * v_dec_flips / max(v_dec_toks, 1),
            "tail_3k_df": 100.0 * v_tail_flips / max(v_tail_toks, 1),
            "long_nf": 100.0 * v_num_flips / max(v_num_toks, 1),
            "long_kl": v_fkl / max(v_kl_toks, 1),
            "eos_flip": 100.0 * v_eos_flips / max(v_eos_count, 1),
            "prem_stops": v_prem_stops,
        }
        tot_dec_flips += v_dec_flips
        tot_dec_toks += v_dec_toks
        tot_tail_flips += v_tail_flips
        tot_tail_toks += v_tail_toks
        tot_num_flips += v_num_flips
        tot_num_toks += v_num_toks
        tot_eos_flips += v_eos_flips
        tot_eos_count += v_eos_count
        tot_prem_stops += v_prem_stops
        tot_fkl += v_fkl
        tot_kl_toks += v_kl_toks

    student.train()
    return {
        "long_df": 100.0 * tot_dec_flips / max(tot_dec_toks, 1),
        "tail_3k_df": 100.0 * tot_tail_flips / max(tot_tail_toks, 1),
        "long_nf": 100.0 * tot_num_flips / max(tot_num_toks, 1),
        "long_kl": tot_fkl / max(tot_kl_toks, 1),
        "eos_flip": 100.0 * tot_eos_flips / max(tot_eos_count, 1),
        "prem_stops": tot_prem_stops,
        "tail_3k_tokens": tot_tail_toks,
        "eos_checked": tot_eos_count,
        "views": per_view,
    }


@torch.no_grad()
def run_kv_q8_sweep(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    mod,
    long_val_records: list[dict],
    config,
    tokenizer,
    num_mask: torch.Tensor,
    stop_ids: set[int],
    device: torch.device,
    out_path: pathlib.Path,
    sweep_pages: int = 16,
    max_total_tokens: int = 16384,
    max_gen_tokens: int = 8192,
    top_k: int = 3,
):
    """Sweep `Q4Rot -> Q8` KV promotion layer-by-layer on `sweep_pages` of `long_val_36` (`1536` view)."""
    subset = long_val_records[:sweep_pages]
    ds = v4.AdaptiveMultiViewDataset(
        subset, mod, config, tokenizer, max_total_tokens, max_gen_tokens, fixed_view="1536", aug_prob=0.0
    )
    items = [x for i in range(len(ds)) if (x := ds[i]) is not None]
    print(f"[sweep-kv-q8] prepared {len(items)} pages on 1536 view (max_gen={max_gen_tokens})", flush=True)

    t_w_out = teacher.fp32_output_weight
    s_w_out = student.bf16_output_weight

    # Pre-cache teacher outputs on CPU/GPU once so 23 sweep evaluations only re-run student.
    cached = []
    for item in items:
        tv = item["t_view"]
        t_tok = tv["tokens"].to(device)
        t_pt = tv["pos_t"].to(device)
        t_phw = tv["pos_hw"].to(device)
        t_vp = tv["valid_patches"].to(device)
        t_pl = tv["prompt_len"]
        n_y = item["n_y"]

        t_cos, t_sin = tq.precompute_rope_real(mod, teacher.model.freqs_cis, teacher.model.freqs_cis_golden, t_pt, t_phw)
        t_fm = tq.make_full_mask(t_tok[0], config.image_cls_token_id, config.img_end_id, device)
        t_h, _ = v3.forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, ())
        t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]

        t_logp_chunks = []
        t_p_chunks = []
        t_arg_chunks = []
        for s in range(0, n_y, 128):
            e = min(s + 128, n_y)
            t_lg = F.linear(t_sel[s:e].float(), t_w_out).float()
            lp = F.log_softmax(t_lg, dim=-1)
            t_logp_chunks.append(lp.cpu())
            t_p_chunks.append(lp.exp().cpu())
            t_arg_chunks.append(t_lg.argmax(dim=-1).cpu())

        gl = t_tok.shape[1] - t_pl
        pm = tq.make_prefill_mask(t_tok[0, :t_pl], config.image_cls_token_id, config.img_end_id, device)
        dm = tq.make_decode_mask(t_pl, gl, device)
        cached.append({
            "tok": t_tok,
            "cos": t_cos,
            "sin": t_sin,
            "vp": t_vp,
            "pl": t_pl,
            "pm": pm,
            "dm": dm,
            "fm": t_fm,
            "n_y": n_y,
            "t_logp": torch.cat(t_logp_chunks, dim=0),
            "t_p": torch.cat(t_p_chunks, dim=0),
            "t_arg": torch.cat(t_arg_chunks, dim=0).to(device),
        })

    def _eval_kv_set(kv_layers: set[int]) -> dict:
        student.kv_q8_layers = set(kv_layers)
        dec_flips = dec_toks = 0
        tail_flips = tail_toks = 0
        num_flips = num_toks = 0
        fkl_tot = 0.0
        kl_toks = 0
        for c_it in cached:
            n_y = c_it["n_y"]
            s_h, _ = v3.forward_sparse_hidden_and_feats(
                student, c_it["tok"], c_it["cos"], c_it["sin"], c_it["vp"], c_it["pl"],
                c_it["pm"], c_it["dm"], c_it["fm"], ()
            )
            s_sel = s_h[0, c_it["pl"] - 1 : c_it["pl"] - 1 + n_y]
            s_args = torch.empty(n_y, dtype=torch.long, device=device)
            for s in range(0, n_y, 128):
                e = min(s + 128, n_y)
                s_lg = F.linear(s_sel[s:e].float(), s_w_out).float()
                s_logp = F.log_softmax(s_lg, dim=-1)
                s_args[s:e] = s_lg.argmax(dim=-1)
                tp = c_it["t_p"][s:e].to(device)
                tlp = c_it["t_logp"][s:e].to(device)
                fkl_tot += float((tp * (tlp - s_logp)).sum().item())
            kl_toks += n_y
            t_args = c_it["t_arg"]
            if n_y > 1:
                diff = s_args[1:] != t_args[1:]
                is_num = num_mask[t_args[1:]]
                dec_flips += int(diff.sum().item())
                dec_toks += n_y - 1
                num_flips += int((diff & is_num).sum().item())
                num_toks += int(is_num.sum().item())
            if n_y > 3072:
                tail_flips += int((s_args[3072:] != t_args[3072:]).sum().item())
                tail_toks += n_y - 3072
        return {
            "long_df": 100.0 * dec_flips / max(dec_toks, 1),
            "tail_3k_df": 100.0 * tail_flips / max(tail_toks, 1),
            "long_nf": 100.0 * num_flips / max(num_toks, 1),
            "long_kl": fkl_tot / max(kl_toks, 1),
            "dec_toks": dec_toks,
            "tail_3k_toks": tail_toks,
        }

    t0 = time.time()
    base = _eval_kv_set(set())
    print(
        f"[sweep-kv-q8] BASELINE (kv_q8=[]): long_kl={base['long_kl']:.6f} "
        f"long_df={base['long_df']:.3f}% tail_3k_df={base['tail_3k_df']:.3f}% "
        f"long_nf={base['long_nf']:.3f}% ({time.time() - t0:.1f}s)",
        flush=True,
    )

    rows = []
    for lid in range(config.n_layers):
        t_l = time.time()
        m = _eval_kv_set({lid})
        d_kl = base["long_kl"] - m["long_kl"]
        d_tail = base["tail_3k_df"] - m["tail_3k_df"]
        d_df = base["long_df"] - m["long_df"]
        row = {
            "layer": lid,
            **m,
            "delta_long_kl": d_kl,
            "delta_tail_3k_df": d_tail,
            "delta_long_df": d_df,
        }
        rows.append(row)
        print(
            f"[sweep-kv-q8] layer={lid:2d}: long_kl={m['long_kl']:.6f} (d_kl={d_kl:+.6f}) "
            f"long_df={m['long_df']:.3f}% (d_df={d_df:+.3f}%) "
            f"tail_3k_df={m['tail_3k_df']:.3f}% (d_tail={d_tail:+.3f}%) ({time.time() - t_l:.1f}s)",
            flush=True,
        )

    # Rank primarily by normalized KL + tail_3k_df reduction (requiring positive KL gain)
    max_kl_imp = max((max(r["delta_long_kl"], 0.0) for r in rows), default=1e-9) or 1e-9
    max_tail_imp = max((max(r["delta_tail_3k_df"], 0.0) for r in rows), default=1e-9) or 1e-9
    for r in rows:
        r["combined_gain"] = (
            (0.65 * (r["delta_long_kl"] / max_kl_imp) + 0.35 * (r["delta_tail_3k_df"] / max_tail_imp))
            if r["delta_long_kl"] > 0.0
            else r["delta_long_kl"] / max_kl_imp
        )

    ranked_by_kl = sorted(rows, key=lambda r: r["delta_long_kl"], reverse=True)
    ranked_by_tail = sorted(rows, key=lambda r: r["delta_tail_3k_df"], reverse=True)
    ranked_by_combined = sorted(rows, key=lambda r: r["combined_gain"], reverse=True)
    top_layers = [r["layer"] for r in ranked_by_combined[:top_k]]

    # Also verify the joint top-k layers together!
    joint = _eval_kv_set(set(top_layers))
    print(
        f"[sweep-kv-q8] TOP-{top_k} COMBINED {top_layers}: long_kl={joint['long_kl']:.6f} "
        f"(d_kl={base['long_kl'] - joint['long_kl']:+.6f}) "
        f"long_df={joint['long_df']:.3f}% (d_df={base['long_df'] - joint['long_df']:+.3f}%) "
        f"tail_3k_df={joint['tail_3k_df']:.3f}% (d_tail={base['tail_3k_df'] - joint['tail_3k_df']:+.3f}%)",
        flush=True,
    )

    payload = {
        "pages_evaluated": len(cached),
        "view": "1536",
        "baseline": base,
        "top_k_layers": top_layers,
        "joint_top_k": joint,
        "ranked_by_combined": ranked_by_combined,
        "ranked_by_kl": [r["layer"] for r in ranked_by_kl],
        "ranked_by_tail_3k_df": [r["layer"] for r in ranked_by_tail],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[sweep-kv-q8] saved ranking to {out_path}", flush=True)


def parse_kv_q8_layers(spec: str | None, n_layers: int) -> set[int]:
    if not spec or not spec.strip():
        return set()
    s = spec.strip()
    if s.startswith("@"):
        payload = json.loads(pathlib.Path(s[1:]).read_text(encoding="utf-8"))
        chosen = {int(x) for x in payload["top_k_layers"]}
    else:
        chosen = {int(x) for x in s.split(",") if x.strip()}
    if chosen - set(range(n_layers)):
        raise ValueError(f"invalid kv_q8_layers: {sorted(chosen - set(range(n_layers)))}")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--init-from", type=pathlib.Path, required=True)
    p.add_argument("--index", type=pathlib.Path, default=None)
    p.add_argument("--long-val-json", type=pathlib.Path, default=None)
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--w8-layers", type=str, default="5,6,7,8")
    p.add_argument("--w8-matrices", type=str, default=None)
    p.add_argument("--kv-q8-layers", type=str, default="", help="Comma-separated layers OR @/path/to/kv_q8_sensitivity.json")
    p.add_argument("--sweep-kv-q8", action="store_true", help="Run 22-layer Q4Rot->Q8 KV sensitivity sweep and exit")
    p.add_argument("--sweep-pages", type=int, default=16)
    p.add_argument("--sweep-top-k", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-6)
    p.add_argument("--proj-lr-mult", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--digit-boost", type=float, default=2.5)
    p.add_argument("--final-eos-boost", type=float, default=3.0)
    p.add_argument("--premature-stop-w", type=float, default=0.15)
    p.add_argument("--dagger-prob", type=float, default=0.25)
    p.add_argument("--dagger-mix", type=float, default=0.35)
    p.add_argument("--tail-dagger-prob", type=float, default=0.45)
    p.add_argument("--tail-rollout-len", type=int, default=4)
    p.add_argument("--unlikelihood-w", type=float, default=0.15)
    p.add_argument("--fkl-w", type=float, default=0.50)
    p.add_argument("--rkl-w", type=float, default=0.30)
    p.add_argument("--hard-ce-w", type=float, default=0.20)
    p.add_argument("--feat-weight", type=float, default=0.05)
    p.add_argument("--aug-prob", type=float, default=0.20)
    p.add_argument("--max-total-tokens", type=int, default=16384)
    p.add_argument("--max-gen-tokens", type=int, default=8192)
    p.add_argument("--ckpt-seq-threshold", type=int, default=7680)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261152)
    p.add_argument("--require-gpu-substr", type=str, default=None, help="Optional required substring in active CUDA device name")
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    if args.require_gpu_substr and args.require_gpu_substr not in dev_name:
        raise RuntimeError(f"Active CUDA device {dev_name!r} does not match --require-gpu-substr={args.require_gpu_substr!r}")
    print(f"[v5.2] active CUDA device: {dev_name}", flush=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._inductor.config.triton.cudagraphs = False
    torch._dynamo.config.recompile_limit = 64
    if "recompile_limit" in torch._dynamo.config._config:
        torch._dynamo.config._config["recompile_limit"].default = 64
    if "accumulated_recompile_limit" in torch._dynamo.config._config:
        torch._dynamo.config._config["accumulated_recompile_limit"].default = 512

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    w8_layers, w8_matrices = v5.resolve_w8_matrices(config.n_layers, args.w8_layers, args.w8_matrices)
    kv_q8_layers = parse_kv_q8_layers(args.kv_q8_layers, config.n_layers)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else -1
    eoq_id = int(tokenizer.get_vocab().get("<|end_of_query|>", -1))
    stop_ids = {tid for tid in (eos_id, eoq_id) if tid >= 0}
    num_mask = v4.build_numeric_vocab_mask(tokenizer, config.vocab_size, device)
    num_mask[list(stop_ids)] = False
    protected_ids = tuple(tid for tid in (config.img_id, config.image_cls_token_id, config.img_end_id, eoq_id) if tid >= 0)

    # Frozen BF16 teacher with exact FP32 LM head
    source_sha256 = tq.file_sha256(args.model_dir / "model.safetensors")
    source = load_file(str(args.model_dir / "model.safetensors"))
    fp32_out = source["output.weight"].float().to(device)
    bf16_round_out = fp32_out.bfloat16().float()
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
    teacher.fp32_output_weight = fp32_out

    # Student warm-started from V5.1 champion
    s_src = load_file(str(args.init_from))
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(s_src, strict=True, assign=True)
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
    s_model.freqs_cis_golden = s_src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()

    if args.sweep_kv_q8:
        if args.long_val_json is None:
            raise ValueError("--sweep-kv-q8 requires --long-val-json")
        s_model.eval()
        for param in s_model.parameters():
            param.requires_grad_(False)
        student = v2.QATFalconV2(
            s_model, mod, w8_layers, set(), rot_mats, lsq=None, is_teacher=False, w8_matrices=w8_matrices
        ).eval()
        student.bf16_output_weight = bf16_round_out
        long_val_records = v51.load_long_val_records(args.long_val_json)
        run_kv_q8_sweep(
            student,
            teacher,
            mod,
            long_val_records,
            config,
            tokenizer,
            num_mask,
            stop_ids,
            device,
            args.run / "kv_q8_sensitivity.json",
            sweep_pages=args.sweep_pages,
            max_total_tokens=args.max_total_tokens,
            max_gen_tokens=args.max_gen_tokens,
            top_k=args.sweep_top_k,
        )
        return

    if args.index is None:
        raise ValueError("training requires --index")

    s_model.train()
    print(
        f"[v5.2] run={args.run} w8_layers={sorted(w8_layers)} ({len(w8_matrices)} mats) "
        f"kv_q8_layers={sorted(kv_q8_layers)} lr={args.lr} warmup={args.warmup} "
        f"aug={args.aug_prob} final_eos_boost={args.final_eos_boost} prem_stop_w={args.premature_stop_w} "
        f"eos_id={eos_id} eoq_id={eoq_id} steps={args.max_steps} accum={args.accum} "
        f"gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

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
    student = v2.QATFalconV2(
        s_model, mod, w8_layers, kv_q8_layers, rot_mats, lsq=None, is_teacher=False, w8_matrices=w8_matrices
    ).train()
    student.bf16_output_weight = bf16_round_out

    param_groups = [{"params": body_params, "lr": args.lr}]
    if proj_params:
        param_groups.append({"params": proj_params, "lr": args.lr * args.proj_lr_mult})
    trainable = body_params + proj_params
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return max(step, 1) / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.max_steps - args.warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    long_val_records: list[dict] = []
    long_val_ids: set[str] = set()
    if args.long_val_json is not None:
        long_val_records = v51.load_long_val_records(args.long_val_json)
        long_val_ids = {str(r["id"]) for r in long_val_records}

    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    train_paired, val_records = v51.paired_split(records, args.val_pages, 20261135)
    train_records = [
        r for r in train_paired if (not r.get("crop_view", False)) and (str(r["id"]) not in long_val_ids)
    ]
    sample_weights, w_stats = v51.build_v51_sampling_weights(train_records, num_mask, config.vocab_size)
    print(
        f"[v5.2] train={len(train_records)} (>2048: {w_stats['cnt_gt_2048']} [{100*w_stats['share_gt_2048']:.1f}%], "
        f">3072: {w_stats['cnt_gt_3072']} [{100*w_stats['share_gt_3072']:.1f}%]) "
        f"| val_32={len(val_records)} | long_val={len(long_val_records)}",
        flush=True,
    )

    val_by_view = {}
    for vn in VAL_VIEWS_V5:
        vds = AdaptiveMultiViewV52Dataset(
            val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=vn, aug_prob=0.0
        )
        val_by_view[vn] = [x for i in range(len(vds)) if (x := vds[i]) is not None]

    long_val_by_view: dict[str, list[dict]] = {}
    if long_val_records:
        lv_total = max(args.max_total_tokens, 16384)
        lv_gen = max(args.max_gen_tokens, 8192)
        for vn in LONG_VAL_VIEWS:
            lvds = AdaptiveMultiViewV52Dataset(
                long_val_records, mod, config, tokenizer, lv_total, lv_gen, fixed_view=vn, aug_prob=0.0
            )
            long_val_by_view[vn] = [x for i in range(len(lvds)) if (x := lvds[i]) is not None]

    metrics_path = args.run / "metrics.jsonl"
    meta = {
        "w8_layers": ",".join(map(str, sorted(student.w8_layers))),
        "w8_matrices": ",".join(sorted(student.w8_matrices)),
        "kv_q8_layers": ",".join(map(str, sorted(student.kv_q8_layers))),
        "mode": "v52-cpu-agnostic-kvq8-bf16head-scansafe-final-eos",
    }

    def _run_dual_eval(cur_step: int):
        score_std, mean_df, mean_nf, mean_kl, vmap, vstr = eval_v52_views(
            student, teacher, mod, val_by_view, num_mask, config.image_cls_token_id, config.img_end_id, device
        )
        long_metrics = None
        if long_val_by_view:
            long_metrics = eval_long_val_v52(
                student,
                teacher,
                mod,
                long_val_by_view,
                num_mask,
                stop_ids,
                config.image_cls_token_id,
                config.img_end_id,
                device,
            )
            combined = 0.65 * score_std + 0.35 * (long_metrics["tail_3k_df"] + 0.5 * long_metrics["long_nf"])
            long_str = (
                f" || LONG long_df={long_metrics['long_df']:.2f}% tail_3k_df={long_metrics['tail_3k_df']:.2f}% "
                f"long_nf={long_metrics['long_nf']:.2f}% long_kl={long_metrics['long_kl']:.5f} "
                f"eos_flip={long_metrics['eos_flip']:.2f}% prem_stops={long_metrics['prem_stops']}"
            )
        else:
            combined = score_std
            long_str = ""
        print(
            f"[step {cur_step:4d}] VAL {vstr} || score_std={score_std:.3f} (mean_df={mean_df:.2f}% "
            f"mean_nf={mean_nf:.2f}% kl={mean_kl:.5f}){long_str} || combined={combined:.3f}",
            flush=True,
        )
        rec = {
            "step": cur_step,
            "score": combined,
            "score_std": score_std,
            "mean_df": mean_df,
            "mean_nf": mean_nf,
            "mean_kl": mean_kl,
            "views": vmap,
        }
        if long_metrics is not None:
            rec["long_val"] = long_metrics
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return combined, score_std, mean_df, mean_nf, long_metrics

    best_score, _, _, _, lm0 = _run_dual_eval(0)
    best_tail_3k_df = lm0["tail_3k_df"] if lm0 is not None else float("inf")
    v2.save_student_fp32(student, args.run / "best_model.safetensors", {**meta, "step": "0"})
    v2.save_mixed_overlay(student, args.run / "best_w4_mixed.safetensors", source_sha256)

    train_ds = AdaptiveMultiViewV52Dataset(
        train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=None, aug_prob=args.aug_prob
    )

    step = 0
    micro = 0
    acc_fkl = acc_feat = acc_ul = acc_prem = 0.0
    acc_flips = acc_toks = acc_nflips = acc_ntoks = 0
    acc_dagger_pages = acc_dagger_subs = acc_tail_pages = acc_tail_subs = acc_ckpt_pages = log_pages = 0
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

            if n_y >= 1536:
                if args.tail_dagger_prob > 0.0 and random.random() < args.tail_dagger_prob:
                    eff_rollout = min(args.tail_rollout_len, 4) if s_tok.shape[1] >= 9000 else args.tail_rollout_len
                    t_tok, s_tok, n_sub = v51.apply_tail_process_dagger(
                        student,
                        bf16_round_out,
                        t_tok,
                        s_tok,
                        same_view,
                        t_pl,
                        s_pl,
                        n_y,
                        s_cos,
                        s_sin,
                        s_vp,
                        s_pm,
                        s_dm,
                        s_fm,
                        eos_id,
                        protected_ids,
                        rollout_len=eff_rollout,
                    )
                    if n_sub > 0:
                        acc_tail_pages += 1
                        acc_tail_subs += n_sub
            elif args.dagger_prob > 0.0 and n_y >= 16 and random.random() < args.dagger_prob:
                t_tok, s_tok, n_sub = v5.apply_dagger_prefix(
                    student,
                    bf16_round_out,
                    t_tok,
                    s_tok,
                    same_view,
                    t_pl,
                    s_pl,
                    n_y,
                    s_cos,
                    s_sin,
                    s_vp,
                    s_pm,
                    s_dm,
                    s_fm,
                    args.dagger_mix,
                    eos_id,
                    protected_ids,
                )
                if n_sub > 0:
                    acc_dagger_pages += 1
                    acc_dagger_subs += n_sub

            cap = v3.FEAT_LAYERS if args.feat_weight > 0.0 else ()
            with torch.no_grad():
                t_h, t_feats = v3.forward_sparse_hidden_and_feats(
                    teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, cap
                )
            if s_tok.shape[1] >= args.ckpt_seq_threshold:
                acc_ckpt_pages += 1
            s_h, s_feats = v51.forward_sparse_hidden_and_feats_ckpt(
                student,
                s_tok,
                s_cos,
                s_sin,
                s_vp,
                s_pl,
                s_pm,
                s_dm,
                s_fm,
                cap,
                ckpt_seq_threshold=args.ckpt_seq_threshold,
            )

            t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]
            s_sel = s_h[0, s_pl - 1 : s_pl - 1 + n_y]
            dec_prefix = s_tok[0, s_pl : s_pl + n_y - 1]
            distill_loss, fkl_s, ul_v, prem_v, fl, n, nfl, nt = v52_mode_seeking_loss(
                student,
                teacher,
                s_sel,
                t_sel,
                num_mask,
                eos_id=eos_id,
                eoq_id=eoq_id,
                dec_prefix=dec_prefix,
                digit_boost=args.digit_boost,
                final_eos_boost=args.final_eos_boost,
                premature_stop_w=args.premature_stop_w,
                fkl_w=args.fkl_w,
                rkl_w=args.rkl_w,
                hard_ce_w=args.hard_ce_w,
                unlikelihood_w=args.unlikelihood_w,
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
            acc_ul += ul_v
            acc_prem += prem_v
            acc_flips += fl
            acc_toks += n
            acc_nflips += nfl
            acc_ntoks += nt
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
                        f"ul={acc_ul/max(log_pages,1):.4f} prem={acc_prem/max(log_pages,1):.4f} "
                        f"flip={100*acc_flips/max(acc_toks,1):.2f}% num_flip={100*acc_nflips/max(acc_ntoks,1):.2f}% "
                        f"dag={acc_dagger_pages}/{log_pages}({acc_dagger_subs}) "
                        f"tail_dag={acc_tail_pages}/{log_pages}({acc_tail_subs}) ckpt={acc_ckpt_pages}/{log_pages} "
                        f"gnorm={grad_norm:.2f} {pages_s:.2f} pages/s",
                        flush=True,
                    )
                    acc_fkl = acc_feat = acc_ul = acc_prem = 0.0
                    acc_flips = acc_toks = acc_nflips = acc_ntoks = 0
                    acc_dagger_pages = acc_dagger_subs = acc_tail_pages = acc_tail_subs = acc_ckpt_pages = log_pages = 0
                    t_log = time.time()

                if step % args.eval_every == 0 or step == args.max_steps:
                    combined, score_std, mean_df, mean_nf, lm = _run_dual_eval(step)
                    v2.save_mixed_overlay(student, args.run / f"step_{step:04d}_w4_mixed.safetensors", source_sha256)
                    v2.save_student_fp32(student, args.run / "last_model.safetensors", {**meta, "step": str(step)})
                    v2.save_mixed_overlay(student, args.run / "last_w4_mixed.safetensors", source_sha256)
                    if combined < best_score:
                        best_score = combined
                        v2.save_student_fp32(student, args.run / "best_model.safetensors", {**meta, "step": str(step)})
                        v2.save_mixed_overlay(student, args.run / "best_w4_mixed.safetensors", source_sha256)
                        print(
                            f"[step {step:4d}] -> saved new BEST (combined={best_score:.3f}, score_std={score_std:.3f}, "
                            f"mean_df={mean_df:.2f}%, mean_nf={mean_nf:.2f}%)",
                            flush=True,
                        )
                    if lm is not None and lm["tail_3k_df"] < best_tail_3k_df:
                        best_tail_3k_df = lm["tail_3k_df"]
                        v2.save_student_fp32(student, args.run / "best_tail_model.safetensors", {**meta, "step": str(step)})
                        v2.save_mixed_overlay(student, args.run / "best_tail_w4_mixed.safetensors", source_sha256)
                        print(
                            f"[step {step:4d}] -> saved new BEST TAIL (tail_3k_df={best_tail_3k_df:.2f}%)",
                            flush=True,
                        )
                    t_log = time.time()

                if step >= args.max_steps:
                    break


if __name__ == "__main__":
    main()
