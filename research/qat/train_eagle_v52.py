#!/usr/bin/env python3
"""EAGLE-3 V5.2 Sink-Pinned + Refreshed-Vocab Draft Head Trainer for Falcon-OCR.

Upgrades over V5 / V5.1 (`train_eagle_v5.py`):
  1. Domain-complete 16,383-token `vocab_ids` refresh over the filtered training records
     (2x weighting on table, math, and long `>2048` pages), warm-starting all
     overlapping `head.weight` rows directly from V5.1 and initializing newly
     swapped-in token rows via `0.05 * unit_norm(tok_embeddings)`.
  2. Attention-sink pinning (`--draft-window 1024 --draft-sink-tokens 4`):
     masks verified base attention to `(k <= q) & ((k < sinks) | (k >= q + 1 - (window - sinks)))`
     when `q >= window` (and all `k <= q` when `q < window`), matching Rust `attend.rs` 100%,
     and exports `"draft_window"` + `"draft_sink_tokens"` in safetensors metadata.
  3. Combined short + long checkpoint selection (`0.5 * verified_045 + 0.5 * tail_2k_ver_045`)
     and automatic staging of the winning W4G32-Asym packed draft head.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import pathlib
import random
import shutil
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "draft-head" / "train"))
sys.path.insert(0, str(ROOT))

import research.qat.train_draft_qat as tdq  # noqa: E402
import research.qat.train_eagle_v5 as ev5  # noqa: E402
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
import research.qat.train_qat_v5 as v5  # noqa: E402
import research.qat.train_qat_v51_longctx as v51  # noqa: E402
from eagle3 import DIM, FFN, HEADS, HEAD_DIM, KV_HEADS, gated_speedups, q8_prefix_row  # noqa: E402
from research.qat.crop_views import paired_split  # noqa: E402


class EagleV52Head(ev5.EagleLabHead):
    """EAGLE-3 draft head adding `draft_sink_tokens` metadata for sink-pinned sliding window."""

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
        draft_window: int = 1024,
        draft_sink_tokens: int = 4,
    ):
        if draft_window == 1:
            raise ValueError("draft_window must be 0 or at least 2")
        super().__init__(
            vocab_ids,
            embedding,
            target_head,
            final_norm,
            feature_layers=feature_layers,
            num_layers=num_layers,
            vis_mode=vis_mode,
            vis_tokens=vis_tokens,
            draft_window=draft_window,
        )
        if draft_sink_tokens < 0:
            raise ValueError("draft_sink_tokens must be >= 0")
        self.draft_sink_tokens = min(int(draft_sink_tokens), self.draft_window // 2)


def build_refreshed_vocab_ids(
    records: list[dict],
    old_vocab_ids: torch.Tensor,
    vocab_size: int,
    required_ids: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict]:
    """Count token frequencies across `records` (weighting table/math/long pages `2x`)
    and return the top `len(old_vocab_ids)` sorted token IDs plus refresh stats.
    """
    target_k = int(old_vocab_ids.numel())
    counts = collections.Counter()
    weighted_pages = 0
    for r in records:
        tids = r["token_ids"]
        is_boosted = bool(r.get("has_table") or r.get("has_math") or len(tids) > 2048)
        w = 2 if is_boosted else 1
        if is_boosted:
            weighted_pages += 1
        for tid in tids:
            if 0 <= tid < vocab_size:
                counts[tid] += w

    max_cnt = max(counts.values(), default=1)
    for req in required_ids:
        if 0 <= req < vocab_size and counts[req] < max_cnt:
            counts[req] = max_cnt + 1

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = [tid for tid, _ in ranked[:target_k]]
    if len(chosen) < target_k:
        chosen_set = set(chosen)
        for tid in old_vocab_ids.tolist():
            if tid not in chosen_set:
                chosen.append(int(tid))
                chosen_set.add(int(tid))
                if len(chosen) == target_k:
                    break
    chosen.sort()
    new_vocab = torch.tensor(chosen, dtype=torch.long)

    old_set = set(int(x) for x in old_vocab_ids.tolist())
    new_set = set(chosen)
    overlap = len(old_set & new_set)
    stats = {
        "vocab_size_draft": target_k,
        "pages_counted": len(records),
        "weighted_2x_pages": weighted_pages,
        "unique_tokens_seen": len(counts),
        "overlap_with_old": overlap,
        "swapped_in": target_k - overlap,
    }
    return new_vocab, stats


@torch.no_grad()
def warm_start_refreshed_head(
    draft: EagleV52Head,
    init_state: dict[str, torch.Tensor],
    old_vocab_ids: torch.Tensor,
    new_vocab_ids: torch.Tensor,
    tok_embeddings: torch.Tensor,
    target_layers=None,
):
    """Warm-start `fc`, `blocks`, `norm`, and every overlapping `head.weight` row from
    `init_state`, initializing newly swapped-in token rows from
    `0.05 * unit_norm(tok_embeddings)` (matching the 16,383-token shortlist).
    """
    src_fc = init_state["fc.weight"].float()
    if src_fc.shape == draft.fc.weight.shape:
        draft.fc.weight.copy_(src_fc)
    elif src_fc.shape[1] < draft.fc.weight.shape[1]:
        nn.init.normal_(draft.fc.weight, mean=0.0, std=0.01)
        draft.fc.weight[:, : src_fc.shape[1]].copy_(src_fc)
    else:
        raise ValueError(f"cannot warm-start fc {draft.fc.weight.shape} from {src_fc.shape}")

    b0 = draft.blocks[0]
    ev5.copy_first_block_weights(b0, init_state)
    if draft.vis_kv is not None and "vis_kv.weight" in init_state:
        draft.vis_kv.weight.copy_(init_state["vis_kv.weight"].float())
    if b0.vis_xattn and "blocks.0.q2.weight" in init_state and "blocks.0.o2.weight" in init_state:
        b0.q2.weight.copy_(init_state["blocks.0.q2.weight"].float())
        b0.o2.weight.copy_(init_state["blocks.0.o2.weight"].float())
    draft.norm.weight.copy_(init_state["norm.weight"].float())

    for idx in range(1, draft.num_layers):
        blk = draft.blocks[idx]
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

    if "head.weight" in init_state:
        old_hw = init_state["head.weight"].float()
    elif "head_down.weight" in init_state:
        old_hw = init_state["head_up.weight"].float() @ init_state["head_down.weight"].float()
    else:
        raise KeyError("init_state missing head.weight / head_down.weight")

    old_index = {int(tid): idx for idx, tid in enumerate(old_vocab_ids.tolist())}
    new_hw = torch.empty_like(draft.head.weight)
    emb_f = tok_embeddings.float()
    for new_idx, tid in enumerate(new_vocab_ids.tolist()):
        old_idx = old_index.get(int(tid))
        if old_idx is not None:
            new_hw[new_idx].copy_(old_hw[old_idx])
        else:
            row = emb_f[int(tid)]
            unit = row / row.norm().clamp(min=1e-6)
            new_hw[new_idx].copy_(unit * 0.05)
    draft.head.weight.copy_(new_hw)


def unroll_v52(
    model: EagleV52Head,
    text_feats: torch.Tensor,
    base_tokens: torch.Tensor,
    chain_tokens: torch.Tensor | None,
    img_feats: torch.Tensor | None,
    start: int,
    width: int,
    steps: int,
    *,
    q8_prefix: bool = True,
    self_feed: bool = False,
    draft_window: int | None = None,
    draft_sink_tokens: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Deployment-exact V5.2 EAGLE-3 unroll with sink-pinned sliding-window attention:
    when `eff_window > 0`, position `q` attends to
    `(k <= q) & ((k < eff_sinks) | (k >= q + 1 - (eff_window - eff_sinks)))`
    where `eff_sinks = min(draft_sink_tokens, eff_window // 2)`, matching Rust `attend.rs` 100%.
    """
    device = text_feats.device
    end = start + width
    window = torch.arange(start, end, device=device)
    base_pos = torch.arange(end, device=device)
    chain_src = chain_tokens if chain_tokens is not None else base_tokens
    eff_window = model.draft_window if draft_window is None else int(draft_window)
    eff_sinks = (
        min(model.draft_sink_tokens if draft_sink_tokens is None else int(draft_sink_tokens), eff_window // 2)
        if eff_window > 0
        else 0
    )

    vis_kv = model.compute_vis_kv(img_feats, q8_prefix=q8_prefix)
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
        if q8_prefix:
            k_b_q, v_b_q = q8_prefix_row(k_b), q8_prefix_row(v_b)
        else:
            k_b_q, v_b_q = k_b, v_b

        if li == 0 and use_vis_prefix:
            base_keys.append(torch.cat([vis_kv[0], k_b_q], dim=0))
            base_vals.append(torch.cat([vis_kv[1], v_b_q], dim=0))
        else:
            base_keys.append(k_b_q)
            base_vals.append(v_b_q)

        first_step_q.append(q_b[start:end])
        first_step_in_h.append(cur_base_h[start:end])

        if li + 1 < model.num_layers:
            if (li == 0 and use_vis_prefix) or base_mask is not None:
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


class LabDraftV52QAT(ev5.LabDraftQAT):
    """Deployment-exact W4G32-Asym QAT wrapper using sink-pinned `unroll_v52`."""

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
        return unroll_v52(
            self.draft,
            text_feats,
            base_tokens,
            chain_tokens,
            img_feats,
            start,
            width,
            steps,
            q8_prefix=True,
            self_feed=self_feed,
            draft_window=self.draft.draft_window,
            draft_sink_tokens=self.draft.draft_sink_tokens,
        )


@torch.no_grad()
def evaluate_v52(
    draft: EagleV52Head,
    val_cache: list[tuple[str, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]],
    steps: int,
    device: torch.device,
    *,
    confidence: float = 0.45,
    tail_start: int | None = None,
) -> dict:
    """Deployment-exact W4G32-Asym + Q8-KV evaluation using sink-pinned `unroll_v52`."""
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
                logits, _ = unroll_v52(
                    eval_draft,
                    text_feats,
                    in_tokens,
                    tg_tokens,
                    img_feats,
                    start,
                    width,
                    steps,
                    q8_prefix=True,
                    self_feed=False,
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--master", type=pathlib.Path, default=None)
    p.add_argument("--overlay", type=pathlib.Path, required=True)
    p.add_argument("--init-safetensors", type=pathlib.Path, required=True)
    p.add_argument("--index", type=pathlib.Path, required=True)
    p.add_argument("--long-val-json", type=pathlib.Path, default=None)
    p.add_argument("--exclude-json", type=pathlib.Path, default=None)
    p.add_argument("--longctx-upsample", action="store_true")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--stage-packed-out", type=pathlib.Path, default=None)
    p.add_argument("--layers", type=str, default="2,11,19")
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--vis-mode", choices=["none", "prefix", "xattn"], default="none")
    p.add_argument("--vis-tokens", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--max-gen-tokens", type=int, default=4096)
    p.add_argument("--max-total-tokens", type=int, default=12288)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--step-decay", type=float, default=0.85)
    p.add_argument("--window", type=int, default=384)
    p.add_argument("--draft-window", type=int, default=1024, help="Verified KV window (0 = unlimited, otherwise at least 2)")
    p.add_argument("--draft-sink-tokens", type=int, default=4, help="Pinned verified tokens, capped at half the window")
    p.add_argument("--windows-per-page", type=int, default=3)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--self-feed-prob", type=float, default=0.15)
    p.add_argument("--suppress-weight", type=float, default=0.05)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261152)
    p.add_argument("--require-gpu-substr", type=str, default=None, help="Optional required substring in active CUDA device name")
    args = p.parse_args()
    if args.stage_packed_out is not None and (args.num_layers != 1 or args.vis_mode != "none"):
        p.error("--stage-packed-out requires a one-layer text-only draft head")

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    if args.require_gpu_substr and args.require_gpu_substr not in dev_name:
        raise RuntimeError(f"Active CUDA device {dev_name!r} does not match --require-gpu-substr={args.require_gpu_substr!r}")
    torch.set_float32_matmul_precision("highest")
    torch._inductor.config.triton.cudagraphs = False

    feature_layers = tuple(int(x) for x in args.layers.split(",") if x.strip())
    need_img_feats = args.vis_mode != "none"
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    mod, config, student = ev5.load_frozen_student_overlay(args.model_dir, args.overlay, device, master_path=args.master)
    # Match the token embeddings and output head of the packed BF16 pairing.
    output_weight = student.model.output.weight.detach().bfloat16().float()
    draft_embedding = student.model.tok_embeddings.weight.detach()
    draft_embedding.copy_(draft_embedding.bfloat16())

    with safe_open(str(args.init_safetensors), framework="pt") as f:
        init_state = {k: f.get_tensor(k) for k in f.keys()}
    old_vocab_ids = init_state["vocab_ids"].long()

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
    train_records = []
    for r in train_pool:
        rid = str(r["id"])
        if rid in exclude_ids:
            continue
        if rid not in seen_ids:
            seen_ids.add(rid)
            train_records.append(r)

    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else -1
    eoq_id = int(tokenizer.get_vocab().get("<|end_of_query|>", -1))
    req_ids = tuple(tid for tid in (eos_id, eoq_id) if tid >= 0)
    # Count the filtered training records once per page (table/math/long weighted 2x).
    new_vocab_ids_cpu, vocab_stats = build_refreshed_vocab_ids(
        [r for r in train_records if not r.get("crop_view", False)],
        old_vocab_ids,
        config.vocab_size,
        required_ids=req_ids,
    )
    vocab_ids_gpu = new_vocab_ids_cpu.to(device)
    t2d = torch.full((config.vocab_size,), -1, dtype=torch.long, device=device)
    t2d[vocab_ids_gpu] = torch.arange(len(vocab_ids_gpu), device=device)

    draft = EagleV52Head(
        vocab_ids_gpu,
        draft_embedding,
        output_weight,
        student.model.norm.weight.detach(),
        feature_layers=feature_layers,
        num_layers=args.num_layers,
        vis_mode=args.vis_mode,
        vis_tokens=args.vis_tokens,
        draft_window=args.draft_window,
        draft_sink_tokens=args.draft_sink_tokens,
    ).to(device)
    warm_start_refreshed_head(
        draft,
        init_state,
        old_vocab_ids,
        new_vocab_ids_cpu,
        draft_embedding,
        target_layers=student.model.layers,
    )
    del init_state

    # Log old vs new vocab coverage on val_32 and long_val_36
    def _cov(recs: list[dict], vset: set[int]) -> float:
        hit = tot = 0
        for r in recs:
            tids = r["token_ids"]
            tot += len(tids)
            hit += sum(1 for t in tids if t in vset)
        return hit / max(tot, 1)

    old_vset = set(int(x) for x in old_vocab_ids.tolist())
    new_vset = set(int(x) for x in new_vocab_ids_cpu.tolist())
    cov_val_old, cov_val_new = _cov(val_base, old_vset), _cov(val_base, new_vset)
    cov_long_old, cov_long_new = _cov(long_val_records, old_vset), _cov(long_val_records, new_vset)
    print(
        f"[eagle-v52] vocab_refresh: size={len(new_vset)} overlap={vocab_stats['overlap_with_old']} "
        f"swapped_in={vocab_stats['swapped_in']} | val_32 cov: {cov_val_old:.5f} -> {cov_val_new:.5f} "
        f"| long_val_36 cov: {cov_long_old:.5f} -> {cov_long_new:.5f}",
        flush=True,
    )
    print(
        f"[eagle-v52] run={args.run} layers={feature_layers} draft_window={draft.draft_window} "
        f"draft_sink_tokens={draft.draft_sink_tokens} max_steps={args.max_steps} lr={args.lr} "
        f"gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    num_mask = v4.build_numeric_vocab_mask(tokenizer, config.vocab_size, device)
    if args.longctx_upsample:
        sample_weights, w_stats = v51.build_v51_sampling_weights(train_records, num_mask, config.vocab_size)
        upsample_str = (
            f", >2048={w_stats['cnt_gt_2048']}[{100*w_stats['share_gt_2048']:.1f}%]"
            f", >3072={w_stats['cnt_gt_3072']}[{100*w_stats['share_gt_3072']:.1f}%]"
        )
    else:
        sample_weights, _, _ = v5.build_v5_sampling_weights(train_records, num_mask, config.vocab_size)
        upsample_str = ""

    def _build_val_cache(views_list: list[dict], max_total: int, max_gen: int, *, on_cpu: bool = False):
        ds = ev5.AdaptiveDraftDataset(views_list, mod, config, tokenizer, max_total, max_gen)
        cache = []
        for i in range(len(ds)):
            it = ds[i]
            if it is None:
                continue
            tf, imf, y_orig, s_arg, _ = ev5.extract_student_features_sparse(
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
                cache.append((it["view"], tf.cpu(), imf.cpu() if imf is not None else None, y_orig.cpu(), s_arg.cpu()))
            else:
                cache.append((it["view"], tf, imf, y_orig, s_arg))
        return cache

    val_views = [dict(r, view=v) for r in val_base for v in ev5.VAL_VIEWS]
    val_cache = _build_val_cache(val_views, args.max_total_tokens, args.max_gen_tokens, on_cpu=False)

    long_val_cache = []
    if long_val_records:
        lv_max_gen = max(args.max_gen_tokens, 6144)
        lv_max_total = max(args.max_total_tokens, 14336)
        long_val_views = [dict(r, view=v) for r in long_val_records for v in ev5.LONG_VAL_VIEWS]
        long_val_cache = _build_val_cache(long_val_views, lv_max_total, lv_max_gen, on_cpu=True)

    torch.cuda.empty_cache()
    print(
        f"[eagle-v52] train_pool={len(train_records)} ({upsample_str.lstrip(', ')}) "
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
        "draft_window": str(draft.draft_window),
        "draft_sink_tokens": str(draft.draft_sink_tokens),
        "vocab_cov_val": f"{cov_val_new:.5f}",
        "vocab_cov_long": f"{cov_long_new:.5f}",
    }
    if args.master is not None:
        meta_base["target_master"] = args.master.name

    def _selection_score(m: dict) -> float:
        if "tail_2k_ver_045" in m:
            return 0.5 * m["verified_045"] + 0.5 * m["tail_2k_ver_045"]
        return m["verified_045"]

    def _evaluate_all(cur_step: int, best_so_far: float | None = None) -> dict:
        m = evaluate_v52(draft, val_cache, args.steps, device)
        long_str = ""
        if long_val_cache:
            lm = evaluate_v52(draft, long_val_cache, args.steps, device, tail_start=2048)
            m["long_ver_045"] = lm["verified_045"]
            m["long_mean_accept"] = lm["mean_accept"]
            m["tail_2k_ver_045"] = lm["tail_2k_ver_045"]
            m["tail_2k_mean_accept"] = lm["tail_2k_mean_accept"]
            m["tail_2k_tokens"] = lm["tail_2k_tokens"]
            m["long_val"] = lm
            m["long_vocab_coverage"] = lm["vocab_coverage"]
            long_str = (
                f" || LONG long_ver@0.45={m['long_ver_045']:.4f} "
                f"tail_2k_ver@0.45={m['tail_2k_ver_045']:.4f} "
                f"long_mean={m['long_mean_accept']:.4f} tail_2k_mean={m['tail_2k_mean_accept']:.4f} "
                f"long_cov={lm['vocab_coverage']:.5f}"
            )
        m["selection_score"] = round(_selection_score(m), 5)
        best_tag = f" (best_sel={best_so_far:.4f})" if best_so_far is not None else ""
        print(
            f"[step {cur_step:4d}] VAL ver@0.45={m['verified_045']:.4f} sel={m['selection_score']:.4f}{best_tag} "
            f"mean_acc={m['mean_accept']:.4f} cov={m['vocab_coverage']:.5f} acc={m['acc']}{long_str}",
            flush=True,
        )
        with (args.run / "metrics.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps({"step": cur_step, **m}) + "\n")
        return m

    def _step_meta(cur_step: int, m: dict) -> dict[str, str]:
        out_meta = {
            **meta_base,
            "step": str(cur_step),
            "verified_045": f"{m['verified_045']:.4f}",
            "mean_accept": f"{m['mean_accept']:.4f}",
            "selection_score": f"{m['selection_score']:.5f}",
        }
        if "long_ver_045" in m:
            out_meta["long_ver_045"] = f"{m['long_ver_045']:.4f}"
            out_meta["tail_2k_ver_045"] = f"{m['tail_2k_ver_045']:.4f}"
        return out_meta

    m0 = _evaluate_all(0)
    best_sel = _selection_score(m0)
    ev5.export_v5_safetensors(draft, args.run / "best-draft-head.safetensors", _step_meta(0, m0))
    ev5.export_v5_safetensors(draft, args.run / "last-draft-head.safetensors", _step_meta(0, m0))

    qat = LabDraftV52QAT(draft)
    trainable = [p for p in draft.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": trainable, "lr": args.lr}], betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    wu = max(args.warmup, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / wu) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s / max(args.max_steps, 1), 1.0)))),
    )

    train_ds = ev5.AdaptiveDraftDataset(train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens)
    n_epoch_pages = args.max_steps * args.accum
    weights = torch.tensor([args.step_decay**j for j in range(args.steps)], device=device)
    step = 0
    seen = 0
    acc_loss = 0.0
    self_feed_win = 0
    total_win = 0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    def _run_eval_and_save(cur_step: int):
        nonlocal best_sel
        m = _evaluate_all(cur_step, best_so_far=best_sel)
        sel = _selection_score(m)
        step_meta = _step_meta(cur_step, m)
        ev5.export_v5_safetensors(draft, args.run / "last-draft-head.safetensors", step_meta)
        if sel > best_sel:
            best_sel = sel
            ev5.export_v5_safetensors(draft, args.run / "best-draft-head.safetensors", step_meta)
            print(f"[step {cur_step:4d}] -> saved NEW BEST (sel={best_sel:.4f})", flush=True)

    while step < args.max_steps:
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
        for item in loader:
            if item is None:
                continue
            text_feats, img_feats, y_orig, s_arg, s_probs = ev5.extract_student_features_sparse(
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
                    loss = ev5.compute_v5_loss(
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
                        f"[step {step:4d}/{args.max_steps}] pages={seen} lr={sched.get_last_lr()[0]:.2e} "
                        f"loss={acc_loss / denom:.4f} sf={sf_pct:.1f}% {seen / max(dt, 1e-6):.2f} pages/s",
                        flush=True,
                    )
                    acc_loss = 0.0
                    self_feed_win = 0
                    total_win = 0
                if step % args.eval_every == 0 or step == args.max_steps:
                    _run_eval_and_save(step)
                if step >= args.max_steps:
                    break

    if args.stage_packed_out is not None:
        winner_w4 = args.run / "best-draft-head-w4.safetensors"
        args.stage_packed_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(winner_w4, args.stage_packed_out)
        print(f"[eagle-v52] staged winner {winner_w4} -> {args.stage_packed_out}", flush=True)


if __name__ == "__main__":
    main()
