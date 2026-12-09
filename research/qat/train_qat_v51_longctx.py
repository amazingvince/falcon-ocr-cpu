#!/usr/bin/env python3
"""V5.1 Long-Context Process QAT Trainer for Falcon-OCR.

Builds on V5 (`train_qat_v5.py`), V4-Adaptive (`train_qat_v4_adaptive.py`), and
V3-Sparse (`train_qat_v3_sparse.py`) with five long-context upgrades:
  1. 8k generation & 16k total context (`--max-gen-tokens 8192`,
     `--max-total-tokens 16384`) with per-layer activation checkpointing
     (`forward_sparse_hidden_and_feats_ckpt`, `use_reentrant=False`) whenever
     `s_tok.shape[1] >= args.ckpt_seq_threshold` (default `7680`).
  2. Long-context sampling weights (`build_v51_sampling_weights`): starts from
     `v5.build_v5_sampling_weights` and multiplies by `3.5x` for
     `2048 < len(token_ids) <= 3072`, `8.0x` for `3072 < len(token_ids) <= 4096`,
     and `16.0x` for `len(token_ids) > 4096`.
  3. Process-level multi-segment tail DAgger (`apply_tail_process_dagger`): keeps
     `apply_dagger_prefix` for `16 <= n_y < 1536`, and for long pages (`n_y >= 1536`)
     rolls out `num_rollouts = 4 if n_y >= 3072 else 2` contiguous greedy student
     segments (default `--tail-rollout-len 4`) biased 75% into the tail (with >= 1
     anchor in `[2800, n_y - 16]` whenever `n_y > 3072`) and substitutes them into
     both `s_tok` and `t_tok`.
  4. Extended cycle-unlikelihood (`CYCLE_PERIODS = (1, 2, 3, 4, 6, 8, 12, 16)`)
     and termination boost (`term_mask` covering `eos_token_id`,
     `<|end_of_query|>`, `</table>`, `</tbody>`, `</tr>`): `2.0x` on
     `eos_token_id` / `<|end_of_query|>` everywhere and `--tail-eos-boost`
     (default `4.0`) at `t >= 2048`.
  5. Dual validation (`val_32` 7-view + `--long-val-json` on `1536` & `1280-safe`
     at 8k/16k): tracks `long_df`, `tail_3k_df` (`t >= 3072`), `long_nf`, and
     `eos_flip`, selecting `best_w4_mixed.safetensors` / `best_model.safetensors`
     by `0.65 * score_std + 0.35 * (tail_3k_df + 0.5 * long_nf)` and saving
     `best_tail_w4_mixed.safetensors` whenever `tail_3k_df` reaches a new minimum.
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
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as v3  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
import research.qat.train_qat_v5 as v5  # noqa: E402
from research.qat.crop_views import paired_split  # noqa: E402

VAL_VIEWS_V5 = v5.VAL_VIEWS_V5
LONG_VAL_VIEWS = ("1536", "1280-safe")
CYCLE_PERIODS = (1, 2, 3, 4, 6, 8, 12, 16)
TERM_CLOSING_TAGS = ("</table>", "</tbody>", "</tr>")


def forward_sparse_hidden_and_feats_ckpt(
    wrapper: v2.QATFalconV2,
    tokens: torch.Tensor,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    valid_patches: torch.Tensor,
    prompt_len: int,
    prefill_mask,
    decode_mask,
    full_mask,
    capture_layers: tuple[int, ...] = v3.FEAT_LAYERS,
    *,
    ckpt_seq_threshold: int = 7680,
    layer_fn=None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Run sparse student/teacher forward pass, applying per-layer activation
    checkpointing (`use_reentrant=False`) for student training passes with
    sequence length `>= ckpt_seq_threshold` while keeping shorter sequences on the
    uncheckpointed fast path.
    """
    use_ckpt = (
        (not wrapper.is_teacher)
        and torch.is_grad_enabled()
        and ckpt_seq_threshold > 0
        and tokens.shape[1] >= ckpt_seq_threshold
    )
    if (not use_ckpt) and layer_fn is None:
        return v3.forward_sparse_hidden_and_feats(
            wrapper,
            tokens,
            cos_all,
            sin_all,
            valid_patches,
            prompt_len,
            prefill_mask,
            decode_mask,
            full_mask,
            capture_layers,
        )

    m = wrapper.model
    c = m.config
    h = m.tok_embeddings(tokens).to(torch.bfloat16)
    valid_feats = F.linear(valid_patches.to(torch.bfloat16), m.img_projector.weight.to(torch.bfloat16))
    img_mask_h = E.repeat(tokens == c.img_id, "b s -> b s d", d=h.size(-1))
    h = torch.masked_scatter(h, img_mask_h, valid_feats)

    student_layer = layer_fn if layer_fn is not None else tq._compiled_student_layer_split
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

            def _layer_step(
                h_in,
                wqkv_w,
                wo_w,
                sinks_w,
                w13_w,
                w2_w,
                _w_mode=w_mode,
                _kv_mode=kv_mode,
            ):
                return student_layer(
                    h_in,
                    wqkv_w,
                    wo_w,
                    sinks_w,
                    w13_w,
                    w2_w,
                    cos_all,
                    sin_all,
                    prompt_len,
                    prefill_mask,
                    decode_mask,
                    wrapper.rot_mats_t,
                    wrapper.rot_mats,
                    _w_mode,
                    _kv_mode,
                )

            if use_ckpt:
                h = torch_checkpoint(
                    _layer_step,
                    h,
                    a.wqkv.weight,
                    a.wo.weight,
                    a.sinks,
                    f.w13.weight,
                    f.w2.weight,
                    use_reentrant=False,
                )
            else:
                h = _layer_step(h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight)
        if i in capture_layers:
            feats[i] = h

    h_out = F.rms_norm(h, (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)
    return h_out, feats


def build_v51_sampling_weights(
    train_records: list[dict],
    num_mask: torch.Tensor,
    vocab_size: int,
) -> tuple[list[float], dict[str, float | int]]:
    """Build V5 sampling weights with long-context upweighting (`3.5x` for
    `2048 < len <= 3072`, `8.0x` for `3072 < len <= 4096`, `16.0x` for `len > 4096`).
    """
    base_weights, num_boosted, stress_boosted = v5.build_v5_sampling_weights(
        train_records, num_mask, vocab_size
    )
    sample_weights: list[float] = []
    cnt_2k_3k = 0
    cnt_3k_4k = 0
    cnt_gt_4k = 0
    w_gt_2k = 0.0
    w_gt_3k = 0.0
    w_gt_4k = 0.0
    for r, w in zip(train_records, base_weights):
        n_tok = len(r["token_ids"])
        if 2048 < n_tok <= 3072:
            w *= 3.5
            cnt_2k_3k += 1
        elif 3072 < n_tok <= 4096:
            w *= 8.0
            cnt_3k_4k += 1
        elif n_tok > 4096:
            w *= 16.0
            cnt_gt_4k += 1
        if n_tok > 2048:
            w_gt_2k += w
        if n_tok > 3072:
            w_gt_3k += w
        if n_tok > 4096:
            w_gt_4k += w
        sample_weights.append(w)

    cnt_gt_3k = cnt_3k_4k + cnt_gt_4k
    total_w = max(sum(sample_weights), 1e-12)
    stats = {
        "num_boosted": num_boosted,
        "stress_boosted": stress_boosted,
        "cnt_2049_3072": cnt_2k_3k,
        "cnt_gt_2048": cnt_2k_3k + cnt_gt_3k,
        "cnt_gt_3072": cnt_gt_3k,
        "cnt_gt_4096": cnt_gt_4k,
        "share_gt_2048": w_gt_2k / total_w,
        "share_gt_3072": w_gt_3k / total_w,
        "share_gt_4096": w_gt_4k / total_w,
    }
    return sample_weights, stats


def build_termination_vocab_mask(tokenizer, vocab_size: int, device: torch.device) -> torch.Tensor:
    """Boolean mask covering `eos_token_id`, `<|end_of_query|>`, and tokens whose
    decoded text contains `</table>`, `</tbody>`, or `</tr>`.
    """
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and 0 <= int(eos_id) < vocab_size:
        mask[int(eos_id)] = True

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    eoq_id = vocab.get("<|end_of_query|>")
    if eoq_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
        cand = tokenizer.convert_tokens_to_ids("<|end_of_query|>")
        if cand is not None and cand != getattr(tokenizer, "unk_token_id", None):
            eoq_id = cand
    if eoq_id is not None and 0 <= int(eoq_id) < vocab_size:
        mask[int(eoq_id)] = True

    has_decode = hasattr(tokenizer, "decode")
    for tok_str, tid in vocab.items():
        if not (0 <= tid < vocab_size):
            continue
        clean = tok_str.replace("Ġ", " ").replace("▁", " ")
        if any(tag in clean for tag in TERM_CLOSING_TAGS) or "<|end_of_query|>" in clean:
            mask[tid] = True
            continue
        if has_decode and ("</" in clean or "table" in clean or "tbody" in clean or "tr>" in clean):
            decoded = tokenizer.decode([tid])
            if any(tag in decoded for tag in TERM_CLOSING_TAGS) or "<|end_of_query|>" in decoded:
                mask[tid] = True
    return mask.to(device)


def v51_mode_seeking_loss(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    s_hidden: torch.Tensor,
    t_hidden: torch.Tensor,
    num_mask: torch.Tensor,
    term_mask: torch.Tensor | None = None,
    eos_id: int = -1,
    eoq_id: int = -1,
    dec_prefix: torch.Tensor | None = None,
    digit_boost: float = 2.5,
    tail_eos_boost: float = 4.0,
    fkl_w: float = 0.50,
    rkl_w: float = 0.30,
    hard_ce_w: float = 0.20,
    unlikelihood_w: float = 0.15,
    chunk: int = 128,
) -> tuple[torch.Tensor, float, float, int, int, int, int]:
    """Chunked 65,536-vocab mode-seeking distillation loss with extended
    cycle-unlikelihood `(1, 2, 3, 4, 6, 8, 12, 16)` and tail termination boost.

    Applies `2.0x` weight on `eos_id` / `eoq_id` everywhere and `tail_eos_boost` on `term_mask`
    tokens at decode positions `t >= 2048`.
    """
    n = s_hidden.shape[0]
    w_out = getattr(teacher, "fp32_output_weight", None)
    if w_out is None:
        w_out = teacher.model.output.weight.float()

    use_ul = unlikelihood_w > 0.0 and dec_prefix is not None and dec_prefix.numel() >= 2
    total_loss = None
    total_ul = None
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
            t_lg = F.linear(th.float(), w_out).float()
            t_logp = F.log_softmax(t_lg, dim=-1)
            t_p = t_logp.exp()
            t_arg = t_lg.argmax(dim=-1)
            is_num = num_mask[t_arg]
            tok_w = torch.where(is_num, digit_boost, 1.0)
            if eos_id >= 0:
                tok_w = torch.where(t_arg == eos_id, torch.clamp(tok_w, min=2.0), tok_w)
            if eoq_id >= 0:
                tok_w = torch.where(t_arg == eoq_id, torch.clamp(tok_w, min=2.0), tok_w)
            if term_mask is not None and tail_eos_boost > 1.0:
                is_tail_term = (idx >= 2048) & term_mask[t_arg]
                tok_w = torch.where(is_tail_term, torch.clamp(tok_w, min=tail_eos_boost), tok_w)
        s_lg = F.linear(sh.float(), w_out).float()
        s_logp = F.log_softmax(s_lg, dim=-1)
        s_p = s_logp.exp()

        fkl_tok = (t_p * (t_logp - s_logp)).sum(dim=-1)
        rkl_tok = (s_p * (s_logp - t_logp)).sum(dim=-1)
        hce_tok = F.cross_entropy(s_lg, t_arg, reduction="none")

        comb = (fkl_w * fkl_tok + rkl_w * rkl_tok + hard_ce_w * hce_tok) * tok_w
        chunk_sum = comb.sum()
        total_loss = chunk_sum if total_loss is None else total_loss + chunk_sum
        weight_sum += float(tok_w.sum().item())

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
    return distill_loss, fkl_sum, ul_val, flips, n, num_flips, num_toks


def _sample_tail_anchors(n_y: int, num_rollouts: int, rollout_len: int, rng: random.Random) -> list[int]:
    """Sample `num_rollouts` rollout start anchors in `[0, n_y - 16]` biased 75%
    into the second half, guaranteeing at least one anchor in `[2800, n_y - 16]`
    whenever `n_y > 3072`.
    """
    max_anchor = n_y - 16
    if max_anchor < 0:
        return []
    half = min(n_y // 2, max_anchor)

    def _far_enough(cand: int, chosen: list[int]) -> bool:
        return all(abs(cand - prev) >= rollout_len for prev in chosen)

    anchors: list[int] = []
    if n_y > 3072 and max_anchor >= 2800:
        anchors.append(rng.randint(2800, max_anchor))

    while len(anchors) < num_rollouts:
        picked = None
        for _ in range(16):
            if rng.random() < 0.75 or half == 0:
                cand = rng.randint(half, max_anchor)
            else:
                cand = rng.randint(0, max(0, half - 1))
            if _far_enough(cand, anchors):
                picked = cand
                break
        if picked is None:
            cand = rng.randint(half, max_anchor) if rng.random() < 0.75 else rng.randint(0, max_anchor)
            picked = cand
        anchors.append(picked)

    anchors.sort()
    return anchors


def apply_tail_process_dagger(
    student: v2.QATFalconV2,
    w_out: torch.Tensor,
    t_tok: torch.Tensor,
    s_tok: torch.Tensor,
    same_view: bool,
    t_pl: int,
    s_pl: int,
    n_y: int,
    s_cos: torch.Tensor,
    s_sin: torch.Tensor,
    s_vp: torch.Tensor,
    s_pm,
    s_dm,
    s_fm,
    eos_id: int,
    protected_ids: tuple[int, ...],
    *,
    rollout_len: int = 4,
    rng: random.Random | None = None,
    forward_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Process-level multi-segment autoregressive student rollout for long pages
    (`n_y >= 1536`). Substitutes `num_rollouts = 4 if n_y >= 3072 else 2` contiguous
    `rollout_len` segments (default `--tail-rollout-len 4`) predicted autoregressively
    by the student into BOTH `s_tok` and `t_tok`.
    """
    if n_y < 1536 and rollout_len > n_y - 16:
        return t_tok, s_tok, 0
    if n_y - 16 < 0:
        return t_tok, s_tok, 0
    rng = rng or random
    fwd = forward_fn or v3.forward_sparse_hidden_and_feats
    num_rollouts = 4 if n_y >= 3072 else 2
    anchors = _sample_tail_anchors(n_y, num_rollouts, rollout_len, rng)
    if not anchors:
        return t_tok, s_tok, 0

    blocked = {pid for pid in (eos_id, *protected_ids) if pid >= 0}
    s_cur = s_tok.clone()
    t_cur = s_cur if same_view else t_tok.clone()
    active = [True] * len(anchors)
    n_sub = 0
    max_dec = n_y - 1

    with torch.no_grad():
        for step_offset in range(rollout_len):
            if not any(active):
                break
            s_h_ng, _ = fwd(student, s_cur, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, ())
            for i, anchor in enumerate(anchors):
                if not active[i]:
                    continue
                pos = anchor + step_offset
                if pos >= max_dec:
                    active[i] = False
                    continue
                h_pos = s_h_ng[0, s_pl - 1 + pos].float()
                pred = int(F.linear(h_pos, w_out).argmax(dim=-1).item())
                if pred <= 0 or pred in blocked:
                    active[i] = False
                    continue
                s_cur[0, s_pl + pos] = pred
                if not same_view:
                    t_cur[0, t_pl + pos] = pred
                n_sub += 1

    if n_sub == 0:
        return t_tok, s_tok, 0
    return t_cur, s_cur, n_sub


def load_long_val_records(path: pathlib.Path) -> list[dict]:
    """Load `--long-val-json` (JSON array or JSONL) and normalize image paths."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if raw_text.startswith("["):
        items = json.loads(raw_text)
    else:
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    records = []
    for item in items:
        rec = dict(item)
        p = str(rec["path"])
        if not pathlib.Path(p).exists():
            alt = tq.wsl_path(p)
            if pathlib.Path(alt).exists():
                p = alt
        rec["path"] = p
        records.append(rec)
    return records


@torch.no_grad()
def eval_long_val_views(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    mod,
    long_val_by_view: dict[str, list[dict]],
    num_mask: torch.Tensor,
    stop_ids: set[int],
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
    chunk: int = 128,
) -> dict:
    """Evaluate `long_val_36` on `("1536", "1280-safe")` views, returning
    `long_df`, `tail_3k_df` (positions `t >= 3072`), `long_nf`, `eos_flip`, and per-view breakdown.
    """
    student.eval()
    w_out = getattr(teacher, "fp32_output_weight", None)
    if w_out is None:
        w_out = teacher.model.output.weight.float()

    per_view: dict[str, dict[str, float]] = {}
    tot_dec_flips = tot_dec_toks = 0
    tot_tail_flips = tot_tail_toks = 0
    tot_num_flips = tot_num_toks = 0
    tot_eos_flips = tot_eos_count = 0

    for vn in LONG_VAL_VIEWS:
        v_dec_flips = v_dec_toks = 0
        v_tail_flips = v_tail_toks = 0
        v_num_flips = v_num_toks = 0
        v_eos_flips = v_eos_count = 0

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

            t_args = v5.predict_greedy_tokens(t_sel, w_out, chunk=chunk)
            s_args = v5.predict_greedy_tokens(s_sel, w_out, chunk=chunk)

            if n_y > 1:
                diff = s_args[1:] != t_args[1:]
                is_num = num_mask[t_args[1:]]
                v_dec_flips += int(diff.sum().item())
                v_dec_toks += n_y - 1
                v_num_flips += int((diff & is_num).sum().item())
                v_num_toks += int(is_num.sum().item())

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
            "eos_flip": 100.0 * v_eos_flips / max(v_eos_count, 1),
        }
        tot_dec_flips += v_dec_flips
        tot_dec_toks += v_dec_toks
        tot_tail_flips += v_tail_flips
        tot_tail_toks += v_tail_toks
        tot_num_flips += v_num_flips
        tot_num_toks += v_num_toks
        tot_eos_flips += v_eos_flips
        tot_eos_count += v_eos_count

    student.train()
    return {
        "long_df": 100.0 * tot_dec_flips / max(tot_dec_toks, 1),
        "tail_3k_df": 100.0 * tot_tail_flips / max(tot_tail_toks, 1),
        "long_nf": 100.0 * tot_num_flips / max(tot_num_toks, 1),
        "eos_flip": 100.0 * tot_eos_flips / max(tot_eos_count, 1),
        "tail_3k_tokens": tot_tail_toks,
        "eos_checked": tot_eos_count,
        "views": per_view,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--init-from", type=pathlib.Path, required=True)
    p.add_argument("--index", type=pathlib.Path, required=True)
    p.add_argument("--long-val-json", type=pathlib.Path, default=None)
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--w8-layers", type=str, default="5,6,7,8")
    p.add_argument("--w8-matrices", type=str, default=None, help="Comma-separated W8 projections OR @/path/to/matrix_sensitivity.json")
    p.add_argument("--max-steps", type=int, default=2500)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-6)
    p.add_argument("--proj-lr-mult", type=float, default=0.05, help="LR multiplier for img_projector (0 = frozen)")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--digit-boost", type=float, default=2.5)
    p.add_argument("--tail-eos-boost", type=float, default=4.0)
    p.add_argument("--dagger-prob", type=float, default=0.25)
    p.add_argument("--dagger-mix", type=float, default=0.35)
    p.add_argument("--tail-dagger-prob", type=float, default=0.45)
    p.add_argument("--tail-rollout-len", type=int, default=4)
    p.add_argument("--unlikelihood-w", type=float, default=0.15)
    p.add_argument("--fkl-w", type=float, default=0.50)
    p.add_argument("--rkl-w", type=float, default=0.30)
    p.add_argument("--hard-ce-w", type=float, default=0.20)
    p.add_argument("--feat-weight", type=float, default=0.05)
    p.add_argument("--aug-prob", type=float, default=0.06)
    p.add_argument("--max-total-tokens", type=int, default=16384)
    p.add_argument("--max-gen-tokens", type=int, default=8192)
    p.add_argument("--ckpt-seq-threshold", type=int, default=7680)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261151)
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
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._inductor.config.triton.cudagraphs = False
    torch._dynamo.config.recompile_limit = 64

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    w8_layers, w8_matrices = v5.resolve_w8_matrices(config.n_layers, args.w8_layers, args.w8_matrices)

    print(
        f"[v5.1-longctx] run={args.run} w8_matrices={len(w8_matrices)} w8_layers={sorted(w8_layers)} "
        f"lr={args.lr} proj_mult={args.proj_lr_mult} max_gen={args.max_gen_tokens} max_total={args.max_total_tokens} "
        f"ckpt_thresh={args.ckpt_seq_threshold} tail_dagger={args.tail_dagger_prob} tail_eos_boost={args.tail_eos_boost} "
        f"steps={args.max_steps} accum={args.accum} gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)
    num_mask = v4.build_numeric_vocab_mask(tokenizer, config.vocab_size, device)
    term_mask = build_termination_vocab_mask(tokenizer, config.vocab_size, device)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else -1
    eoq_id = tokenizer.get_vocab().get("<|end_of_query|>", -1)
    stop_ids = {tid for tid in (eos_id, eoq_id) if tid >= 0}
    protected_ids = tuple(tid for tid in (config.img_id, config.image_cls_token_id, config.img_end_id, eoq_id) if tid >= 0)
    print(
        f"[v5.1-longctx] numeric/table vocab={int(num_mask.sum().item())} "
        f"term vocab={int(term_mask.sum().item())} / {config.vocab_size}",
        flush=True,
    )

    # Frozen BF16 teacher with exact FP32 LM head (matching Rust)
    source_sha256 = tq.file_sha256(args.model_dir / "model.safetensors")
    source = load_file(str(args.model_dir / "model.safetensors"))
    fp32_out = source["output.weight"].float().to(device)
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

    # FP32 master-weight student warm-started from V5 / V4 checkpoint
    s_src = load_file(str(args.init_from))
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(s_src, strict=True, assign=True)
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
    s_model.freqs_cis_golden = s_src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.train()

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
        s_model, mod, w8_layers, set(), rot_mats, lsq=None, is_teacher=False, w8_matrices=w8_matrices
    ).train()

    param_groups = [{"params": body_params, "lr": args.lr}]
    if proj_params:
        param_groups.append({"params": proj_params, "lr": args.lr * args.proj_lr_mult})
    trainable = body_params + proj_params
    print(
        f"[v5.1-longctx] trainable: body={sum(p.numel() for p in body_params):,} "
        f"proj={sum(p.numel() for p in proj_params):,}",
        flush=True,
    )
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
        long_val_records = load_long_val_records(args.long_val_json)
        long_val_ids = {str(r["id"]) for r in long_val_records}

    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    train_paired, val_records = paired_split(records, args.val_pages, 20261135)
    before_excl = sum(1 for r in train_paired if not r.get("crop_view", False))
    train_records = [
        r for r in train_paired if (not r.get("crop_view", False)) and (str(r["id"]) not in long_val_ids)
    ]
    n_excluded = before_excl - len(train_records)

    (args.run / "internal_dev_pages.json").write_text(
        json.dumps([{"id": r["id"], "path": r["path"], "token_ids": r["token_ids"]} for r in val_records]),
        encoding="utf-8",
    )

    sample_weights, w_stats = build_v51_sampling_weights(train_records, num_mask, config.vocab_size)
    print(
        f"[v5.1-longctx] train={len(train_records)} (excluded_long_val={n_excluded}, "
        f"num>=0.12 2.0x: {w_stats['num_boosted']}, stress 1.8x: {w_stats['stress_boosted']}, "
        f">2048: {w_stats['cnt_gt_2048']} [{100*w_stats['share_gt_2048']:.2f}% share], "
        f">3072: {w_stats['cnt_gt_3072']} [{100*w_stats['share_gt_3072']:.2f}% share]) "
        f"| val_32={len(val_records)} | long_val={len(long_val_records)}",
        flush=True,
    )

    val_by_view = {}
    for vn in VAL_VIEWS_V5:
        vds = v4.AdaptiveMultiViewDataset(
            val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=vn, aug_prob=0.0
        )
        val_by_view[vn] = [x for i in range(len(vds)) if (x := vds[i]) is not None]

    long_val_by_view: dict[str, list[dict]] = {}
    if long_val_records:
        lv_total = max(args.max_total_tokens, 16384)
        lv_gen = max(args.max_gen_tokens, 8192)
        for vn in LONG_VAL_VIEWS:
            lvds = v4.AdaptiveMultiViewDataset(
                long_val_records, mod, config, tokenizer, lv_total, lv_gen, fixed_view=vn, aug_prob=0.0
            )
            long_val_by_view[vn] = [x for i in range(len(lvds)) if (x := lvds[i]) is not None]
        print(
            f"[v5.1-longctx] prepared long_val views: "
            + ", ".join(f"{vn}={len(long_val_by_view[vn])}" for vn in LONG_VAL_VIEWS),
            flush=True,
        )

    metrics_path = args.run / "metrics.jsonl"
    meta = {
        "w8_layers": ",".join(map(str, sorted(student.w8_layers))),
        "w8_matrices": ",".join(sorted(student.w8_matrices)),
        "mode": "v51-longctx-process-dagger-unlikelihood",
    }

    def _run_dual_eval(cur_step: int):
        score_std, mean_df, mean_nf, mean_kl, vmap, vstr = v5.eval_v5_views(
            student, teacher, mod, val_by_view, num_mask, config.image_cls_token_id, config.img_end_id, device
        )
        long_metrics = None
        if long_val_by_view:
            long_metrics = eval_long_val_views(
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
                f"long_nf={long_metrics['long_nf']:.2f}% eos_flip={long_metrics['eos_flip']:.2f}%"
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

    train_ds = v4.AdaptiveMultiViewDataset(
        train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=None, aug_prob=args.aug_prob
    )

    step = 0
    micro = 0
    acc_fkl = acc_feat = acc_ul = 0.0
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

            # On-policy DAgger: short/medium pages use random prefix mix; long pages use process-level tail rollouts.
            if n_y >= 1536:
                if args.tail_dagger_prob > 0.0 and random.random() < args.tail_dagger_prob:
                    eff_rollout = min(args.tail_rollout_len, 4) if s_tok.shape[1] >= 9000 else args.tail_rollout_len
                    t_tok, s_tok, n_sub = apply_tail_process_dagger(
                        student,
                        fp32_out,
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
                    fp32_out,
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
            s_h, s_feats = forward_sparse_hidden_and_feats_ckpt(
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
            distill_loss, fkl_s, ul_v, fl, n, nfl, nt = v51_mode_seeking_loss(
                student,
                teacher,
                s_sel,
                t_sel,
                num_mask,
                term_mask=term_mask,
                eos_id=eos_id,
                eoq_id=eoq_id,
                dec_prefix=dec_prefix,
                digit_boost=args.digit_boost,
                tail_eos_boost=args.tail_eos_boost,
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
                        f"ul={acc_ul/max(log_pages,1):.4f} flip={100*acc_flips/max(acc_toks,1):.2f}% "
                        f"num_flip={100*acc_nflips/max(acc_ntoks,1):.2f}% "
                        f"dag={acc_dagger_pages}/{log_pages}({acc_dagger_subs}) "
                        f"tail_dag={acc_tail_pages}/{log_pages}({acc_tail_subs}) ckpt={acc_ckpt_pages}/{log_pages} "
                        f"gnorm={grad_norm:.2f} {pages_s:.2f} pages/s",
                        flush=True,
                    )
                    acc_fkl = acc_feat = acc_ul = 0.0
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
