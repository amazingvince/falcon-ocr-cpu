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
import json
import math
import pathlib
import random
import shutil
import sys
import time

import torch
from safetensors import safe_open
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "draft-head" / "train"))
sys.path.insert(0, str(ROOT))

import research.qat.train_eagle_v5 as ev5  # noqa: E402
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
import research.qat.train_qat_v5 as v5  # noqa: E402
import research.qat.train_qat_v51_longctx as v51  # noqa: E402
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
    source_layers=(),
):
    """Warm-start `fc`, `blocks`, `norm`, and every overlapping `head.weight` row from
    `init_state`, initializing newly swapped-in token rows from
    `0.05 * unit_norm(tok_embeddings)` (matching the 16,383-token shortlist).
    """
    ev5.copy_feature_weights(draft, init_state["fc.weight"], source_layers)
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
        source_layers = tuple(int(x) for x in (f.metadata() or {}).get("layers", "").split(",") if x.strip())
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
        source_layers=source_layers,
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
        m = ev5.evaluate_eagle(draft, val_cache, args.steps, device)
        long_str = ""
        if long_val_cache:
            lm = ev5.evaluate_eagle(draft, long_val_cache, args.steps, device, tail_start=2048)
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

    qat = ev5.EagleDraftQAT(draft)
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
