#!/usr/bin/env python3
"""V4-Adaptive Multi-Resolution + Numeric/Table QAT Polish for Falcon-OCR on RTX 5090.

Warm-starts from the V3-Sparse champion (`step_6000` / `best_model.safetensors`) and
aligns W4G32-Asym + Q4Rot KV across ALL adaptive pipeline tiers against the full
uncropped 1536px BF16 stock teacher:
  - 20% 1536 dense (full-res anchor)
  - 10% 1536 crop-first + safe prune
  - 20% 1280 crop-first + safe prune
  - 15% 1280 crop-first + aggr prune
  - 15% 1024 crop-first + safe prune
  - 10% 1024 crop-first + aggr prune
  - 10% 768  crop-first + safe prune

Also applies a 2.0x token loss boost (normalized to mean 1.0) on numeric/table/math
tokens (`0-9`, `.`, `,`, `%`, `$`, `|`, `<td>`, `<tr>`, `=`, `+`, `-`, `\\`, `^`, `_`)
plus 1.5x page sampling boost on high-numeric/tabular pages to close W4's remaining
numeric drift gap vs near-exact/BF16.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as v3  # noqa: E402
from research.qat.crop_views import margin_box, paired_split  # noqa: E402

# (view_name, target_dim, crop_first, prune_mode, train_prob)
V4_SPECS = [
    ("1536", 1536, False, None, 0.20),
    ("1536-safe", 1536, True, "safe", 0.10),
    ("1280-safe", 1280, True, "safe", 0.20),
    ("1280-aggr", 1280, True, "aggr", 0.15),
    ("1024-safe", 1024, True, "safe", 0.15),
    ("1024-aggr", 1024, True, "aggr", 0.10),
    ("768-safe", 768, True, "safe", 0.10),
]
V4_BY_NAME = {name: (dim, crop, prune) for name, dim, crop, prune, _ in V4_SPECS}
V4_NAMES = [s[0] for s in V4_SPECS]
V4_PROBS = [s[4] for s in V4_SPECS]
VAL_VIEWS = ("1536", "1280-safe", "1280-aggr", "1024-safe", "768-safe")

_NUM_TABLE_RE = re.compile(r"[0-9|=<>$%\\^_]|</?t[rdh]")


def build_numeric_vocab_mask(tokenizer, vocab_size: int, device: torch.device) -> torch.Tensor:
    """Boolean mask of tokens representing digits, numeric punctuation, tables, or math ops."""
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    vocab = tokenizer.get_vocab()
    for tok_str, tid in vocab.items():
        if 0 <= tid < vocab_size:
            clean = tok_str.replace("Ġ", " ").replace("▁", " ")
            if _NUM_TABLE_RE.search(clean) or clean.strip() in (".", ",", "-", "+", "/", ":"):
                mask[tid] = True
    return mask.to(device)


def promote_tier_for_min_patch_side(chosen: int, width: int, height: int) -> int:
    """Match Rust `router::promote_tier_for_min_patch_side`: step `chosen` up
    through `(768, 1024, 1280, 1536)` if downscaling `(width, height)` would
    shrink the shorter side below the 16-pixel patch size."""
    long_side = max(width, height)
    short_side = min(width, height)
    if long_side <= chosen or short_side == 0:
        return chosen
    for tier in (768, 1024, 1280, 1536):
        if tier < chosen:
            continue
        if long_side <= tier:
            return tier
        if int(short_side * (tier / max(long_side, 1))) >= 16:
            return tier
    return 1536


def crop_first_student_image(mod, image: Image.Image, target_dim: int, crop_first: bool) -> Image.Image:
    """Exact match to Rust `RoutePolicy::Adaptive` crop-first preparation:
    resize in source mode to 1536, detect 24px margin crop, promote `target_dim`
    if downscaling would drop the short side below 16px, and cap at `target_dim`
    without re-inflating narrow post-crop strips (`min_dimension=16`)."""
    resize = sys.modules[mod.process_batch.__module__].resize_image_if_necessary
    first = resize(image, 64, 1536).convert("RGB")
    if crop_first:
        box = margin_box(first, pad=24)
        if box is not None:
            first = first.crop(box)
    target_dim = promote_tier_for_min_patch_side(target_dim, first.width, first.height)
    if max(first.size) > target_dim:
        first = resize(first, 16, target_dim).convert("RGB")
    return first


def weighted_mode_seeking_loss(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    s_hidden: torch.Tensor,
    t_hidden: torch.Tensor,
    num_mask: torch.Tensor,
    digit_boost: float = 2.0,
    fkl_w: float = 0.50,
    rkl_w: float = 0.30,
    hard_ce_w: float = 0.20,
    chunk: int = 128,
) -> tuple[torch.Tensor, float, int, int, int, int]:
    """Chunked 65,536-vocab mode-seeking distillation loss with normalized numeric/table weighting.
    Returns `(loss, fkl_sum, flips, n_tokens, num_flips, num_tokens)`."""
    n = s_hidden.shape[0]
    w_out = getattr(teacher, "fp32_output_weight", None)
    if w_out is None:
        w_out = teacher.model.output.weight.float()
    total_loss = None
    weight_sum = 0.0
    fkl_sum = 0.0
    flips = 0
    num_flips = 0
    num_toks = 0

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sh = s_hidden[s:e]
        th = t_hidden[s:e]
        with torch.no_grad():
            t_lg = F.linear(th.float(), w_out).float()
            t_logp = F.log_softmax(t_lg, dim=-1)
            t_p = t_logp.exp()
            t_arg = t_lg.argmax(dim=-1)
            is_num = num_mask[t_arg]
            tok_w = torch.where(is_num, digit_boost, 1.0)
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

        with torch.no_grad():
            fkl_sum += float(fkl_tok.sum().item())
            diff = s_lg.argmax(dim=-1) != t_arg
            flips += int(diff.sum().item())
            num_flips += int((diff & is_num).sum().item())
            num_toks += int(is_num.sum().item())

    return total_loss / max(weight_sum, 1.0), fkl_sum, flips, n, num_flips, num_toks


class AdaptiveMultiViewDataset(Dataset):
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
                image = v2.maybe_augment_camera(image, self.aug_prob)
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

        t_view = v3.pack_sparse_view(self.config, t_batch, extra_ids, prune_mode=None)
        view_name = self.fixed_view if self.fixed_view is not None else random.choices(V4_NAMES, weights=V4_PROBS, k=1)[0]

        if view_name == "1536":
            same_view = True
            s_view = None
        else:
            same_view = False
            dim, crop_first, prune_mode = V4_BY_NAME[view_name]
            try:
                img_s = crop_first_student_image(self.mod, image, dim, crop_first)
                s_batch = self.mod.process_batch(
                    self.tokenizer, self.config, [(img_s, tq.PROMPT)],
                    max_length=self.config.max_seq_len, min_dimension=16, max_dimension=max(dim, max(img_s.size)),
                )
                s_view = v3.pack_sparse_view(self.config, s_batch, extra_ids, prune_mode=prune_mode)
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


@torch.no_grad()
def eval_v4_views(student, teacher, mod, val_by_view, num_mask, img_cls_id, img_end_id, device):
    student.eval()
    out = {}
    parts = []
    for vn in VAL_VIEWS:
        fkl_tot = 0.0
        dec_flips = 0
        dec_toks = 0
        num_flips = 0
        num_toks = 0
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
            _, fkl_s, _, _, _, _ = weighted_mode_seeking_loss(student, teacher, s_sel, t_sel, num_mask, digit_boost=1.0)
            fkl_tot += fkl_s
            if n_y > 1:
                _, _, dfl, dn, nfl, ntn = weighted_mode_seeking_loss(student, teacher, s_sel[1:], t_sel[1:], num_mask, digit_boost=1.0)
                dec_flips += dfl
                dec_toks += dn
                num_flips += nfl
                num_toks += ntn
        kl_v = fkl_tot / max(dec_toks + len(val_by_view[vn]), 1)
        df_v = 100.0 * dec_flips / max(dec_toks, 1)
        nf_v = 100.0 * num_flips / max(num_toks, 1)
        out[vn] = {"kl": kl_v, "dec_flip": df_v, "num_flip": nf_v}
        parts.append(f"{vn}: df={df_v:.2f}% nf={nf_v:.2f}%")
    student.train()
    mean_df = sum(out[vn]["dec_flip"] for vn in VAL_VIEWS) / len(VAL_VIEWS)
    mean_nf = sum(out[vn]["num_flip"] for vn in VAL_VIEWS) / len(VAL_VIEWS)
    mean_kl = sum(out[vn]["kl"] for vn in VAL_VIEWS) / len(VAL_VIEWS)
    return mean_df, mean_nf, mean_kl, out, " | ".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--init-from", type=pathlib.Path, required=True)
    p.add_argument("--index", type=pathlib.Path, required=True)
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--w8-layers", type=str, default="5,6,7,8")
    p.add_argument("--max-steps", type=int, default=2500)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-6)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--digit-boost", type=float, default=2.0)
    p.add_argument("--fkl-w", type=float, default=0.50)
    p.add_argument("--rkl-w", type=float, default=0.30)
    p.add_argument("--hard-ce-w", type=float, default=0.20)
    p.add_argument("--feat-weight", type=float, default=0.05)
    p.add_argument("--aug-prob", type=float, default=0.06)
    p.add_argument("--max-total-tokens", type=int, default=12288)
    p.add_argument("--max-gen-tokens", type=int, default=3072)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261140)
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._inductor.config.triton.cudagraphs = False

    w8_layers = {int(x) for x in args.w8_layers.split(",") if x.strip()}
    print(
        f"[v4-adaptive] run={args.run} w8={sorted(w8_layers)} lr={args.lr} digit_boost={args.digit_boost} "
        f"steps={args.max_steps} accum={args.accum} gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)
    num_mask = build_numeric_vocab_mask(tokenizer, config.vocab_size, device)
    print(f"[v4-adaptive] numeric/table vocab tokens: {int(num_mask.sum().item())} / {config.vocab_size}", flush=True)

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

    # FP32 master-weight student warm-started from V3-Sparse best
    s_src = load_file(str(args.init_from))
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(s_src, strict=True, assign=True)
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
    s_model.freqs_cis_golden = s_src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.train()

    trainable = []
    for name, param in s_model.named_parameters():
        if name.startswith(("tok_embeddings.", "output.", "img_projector.")):
            param.requires_grad_(False)
        else:
            trainable.append(param)
    student = v2.QATFalconV2(s_model, mod, w8_layers, set(), rot_mats, lsq=None, is_teacher=False).train()
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return max(step, 1) / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.max_steps - args.warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    train_paired, val_records = paired_split(records, args.val_pages, 20261135)
    train_records = [r for r in train_paired if not r.get("crop_view", False)]
    (args.run / "internal_dev_pages.json").write_text(
        json.dumps([{"id": r["id"], "path": r["path"], "token_ids": r["token_ids"]} for r in val_records]),
        encoding="utf-8",
    )

    # Boost sampling weight by 1.5x on pages rich in numeric/table tokens
    base_weights = v2.build_sampling_weights(train_records, english_focus=True)
    num_mask_cpu = num_mask.cpu()
    sample_weights = []
    boosted_pages = 0
    for r, w in zip(train_records, base_weights):
        tids = r["token_ids"]
        if tids:
            num_frac = sum(1 for t in tids if 0 <= t < config.vocab_size and num_mask_cpu[t]) / len(tids)
            if num_frac >= 0.15:
                w *= 1.5
                boosted_pages += 1
        sample_weights.append(w)
    print(f"[v4-adaptive] train={len(train_records)} ({boosted_pages} numeric/table boosted 1.5x) | val={len(val_records)}", flush=True)

    val_by_view = {}
    for vn in VAL_VIEWS:
        vds = AdaptiveMultiViewDataset(val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=vn, aug_prob=0.0)
        val_by_view[vn] = [x for i in range(len(vds)) if (x := vds[i]) is not None]

    metrics_path = args.run / "metrics.jsonl"
    meta = {"w8_layers": args.w8_layers, "mode": "v4-adaptive-multires-numeric"}

    best_score, best_nf, v0_kl, v0_map, v0_str = eval_v4_views(
        student, teacher, mod, val_by_view, num_mask, config.image_cls_token_id, config.img_end_id, device
    )
    print(f"[step    0] VAL {v0_str} || mean_df={best_score:.2f}% mean_nf={best_nf:.2f}% kl={v0_kl:.5f}", flush=True)
    with metrics_path.open("a") as f:
        f.write(json.dumps({"step": 0, "mean_df": best_score, "mean_nf": best_nf, "mean_kl": v0_kl, "views": v0_map}) + "\n")

    train_ds = AdaptiveMultiViewDataset(
        train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=None, aug_prob=args.aug_prob
    )

    step = 0
    micro = 0
    acc_fkl = acc_feat = 0.0
    acc_flips = acc_toks = acc_nflips = acc_ntoks = log_pages = 0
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

            cap = v3.FEAT_LAYERS if args.feat_weight > 0.0 else ()
            with torch.no_grad():
                t_h, t_feats = v3.forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, cap)
            s_h, s_feats = v3.forward_sparse_hidden_and_feats(student, s_tok, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, cap)

            t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]
            s_sel = s_h[0, s_pl - 1 : s_pl - 1 + n_y]
            distill_loss, fkl_s, fl, n, nfl, nt = weighted_mode_seeking_loss(
                student, teacher, s_sel, t_sel, num_mask,
                digit_boost=args.digit_boost, fkl_w=args.fkl_w, rkl_w=args.rkl_w, hard_ce_w=args.hard_ce_w,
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

            acc_fkl += fkl_s; acc_flips += fl; acc_toks += n
            acc_nflips += nfl; acc_ntoks += nt; log_pages += 1; micro += 1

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
                        f"flip={100*acc_flips/max(acc_toks,1):.2f}% num_flip={100*acc_nflips/max(acc_ntoks,1):.2f}% "
                        f"gnorm={grad_norm:.2f} {pages_s:.2f} pages/s",
                        flush=True,
                    )
                    acc_fkl = acc_feat = 0.0
                    acc_flips = acc_toks = acc_nflips = acc_ntoks = log_pages = 0
                    t_log = time.time()

                if step % args.eval_every == 0 or step == args.max_steps:
                    mean_df, mean_nf, mean_kl, vmap, vstr = eval_v4_views(
                        student, teacher, mod, val_by_view, num_mask, config.image_cls_token_id, config.img_end_id, device
                    )
                    print(
                        f"[step {step:4d}] VAL {vstr} || mean_df={mean_df:.2f}% mean_nf={mean_nf:.2f}% kl={mean_kl:.5f}",
                        flush=True,
                    )
                    with metrics_path.open("a") as f:
                        f.write(json.dumps({"step": step, "mean_df": mean_df, "mean_nf": mean_nf, "mean_kl": mean_kl, "views": vmap}) + "\n")
                    v2.save_mixed_overlay(student, args.run / f"step_{step:04d}_w4_mixed.safetensors", source_sha256)
                    v2.save_student_fp32(student, args.run / "last_model.safetensors", {**meta, "step": str(step)})
                    v2.save_mixed_overlay(student, args.run / "last_w4_mixed.safetensors", source_sha256)
                    if mean_df < best_score:
                        best_score = mean_df
                        v2.save_student_fp32(student, args.run / "best_model.safetensors", {**meta, "step": str(step)})
                        v2.save_mixed_overlay(student, args.run / "best_w4_mixed.safetensors", source_sha256)
                        print(f"[step {step:4d}] -> saved new BEST (mean_df={best_score:.2f}%, mean_nf={mean_nf:.2f}%)", flush=True)
                    t_log = time.time()

                if step >= args.max_steps:
                    break


if __name__ == "__main__":
    main()
