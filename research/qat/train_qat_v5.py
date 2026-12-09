#!/usr/bin/env python3
"""V5 Hillclimb QAT Trainer for Falcon-OCR on RTX 5090.

Builds on V4-Adaptive (`train_qat_v4_adaptive.py`) with:
  1. Per-matrix mixed-precision W8G64 / W4G32-Asym via `--w8-matrices`
     (comma-separated names or `@/path/to/matrix_sensitivity.json`).
  2. DAgger on-policy student-prefix scheduled sampling (`--dagger-prob`, `--dagger-mix`):
     periodically rolls the student's own greedy tokens into BOTH student and teacher
     decode prefixes so the frozen 1536px BF16 teacher teaches error recovery instead of
     cascading W4 decode drift.
  3. Cycle-unlikelihood repetition penalty (`--unlikelihood-w`) over periods
     `(1, 2, 3, 4, 6, 8)` when a repeat cycle is already forming AND the teacher says stop.
  4. Stronger numeric/table + handwriting/degraded sampling (`--digit-boost 2.5`,
     2.0x page boost for `num_frac >= 0.12`, 1.8x stress-domain boost) + optional slow
     `img_projector` adaptation (`--proj-lr-mult 0.05`).
  5. Full 7-view adaptive validation (`eval_v5_views`) selecting best checkpoint by
     `score = mean_df + 0.5 * mean_nf`.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as v3  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
from research.qat.crop_views import paired_split  # noqa: E402

VAL_VIEWS_V5 = tuple(v4.V4_NAMES)
CYCLE_PERIODS = (1, 2, 3, 4, 6, 8)
STRESS_SOURCES = frozenset({
    "notes_notesbank",
    "notes_humyn",
    "hf_math_hw",
    "hf_degraded",
    "hf_photoreal",
})


def resolve_w8_matrices(n_layers: int, w8_layers_str: str, w8_matrices_arg: str | None) -> tuple[set[int], set[str]]:
    """Resolve `--w8-matrices` (comma list or `@json`) or fall back to `--w8-layers`."""
    if w8_matrices_arg and w8_matrices_arg.strip():
        spec = w8_matrices_arg.strip()
        if spec.startswith("@"):
            payload = json.loads(pathlib.Path(spec[1:]).read_text(encoding="utf-8"))
            names = payload["recommended_w8_matrices"]
            chosen = v2.matrix_policy(n_layers, set(), names)
        else:
            chosen = v2.matrix_policy(n_layers, set(), spec)
        derived_layers = {
            i for i in range(n_layers)
            if all(f"layers.{i}.{p}" in chosen for p in v2.BODY_MATRIX_NAMES)
        }
        return derived_layers, chosen
    w8_layers = {int(x) for x in w8_layers_str.split(",") if x.strip()}
    return w8_layers, v2.matrix_policy(n_layers, w8_layers, None)


def build_v5_sampling_weights(train_records: list[dict], num_mask: torch.Tensor, vocab_size: int) -> tuple[list[float], int, int]:
    """Domain + numeric/table + handwriting/degraded sampling weights for V5."""
    base_weights = v2.build_sampling_weights(train_records, english_focus=True)
    num_mask_cpu = num_mask.cpu()
    sample_weights = []
    num_boosted = 0
    stress_boosted = 0
    for r, w in zip(train_records, base_weights):
        tids = r["token_ids"]
        if tids:
            num_frac = sum(1 for t in tids if 0 <= t < vocab_size and num_mask_cpu[t]) / len(tids)
            if num_frac >= 0.12:
                w *= 2.0
                num_boosted += 1
        src = r["id"].split("/")[0]
        if src in STRESS_SOURCES:
            w *= 1.8
            stress_boosted += 1
        sample_weights.append(w)
    return sample_weights, num_boosted, stress_boosted


def v5_mode_seeking_loss(
    student: v2.QATFalconV2,
    teacher: v2.QATFalconV2,
    s_hidden: torch.Tensor,
    t_hidden: torch.Tensor,
    num_mask: torch.Tensor,
    dec_prefix: torch.Tensor | None = None,
    digit_boost: float = 2.5,
    fkl_w: float = 0.50,
    rkl_w: float = 0.30,
    hard_ce_w: float = 0.20,
    unlikelihood_w: float = 0.15,
    chunk: int = 128,
) -> tuple[torch.Tensor, float, float, int, int, int, int]:
    """Chunked 65,536-vocab mode-seeking distillation loss + cycle-unlikelihood penalty.

    `dec_prefix` is the 1D tensor of decode input tokens (`s_tok[0, s_pl : s_pl + n_y - 1]`).
    For step `t >= 2 * p` and period `p in (1, 2, 3, 4, 6, 8)`, whenever a cycle is already
    forming (`dec_prefix[t - p] == dec_prefix[t - 2 * p]`) and the teacher diverges
    (`t_arg[t] != dec_prefix[t - p]`), applies `-log(1 - s_p[t, bad_tok])` weighted by
    `unlikelihood_w` and normalized by sequence length `n`.

    Returns `(loss, fkl_sum, ul_val, flips, n_tokens, num_flips, num_tokens)`.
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

        if use_ul:
            with torch.no_grad():
                idx = torch.arange(s, e, device=s_hidden.device)
                cand_toks = []
                cand_valid = []
                for p in CYCLE_PERIODS:
                    valid_t = idx >= (2 * p)
                    is_cyc = valid_t.clone()
                    for r in range(p):
                        a_idx = (idx - p + r).clamp(min=0, max=dec_prefix.numel() - 1)
                        b_idx = (idx - 2 * p + r).clamp(min=0, max=dec_prefix.numel() - 1)
                        is_cyc &= (dec_prefix[a_idx] == dec_prefix[b_idx])
                    tok_1p = dec_prefix[(idx - p).clamp(min=0, max=dec_prefix.numel() - 1)]
                    is_cyc &= (t_arg != tok_1p)
                    cand_toks.append(tok_1p)
                    cand_valid.append(is_cyc)
                ct = torch.stack(cand_toks, dim=-1)   # (chunk_len, P)
                cv = torch.stack(cand_valid, dim=-1)  # (chunk_len, P)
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


@torch.no_grad()
def predict_greedy_tokens(
    hidden: torch.Tensor,
    w_out: torch.Tensor,
    chunk: int = 512,
) -> torch.Tensor:
    """Chunked greedy token argmax over `hidden` `(L, D)` using `w_out` `(V, D)`."""
    preds = []
    for s in range(0, hidden.shape[0], chunk):
        e = min(s + chunk, hidden.shape[0])
        preds.append(F.linear(hidden[s:e].float(), w_out).argmax(dim=-1))
    return torch.cat(preds, dim=0)


def apply_dagger_prefix(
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
    dagger_mix: float,
    eos_id: int,
    protected_ids: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Substitute `dagger_mix` fraction of student greedy tokens into BOTH teacher and
    student decode prefixes so the teacher supervises recovery from on-policy errors.
    """
    with torch.no_grad():
        s_h_ng, _ = v3.forward_sparse_hidden_and_feats(
            student, s_tok, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, ()
        )
        s_pred = predict_greedy_tokens(s_h_ng[0, s_pl - 1 : s_pl - 1 + n_y - 1], w_out)
        keep_student = (torch.rand(n_y - 1, device=s_tok.device) < dagger_mix) & (s_pred > 0)
        if eos_id >= 0:
            keep_student &= (s_pred != eos_id)
        for pid in protected_ids:
            if pid >= 0:
                keep_student &= (s_pred != pid)

        n_sub = int(keep_student.sum().item())
        if n_sub == 0:
            return t_tok, s_tok, 0

        t_tok_new = t_tok.clone()
        t_slice = t_tok_new[0, t_pl : t_pl + n_y - 1]
        t_tok_new[0, t_pl : t_pl + n_y - 1] = torch.where(keep_student, s_pred, t_slice)
        if same_view:
            s_tok_new = t_tok_new
        else:
            s_tok_new = s_tok.clone()
            s_slice = s_tok_new[0, s_pl : s_pl + n_y - 1]
            s_tok_new[0, s_pl : s_pl + n_y - 1] = torch.where(keep_student, s_pred, s_slice)
        return t_tok_new, s_tok_new, n_sub


@torch.no_grad()
def eval_v5_views(student, teacher, mod, val_by_view, num_mask, img_cls_id, img_end_id, device):
    """Evaluate across all 7 adaptive views and return `(score, mean_df, mean_nf, mean_kl, out, summary)`."""
    student.eval()
    out = {}
    parts = []
    for vn in VAL_VIEWS_V5:
        fkl_tot = 0.0
        all_toks = 0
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
            _, fkl_s, _, _, nt_all, _, _ = v5_mode_seeking_loss(
                student, teacher, s_sel, t_sel, num_mask, dec_prefix=None, digit_boost=1.0, unlikelihood_w=0.0
            )
            fkl_tot += fkl_s
            all_toks += nt_all
            if n_y > 1:
                _, _, _, dfl, dn, nfl, ntn = v5_mode_seeking_loss(
                    student, teacher, s_sel[1:], t_sel[1:], num_mask, dec_prefix=None, digit_boost=1.0, unlikelihood_w=0.0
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--init-from", type=pathlib.Path, required=True)
    p.add_argument("--index", type=pathlib.Path, required=True)
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--w8-layers", type=str, default="5,6,7,8")
    p.add_argument("--w8-matrices", type=str, default=None, help="Comma-separated W8 projections OR @/path/to/matrix_sensitivity.json")
    p.add_argument("--max-steps", type=int, default=2500)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-6)
    p.add_argument("--proj-lr-mult", type=float, default=0.05, help="LR multiplier for img_projector (0 = frozen)")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--digit-boost", type=float, default=2.5)
    p.add_argument("--dagger-prob", type=float, default=0.25)
    p.add_argument("--dagger-mix", type=float, default=0.35)
    p.add_argument("--unlikelihood-w", type=float, default=0.15)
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
    p.add_argument("--seed", type=int, default=20261150)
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
    torch._dynamo.config.recompile_limit = 64

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    w8_layers, w8_matrices = resolve_w8_matrices(config.n_layers, args.w8_layers, args.w8_matrices)

    print(
        f"[v5-hillclimb] run={args.run} w8_matrices={len(w8_matrices)} w8_layers={sorted(w8_layers)} "
        f"lr={args.lr} proj_mult={args.proj_lr_mult} digit_boost={args.digit_boost} "
        f"dagger=({args.dagger_prob},{args.dagger_mix}) ul_w={args.unlikelihood_w} "
        f"steps={args.max_steps} accum={args.accum} gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)
    num_mask = v4.build_numeric_vocab_mask(tokenizer, config.vocab_size, device)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else -1
    eoq_id = tokenizer.get_vocab().get("<|end_of_query|>", -1)
    protected_ids = (config.img_id, config.image_cls_token_id, config.img_end_id, eoq_id)
    print(f"[v5-hillclimb] numeric/table vocab tokens: {int(num_mask.sum().item())} / {config.vocab_size}", flush=True)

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

    # FP32 master-weight student warm-started from V4-Adaptive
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
        f"[v5-hillclimb] trainable: body={sum(p.numel() for p in body_params):,} "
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

    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    train_paired, val_records = paired_split(records, args.val_pages, 20261135)
    train_records = [r for r in train_paired if not r.get("crop_view", False)]
    (args.run / "internal_dev_pages.json").write_text(
        json.dumps([{"id": r["id"], "path": r["path"], "token_ids": r["token_ids"]} for r in val_records]),
        encoding="utf-8",
    )

    sample_weights, num_boosted, stress_boosted = build_v5_sampling_weights(train_records, num_mask, config.vocab_size)
    print(
        f"[v5-hillclimb] train={len(train_records)} (num>=0.12 2.0x: {num_boosted}, stress 1.8x: {stress_boosted}) "
        f"| val={len(val_records)}",
        flush=True,
    )

    val_by_view = {}
    for vn in VAL_VIEWS_V5:
        vds = v4.AdaptiveMultiViewDataset(
            val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=vn, aug_prob=0.0
        )
        val_by_view[vn] = [x for i in range(len(vds)) if (x := vds[i]) is not None]

    metrics_path = args.run / "metrics.jsonl"
    meta = {
        "w8_layers": ",".join(map(str, sorted(student.w8_layers))),
        "w8_matrices": ",".join(sorted(student.w8_matrices)),
        "mode": "v5-hillclimb-dagger-unlikelihood",
    }

    best_score, v0_df, v0_nf, v0_kl, v0_map, v0_str = eval_v5_views(
        student, teacher, mod, val_by_view, num_mask, config.image_cls_token_id, config.img_end_id, device
    )
    print(
        f"[step    0] VAL {v0_str} || score={best_score:.3f} (mean_df={v0_df:.2f}% mean_nf={v0_nf:.2f}% kl={v0_kl:.5f})",
        flush=True,
    )
    with metrics_path.open("a") as f:
        f.write(json.dumps({
            "step": 0, "score": best_score, "mean_df": v0_df, "mean_nf": v0_nf, "mean_kl": v0_kl, "views": v0_map
        }) + "\n")

    train_ds = v4.AdaptiveMultiViewDataset(
        train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=None, aug_prob=args.aug_prob
    )

    step = 0
    micro = 0
    acc_fkl = acc_feat = acc_ul = 0.0
    acc_flips = acc_toks = acc_nflips = acc_ntoks = acc_dagger_pages = acc_dagger_subs = log_pages = 0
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

            # DAgger on-policy student-prefix scheduled sampling
            if args.dagger_prob > 0.0 and n_y >= 16 and random.random() < args.dagger_prob:
                t_tok, s_tok, n_sub = apply_dagger_prefix(
                    student, fp32_out, t_tok, s_tok, same_view, t_pl, s_pl, n_y,
                    s_cos, s_sin, s_vp, s_pm, s_dm, s_fm,
                    args.dagger_mix, eos_id, protected_ids,
                )
                if n_sub > 0:
                    acc_dagger_pages += 1
                    acc_dagger_subs += n_sub

            cap = v3.FEAT_LAYERS if args.feat_weight > 0.0 else ()
            with torch.no_grad():
                t_h, t_feats = v3.forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, cap)
            s_h, s_feats = v3.forward_sparse_hidden_and_feats(student, s_tok, s_cos, s_sin, s_vp, s_pl, s_pm, s_dm, s_fm, cap)

            t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y]
            s_sel = s_h[0, s_pl - 1 : s_pl - 1 + n_y]
            dec_prefix = s_tok[0, s_pl : s_pl + n_y - 1]
            distill_loss, fkl_s, ul_v, fl, n, nfl, nt = v5_mode_seeking_loss(
                student, teacher, s_sel, t_sel, num_mask,
                dec_prefix=dec_prefix,
                digit_boost=args.digit_boost,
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
                        f"num_flip={100*acc_nflips/max(acc_ntoks,1):.2f}% dagger={acc_dagger_pages}/{log_pages}({acc_dagger_subs}) "
                        f"gnorm={grad_norm:.2f} {pages_s:.2f} pages/s",
                        flush=True,
                    )
                    acc_fkl = acc_feat = acc_ul = 0.0
                    acc_flips = acc_toks = acc_nflips = acc_ntoks = acc_dagger_pages = acc_dagger_subs = log_pages = 0
                    t_log = time.time()

                if step % args.eval_every == 0 or step == args.max_steps:
                    score, mean_df, mean_nf, mean_kl, vmap, vstr = eval_v5_views(
                        student, teacher, mod, val_by_view, num_mask, config.image_cls_token_id, config.img_end_id, device
                    )
                    print(
                        f"[step {step:4d}] VAL {vstr} || score={score:.3f} (mean_df={mean_df:.2f}% mean_nf={mean_nf:.2f}% kl={mean_kl:.5f})",
                        flush=True,
                    )
                    with metrics_path.open("a") as f:
                        f.write(json.dumps({
                            "step": step, "score": score, "mean_df": mean_df, "mean_nf": mean_nf, "mean_kl": mean_kl, "views": vmap
                        }) + "\n")
                    v2.save_mixed_overlay(student, args.run / f"step_{step:04d}_w4_mixed.safetensors", source_sha256)
                    v2.save_student_fp32(student, args.run / "last_model.safetensors", {**meta, "step": str(step)})
                    v2.save_mixed_overlay(student, args.run / "last_w4_mixed.safetensors", source_sha256)
                    if score < best_score:
                        best_score = score
                        v2.save_student_fp32(student, args.run / "best_model.safetensors", {**meta, "step": str(step)})
                        v2.save_mixed_overlay(student, args.run / "best_w4_mixed.safetensors", source_sha256)
                        print(
                            f"[step {step:4d}] -> saved new BEST (score={best_score:.3f}, mean_df={mean_df:.2f}%, mean_nf={mean_nf:.2f}%)",
                            flush=True,
                        )
                    t_log = time.time()

                if step >= args.max_steps:
                    break


if __name__ == "__main__":
    main()
