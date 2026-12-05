#!/usr/bin/env python3
"""Per-matrix W4/W8 sensitivity sweep on GPU for Falcon-OCR QAT v5.

Measures exact single-matrix W8 -> W4 quantization sensitivity relative to all-W8
across all 88 body linear matrices (`layers.{0..21}.{attention.{wqkv,wo},feed_forward.{w13,w2}}`),
then evaluates candidate mixed-precision masks across all 32 internal dev pages and
all 5 adaptive validation views to select the optimal `recommended_w8_matrices`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import einops as E
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer  # noqa: E402

import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as v3  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
from research.qat.crop_views import paired_split  # noqa: E402

PHASE1_VIEWS = ("1536", "1280-safe", "1024-safe")
PHASE2_VIEWS = v4.VAL_VIEWS  # ("1536", "1280-safe", "1280-aggr", "1024-safe", "768-safe")

# Bytes/param: W8G64 = 1 + 4/64 = 1.0625, W4G32-Asym delta baseline = 0.5625 -> 0.5 bytes/param.
W8_BYTES_PER_PARAM = 1.0625
W4_BYTES_PER_PARAM = 0.5625


def set_w8_matrices(wrapper: v2.QATFalconV2, w8_matrices: set[str]) -> None:
    """Update `wrapper.w8_matrices`, `weight_modes`, and `w8_layers` in-place."""
    n_layers = wrapper.model.config.n_layers
    policy = v2.matrix_policy(n_layers, set(), w8_matrices)
    wrapper.w8_matrices = policy
    wrapper.weight_modes = [
        tuple(3 if f"layers.{i}.{p}" in policy else 1 for p in v2.BODY_MATRIX_NAMES)
        for i in range(n_layers)
    ]
    wrapper.w8_layers = {i for i, modes in enumerate(wrapper.weight_modes) if modes == (3, 3, 3, 3)}


def matrix_delta_mb(model: torch.nn.Module, matrix_name: str) -> tuple[int, float]:
    """Return `(param_count, delta_mb)` for flipping `matrix_name` between W8 and W4."""
    _, layer_str, family, proj = matrix_name.split(".")
    lin = getattr(getattr(model.layers[layer_str], family), proj)
    n_params = int(lin.weight.numel())
    delta_mb = n_params * (W8_BYTES_PER_PARAM - W4_BYTES_PER_PARAM) / (1024.0 * 1024.0)
    return n_params, delta_mb


def _embed_student_view(wrapper: v2.QATFalconV2, tokens: torch.Tensor, valid_patches: torch.Tensor) -> torch.Tensor:
    m = wrapper.model
    c = m.config
    h = m.tok_embeddings(tokens).to(torch.bfloat16)
    valid_feats = F.linear(valid_patches.to(torch.bfloat16), m.img_projector.weight.to(torch.bfloat16))
    img_mask_h = E.repeat(tokens == c.img_id, "b s -> b s d", d=h.size(-1))
    return torch.masked_scatter(h, img_mask_h, valid_feats)


def _forward_from_layer(
    wrapper: v2.QATFalconV2,
    h: torch.Tensor,
    start_layer: int,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    prompt_len: int,
    prefill_mask,
    decode_mask,
) -> torch.Tensor:
    m = wrapper.model
    c = m.config
    for i in range(start_layer, c.n_layers):
        layer = m.layers[str(i)]
        a, f = layer.attention, layer.feed_forward
        kv_mode = 2 if i in wrapper.kv_q8_layers else 1
        w_mode = wrapper.weight_modes[i]
        h = tq._compiled_student_layer_split(
            h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight,
            cos_all, sin_all, prompt_len, prefill_mask, decode_mask,
            wrapper.rot_mats_t, wrapper.rot_mats, w_mode, kv_mode,
        )
    return F.rms_norm(h, (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)


def _forward_one_layer(
    wrapper: v2.QATFalconV2,
    h: torch.Tensor,
    layer_idx: int,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    prompt_len: int,
    prefill_mask,
    decode_mask,
) -> torch.Tensor:
    layer = wrapper.model.layers[str(layer_idx)]
    a, f = layer.attention, layer.feed_forward
    kv_mode = 2 if layer_idx in wrapper.kv_q8_layers else 1
    w_mode = wrapper.weight_modes[layer_idx]
    return tq._compiled_student_layer_split(
        h, a.wqkv.weight, a.wo.weight, a.sinks, f.w13.weight, f.w2.weight,
        cos_all, sin_all, prompt_len, prefill_mask, decode_mask,
        wrapper.rot_mats_t, wrapper.rot_mats, w_mode, kv_mode,
    )


@torch.no_grad()
def precompute_teacher_cache(
    teacher: v2.QATFalconV2,
    mod,
    val_pages: list[dict],
    num_mask: torch.Tensor,
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
    chunk: int = 128,
    max_gpu_cache_bytes: int = 6 * 1024**3,
) -> dict[str, dict]:
    """Run the frozen 1536px BF16 teacher ONCE per unique dev page and cache
    `t_sel`, `t_logp`, `t_p`, `t_arg`, `is_num` per chunk.
    """
    w_out = teacher.fp32_output_weight
    cache: dict[str, dict] = {}
    gpu_bytes = 0
    for item in val_pages:
        pid = item["id"]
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
        t_sel = t_h[0, t_pl - 1 : t_pl - 1 + n_y].detach()

        chunks = []
        for s in range(0, n_y, chunk):
            e = min(s + chunk, n_y)
            t_lg = F.linear(t_sel[s:e].float(), w_out).float()
            t_logp = F.log_softmax(t_lg, dim=-1)
            t_p = t_logp.exp()
            t_arg = t_lg.argmax(dim=-1)
            is_num = num_mask[t_arg]
            need_bytes = (t_logp.numel() + t_p.numel()) * 4
            if gpu_bytes + need_bytes <= max_gpu_cache_bytes:
                chunks.append((t_logp, t_p, t_arg, is_num))
                gpu_bytes += need_bytes
            else:
                chunks.append((t_logp.cpu(), t_p.cpu(), t_arg, is_num))
        cache[pid] = {
            "t_sel": t_sel,
            "n_y": n_y,
            "chunks": chunks,
        }
    return cache


@torch.no_grad()
def prepare_student_views(
    mod,
    freqs_cis: torch.Tensor,
    freqs_cis_golden: torch.Tensor,
    val_by_view: dict[str, list[dict]],
    views: tuple[str, ...],
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
) -> dict[str, list[dict]]:
    """Precompute student tokens, valid_patches, RoPE `(cos, sin)`, and block masks once."""
    prepared: dict[str, list[dict]] = {}
    for vn in views:
        entries = []
        for item in val_by_view[vn]:
            src = item["t_view"] if (item["same_view"] or item["s_view"] is None) else item["s_view"]
            s_tok = src["tokens"].to(device)
            s_pt = src["pos_t"].to(device)
            s_phw = src["pos_hw"].to(device)
            s_vp = src["valid_patches"].to(device)
            s_pl = src["prompt_len"]
            s_cos, s_sin = tq.precompute_rope_real(mod, freqs_cis, freqs_cis_golden, s_pt, s_phw)
            s_gl = s_tok.shape[1] - s_pl
            s_pm = tq.make_prefill_mask(s_tok[0, :s_pl], img_cls_id, img_end_id, device)
            s_dm = tq.make_decode_mask(s_pl, s_gl, device)
            entries.append({
                "id": item["id"],
                "n_y": item["n_y"],
                "s_tok": s_tok,
                "s_vp": s_vp,
                "s_pl": s_pl,
                "s_cos": s_cos,
                "s_sin": s_sin,
                "s_pm": s_pm,
                "s_dm": s_dm,
            })
        prepared[vn] = entries
    return prepared


@torch.no_grad()
def score_student_hidden_against_cache(
    s_sel: torch.Tensor,
    w_out: torch.Tensor,
    t_entry: dict,
    device: torch.device,
    chunk: int = 128,
) -> tuple[float, int, int, int, int, int]:
    """Return `(fkl_sum, all_toks, dec_flips, dec_toks, num_flips, num_toks)` matching `eval_v4_views`."""
    n_y = t_entry["n_y"]
    fkl_sum = 0.0
    dec_flips = 0
    dec_toks = 0
    num_flips = 0
    num_toks = 0
    for c_idx, s in enumerate(range(0, n_y, chunk)):
        e = min(s + chunk, n_y)
        t_logp_c, t_p_c, t_arg_c, is_num_c = t_entry["chunks"][c_idx]
        if t_logp_c.device != device:
            t_logp_c = t_logp_c.to(device, non_blocking=True)
            t_p_c = t_p_c.to(device, non_blocking=True)
        s_lg = F.linear(s_sel[s:e].float(), w_out).float()
        s_logp = F.log_softmax(s_lg, dim=-1)
        fkl_tok = (t_p_c * (t_logp_c - s_logp)).sum(dim=-1)
        fkl_sum += float(fkl_tok.sum().item())

        if e > 1:
            start_dec = 1 if s == 0 else 0
            diff = s_lg[start_dec:].argmax(dim=-1) != t_arg_c[start_dec:]
            is_num_dec = is_num_c[start_dec:]
            dec_flips += int(diff.sum().item())
            dec_toks += int(diff.numel())
            num_flips += int((diff & is_num_dec).sum().item())
            num_toks += int(is_num_dec.sum().item())
    return fkl_sum, n_y, dec_flips, dec_toks, num_flips, num_toks


@torch.no_grad()
def eval_prepared_views(
    student: v2.QATFalconV2,
    w_out: torch.Tensor,
    prepared_views: dict[str, list[dict]],
    views: tuple[str, ...],
    teacher_cache: dict[str, dict],
    device: torch.device,
) -> dict:
    """Evaluate `student` on precomputed `prepared_views` against `teacher_cache`."""
    student.eval()
    per_view = {}
    for vn in views:
        fkl_tot = 0.0
        all_toks = 0
        dec_flips = 0
        dec_toks = 0
        num_flips = 0
        num_toks = 0
        for ent in prepared_views[vn]:
            h0 = _embed_student_view(student, ent["s_tok"], ent["s_vp"])
            s_h = _forward_from_layer(
                student, h0, 0, ent["s_cos"], ent["s_sin"], ent["s_pl"], ent["s_pm"], ent["s_dm"]
            )
            s_sel = s_h[0, ent["s_pl"] - 1 : ent["s_pl"] - 1 + ent["n_y"]]
            fk, nt, dfl, dn, nfl, ntn = score_student_hidden_against_cache(
                s_sel, w_out, teacher_cache[ent["id"]], device
            )
            fkl_tot += fk
            all_toks += nt
            dec_flips += dfl
            dec_toks += dn
            num_flips += nfl
            num_toks += ntn
        per_view[vn] = {
            "kl": fkl_tot / max(all_toks, 1),
            "dec_flip": 100.0 * dec_flips / max(dec_toks, 1),
            "num_flip": 100.0 * num_flips / max(num_toks, 1),
        }
    mean_kl = sum(per_view[vn]["kl"] for vn in views) / len(views)
    mean_df = sum(per_view[vn]["dec_flip"] for vn in views) / len(views)
    mean_nf = sum(per_view[vn]["num_flip"] for vn in views) / len(views)
    return {
        "mean_kl": mean_kl,
        "mean_df": mean_df,
        "mean_nf": mean_nf,
        "score": mean_df + 0.5 * mean_nf,
        "views": per_view,
    }


def build_candidate_masks(
    per_matrix: list[dict],
    all_matrices: set[str],
    v4_base_set: set[str],
    v4_base_delta_mb: float,
) -> dict[str, set[str]]:
    """Build the 4 candidate W8 masks from ranked `per_matrix` sensitivity results."""
    ranked = sorted(per_matrix, key=lambda x: x["efficiency"], reverse=True)

    def greedy_fill(initial: set[str], extra_budget_mb: float, exclude: set[str] = frozenset()) -> set[str]:
        chosen = set(initial)
        used = 0.0
        for row in ranked:
            name = row["name"]
            if name in chosen or name in exclude or row["efficiency"] <= 0.0:
                continue
            if used + row["delta_mb"] <= extra_budget_mb + 1e-9:
                chosen.add(name)
                used += row["delta_mb"]
        return chosen

    v5_plus6mb = greedy_fill(v4_base_set, 6.5)
    v5_plus10mb = greedy_fill(v4_base_set, 10.0)
    v5_knapsack_equal = greedy_fill(set(), v4_base_delta_mb + 0.5)
    assert v5_plus6mb <= all_matrices and v5_plus10mb <= all_matrices and v5_knapsack_equal <= all_matrices
    return {
        "v4_base": set(v4_base_set),
        "v5_plus6mb": v5_plus6mb,
        "v5_plus10mb": v5_plus10mb,
        "v5_knapsack_equal": v5_knapsack_equal,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--student", type=pathlib.Path, required=True, help="Path to student FP32 checkpoint safetensors")
    p.add_argument("--index", type=pathlib.Path, required=True, help="Path to JSONL evaluation/training index")
    p.add_argument("--out", type=pathlib.Path, required=True, help="Output JSON path for matrix sensitivity report")
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--phase1-pages", type=int, default=16)
    p.add_argument("--max-total-tokens", type=int, default=12288)
    p.add_argument("--max-gen-tokens", type=int, default=3072)
    p.add_argument("--require-gpu-substr", type=str, default=None, help="Optional required substring in active CUDA device name")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    if args.require_gpu_substr and args.require_gpu_substr not in dev_name:
        raise RuntimeError(f"Active CUDA device {dev_name!r} does not match --require-gpu-substr={args.require_gpu_substr!r}")
    print(f"[sweep] active CUDA device: {dev_name}", flush=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._inductor.config.triton.cudagraphs = False
    torch._dynamo.config.recompile_limit = 64

    t_start = time.time()
    print(f"[sweep] student={args.student} index={args.index} out={args.out}", flush=True)

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    config._name_or_path = str(args.model_dir.resolve())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)
    num_mask = v4.build_numeric_vocab_mask(tokenizer, config.vocab_size, device)

    # Load frozen BF16 teacher + FP32 LM head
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

    # Exact 32 internal dev pages (strictly disjoint from training and held-out eval)
    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    _, val_records = paired_split(records, args.val_pages, 20261135)
    print(f"[sweep] loaded {len(val_records)} internal dev pages", flush=True)

    val_by_view = {}
    for vn in PHASE2_VIEWS:
        vds = v4.AdaptiveMultiViewDataset(
            val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, fixed_view=vn, aug_prob=0.0
        )
        val_by_view[vn] = [x for i in range(len(vds)) if (x := vds[i]) is not None]
    print(f"[sweep] built adaptive views ({len(val_by_view['1536'])} pages/view) in {time.time() - t_start:.1f}s", flush=True)

    # Precompute teacher outputs once, then offload teacher body weights from GPU
    t0 = time.time()
    teacher_cache = precompute_teacher_cache(
        teacher, mod, val_by_view["1536"], num_mask, config.image_cls_token_id, config.img_end_id, device
    )
    t_model.cpu()
    del t_model, source
    torch.cuda.empty_cache()
    print(f"[sweep] cached teacher outputs for {len(teacher_cache)} pages in {time.time() - t0:.1f}s", flush=True)

    # Load student weights
    s_src = load_file(str(args.student))
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(s_src, strict=True, assign=True)
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
        param.requires_grad_(False)
    s_model.freqs_cis_golden = s_src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.eval()
    student = v2.QATFalconV2(s_model, mod, set(), set(), rot_mats, lsq=None, is_teacher=False).eval()

    # Precompute Phase 2 student views (Phase 1 slices the first `phase1_pages` of each view)
    prepared_p2 = prepare_student_views(
        mod, s_model.freqs_cis, s_model.freqs_cis_golden, val_by_view, PHASE2_VIEWS,
        config.image_cls_token_id, config.img_end_id, device,
    )
    p1_ids = {ent["id"] for ent in prepared_p2["1536"][: args.phase1_pages]}
    prepared_p1 = {
        vn: [ent for ent in prepared_p2[vn] if ent["id"] in p1_ids]
        for vn in PHASE1_VIEWS
    }
    p1_n_views = sum(len(prepared_p1[vn]) for vn in PHASE1_VIEWS)
    print(f"[sweep] Phase 1: {len(p1_ids)} pages x {len(PHASE1_VIEWS)} views = {p1_n_views} views", flush=True)

    all_matrices = v2.matrix_policy(config.n_layers, set(range(config.n_layers)))
    v4_base_set = v2.matrix_policy(config.n_layers, {5, 6, 7, 8})
    v4_base_delta_mb = sum(matrix_delta_mb(s_model, m)[1] for m in v4_base_set)

    # Phase 1 baselines: all-W8, all-W4, v4-base
    set_w8_matrices(student, all_matrices)
    p1_all_w8 = eval_prepared_views(student, fp32_out, prepared_p1, PHASE1_VIEWS, teacher_cache, device)
    print(f"[phase1] all-W8  : df={p1_all_w8['mean_df']:.3f}% nf={p1_all_w8['mean_nf']:.3f}% kl={p1_all_w8['mean_kl']:.5f}", flush=True)

    set_w8_matrices(student, set())
    p1_all_w4 = eval_prepared_views(student, fp32_out, prepared_p1, PHASE1_VIEWS, teacher_cache, device)
    print(f"[phase1] all-W4  : df={p1_all_w4['mean_df']:.3f}% nf={p1_all_w4['mean_nf']:.3f}% kl={p1_all_w4['mean_kl']:.5f}", flush=True)

    set_w8_matrices(student, v4_base_set)
    p1_v4_base = eval_prepared_views(student, fp32_out, prepared_p1, PHASE1_VIEWS, teacher_cache, device)
    print(f"[phase1] v4-base : df={p1_v4_base['mean_df']:.3f}% nf={p1_v4_base['mean_nf']:.3f}% kl={p1_v4_base['mean_kl']:.5f}", flush=True)

    # Phase 1 single-matrix sensitivity sweep on top of `v4_base`:
    # For m in v4_base (layers 5..8): cost of demoting m from W8 -> W4 (`v4_base - {m}` vs `v4_base`).
    # For m outside v4_base: gain of promoting m from W4 -> W8 (`v4_base` vs `v4_base | {m}`).
    set_w8_matrices(student, v4_base_set)
    h_cur = {
        (vn, idx): _embed_student_view(student, ent["s_tok"], ent["s_vp"])
        for vn in PHASE1_VIEWS
        for idx, ent in enumerate(prepared_p1[vn])
    }

    per_matrix: list[dict] = []
    t_p1 = time.time()
    for i in range(config.n_layers):
        for proj in v2.BODY_MATRIX_NAMES:
            m_name = f"layers.{i}.{proj}"
            m_params, delta_mb = matrix_delta_mb(s_model, m_name)
            in_base = m_name in v4_base_set
            trial_set = (v4_base_set - {m_name}) if in_base else (v4_base_set | {m_name})
            set_w8_matrices(student, trial_set)

            per_view = {}
            for vn in PHASE1_VIEWS:
                fkl_tot = 0.0
                all_toks = 0
                dec_flips = 0
                dec_toks = 0
                num_flips = 0
                num_toks = 0
                for idx, ent in enumerate(prepared_p1[vn]):
                    s_h = _forward_from_layer(
                        student, h_cur[(vn, idx)], i, ent["s_cos"], ent["s_sin"],
                        ent["s_pl"], ent["s_pm"], ent["s_dm"],
                    )
                    s_sel = s_h[0, ent["s_pl"] - 1 : ent["s_pl"] - 1 + ent["n_y"]]
                    fk, nt, dfl, dn, nfl, ntn = score_student_hidden_against_cache(
                        s_sel, fp32_out, teacher_cache[ent["id"]], device
                    )
                    fkl_tot += fk
                    all_toks += nt
                    dec_flips += dfl
                    dec_toks += dn
                    num_flips += nfl
                    num_toks += ntn
                per_view[vn] = {
                    "kl": fkl_tot / max(all_toks, 1),
                    "dec_flip": 100.0 * dec_flips / max(dec_toks, 1),
                    "num_flip": 100.0 * num_flips / max(num_toks, 1),
                }

            mean_kl = sum(per_view[vn]["kl"] for vn in PHASE1_VIEWS) / len(PHASE1_VIEWS)
            mean_df = sum(per_view[vn]["dec_flip"] for vn in PHASE1_VIEWS) / len(PHASE1_VIEWS)
            mean_nf = sum(per_view[vn]["num_flip"] for vn in PHASE1_VIEWS) / len(PHASE1_VIEWS)

            # Positive cost = W8 is better than W4 for this matrix on top of v4_base!
            if in_base:
                fkl_cost = mean_kl - p1_v4_base["mean_kl"]
                dec_flip_cost = mean_df - p1_v4_base["mean_df"]
                num_flip_cost = mean_nf - p1_v4_base["mean_nf"]
            else:
                fkl_cost = p1_v4_base["mean_kl"] - mean_kl
                dec_flip_cost = p1_v4_base["mean_df"] - mean_df
                num_flip_cost = p1_v4_base["mean_nf"] - mean_nf
            efficiency = (fkl_cost + 0.015 * num_flip_cost + 0.005 * dec_flip_cost) / delta_mb

            per_matrix.append({
                "name": m_name,
                "layer": i,
                "proj": proj,
                "in_v4_base": in_base,
                "params": m_params,
                "delta_mb": delta_mb,
                "fkl": mean_kl,
                "dec_flip": mean_df,
                "num_flip": mean_nf,
                "fkl_cost": fkl_cost,
                "dec_flip_cost": dec_flip_cost,
                "num_flip_cost": num_flip_cost,
                "efficiency": efficiency,
            })

        # Advance prefix hidden state through layer `i` in exact `v4_base` mode
        if i + 1 < config.n_layers:
            set_w8_matrices(student, v4_base_set)
            for vn in PHASE1_VIEWS:
                for idx, ent in enumerate(prepared_p1[vn]):
                    h_cur[(vn, idx)] = _forward_one_layer(
                        student, h_cur[(vn, idx)], i, ent["s_cos"], ent["s_sin"],
                        ent["s_pl"], ent["s_pm"], ent["s_dm"],
                    )
        print(f"[phase1] finished layer {i:2d}/21 ({time.time() - t_p1:.1f}s elapsed)", flush=True)

    del h_cur
    torch.cuda.empty_cache()

    per_matrix_sorted = sorted(per_matrix, key=lambda r: r["efficiency"], reverse=True)
    print("\n[phase1] Top 20 most W8-valuable matrices by efficiency:", flush=True)
    for rank, row in enumerate(per_matrix_sorted[:20], 1):
        print(
            f"  {rank:2d}. {row['name']:28s} dMB={row['delta_mb']:.3f} "
            f"fkl+={row['fkl_cost']:+.5f} df+={row['dec_flip_cost']:+.3f}% "
            f"nf+={row['num_flip_cost']:+.3f}% eff={row['efficiency']:+.5f}",
            flush=True,
        )

    # Phase 2 candidate evaluation on ALL 32 dev pages x 5 VAL_VIEWS
    candidate_masks = build_candidate_masks(per_matrix_sorted, all_matrices, v4_base_set, v4_base_delta_mb)
    candidates_out = {}
    print(f"\n[phase2] Evaluating 4 candidates on {len(prepared_p2['1536'])} pages x {len(PHASE2_VIEWS)} views:", flush=True)
    for arm_name, w8_set in candidate_masks.items():
        set_w8_matrices(student, w8_set)
        res = eval_prepared_views(student, fp32_out, prepared_p2, PHASE2_VIEWS, teacher_cache, device)
        delta_mb = sum(matrix_delta_mb(s_model, m)[1] for m in w8_set)
        extra_mb = delta_mb - v4_base_delta_mb
        candidates_out[arm_name] = {
            "w8_matrices": sorted(w8_set),
            "n_w8": len(w8_set),
            "delta_mb": delta_mb,
            "extra_mb_over_v4": extra_mb,
            **res,
        }
        vstr = " | ".join(
            f"{vn}: df={res['views'][vn]['dec_flip']:.2f}% nf={res['views'][vn]['num_flip']:.2f}%"
            for vn in PHASE2_VIEWS
        )
        print(
            f"  [{arm_name:18s}] n_w8={len(w8_set):2d} (+{extra_mb:+.2f} MiB) "
            f"score={res['score']:.3f} (df={res['mean_df']:.3f}% nf={res['mean_nf']:.3f}% kl={res['mean_kl']:.5f}) | {vstr}",
            flush=True,
        )

    v4_score = candidates_out["v4_base"]["score"]
    recommended_arm = "v4_base"
    best_extra_score = v4_score
    for arm_name in ("v5_plus6mb", "v5_plus10mb"):
        if candidates_out[arm_name]["score"] < best_extra_score:
            best_extra_score = candidates_out[arm_name]["score"]
            recommended_arm = arm_name

    report = {
        "student": str(args.student),
        "phase1_pages": len(p1_ids),
        "phase1_views": list(PHASE1_VIEWS),
        "phase2_pages": len(prepared_p2["1536"]),
        "phase2_views": list(PHASE2_VIEWS),
        "baselines": {
            "all_w8": p1_all_w8,
            "all_w4": p1_all_w4,
            "v4_base": p1_v4_base,
        },
        "per_matrix": per_matrix_sorted,
        "candidates": candidates_out,
        "recommended_arm": recommended_arm,
        "recommended_w8_matrices": candidates_out[recommended_arm]["w8_matrices"],
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[sweep] DONE in {time.time() - t_start:.1f}s -> recommended_arm={recommended_arm} "
        f"({len(report['recommended_w8_matrices'])} W8 matrices) saved to {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
