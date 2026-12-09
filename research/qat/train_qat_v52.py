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
from functools import partial
import io
import json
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
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.page_files import file_sha256  # noqa: E402
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
import research.qat.train_qat_v5 as v5  # noqa: E402
import research.qat.train_qat_v51_longctx as v51  # noqa: E402
from research.qat.crop_views import margin_box_adaptive  # noqa: E402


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
    return tq.maybe_augment_camera(img, 1.0)


class AdaptiveMultiViewV52Dataset(v4.AdaptiveMultiViewDataset):
    views = V52_NAMES
    view_probs = V52_PROBS
    view_specs = V52_BY_NAME
    build_student_image = staticmethod(partial(v4.crop_first_student_image, crop_detector=margin_box_adaptive))
    augment_image = staticmethod(maybe_augment_scan_and_camera)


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
        t_h, _ = v2.forward_sparse_hidden_and_feats(teacher, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, ())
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
            s_h, _ = v2.forward_sparse_hidden_and_feats(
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

    # Frozen BF16 teacher with exact FP32 LM head
    source_sha256 = file_sha256(args.model_dir / "model.safetensors")
    source = load_file(str(args.model_dir / "model.safetensors"))
    fp32_out = source["output.weight"].float().to(device)
    bf16_round_out = fp32_out.bfloat16().float()
    t_model = tq.load_frozen_bf16_teacher_model(mod, config, source, device)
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

    student = v2.QATFalconV2(
        s_model, mod, w8_layers, kv_q8_layers, rot_mats, lsq=None, is_teacher=False, w8_matrices=w8_matrices
    ).train()
    student.bf16_output_weight = bf16_round_out

    v51.train_long_context(
        args, student, teacher, tokenizer, num_mask, (eos_id, eoq_id), source_sha256,
        dataset=AdaptiveMultiViewV52Dataset, bf16_student_head=True, dev_pages=None,
        checkpoint_meta={
            "kv_q8_layers": ",".join(map(str, sorted(student.kv_q8_layers))),
            "mode": "v52-cpu-agnostic-kvq8-bf16head-scansafe-final-eos",
        },
        loss_options=dict(final_stop_boost=args.final_eos_boost, premature_stop_w=args.premature_stop_w),
    )


if __name__ == "__main__":
    main()
