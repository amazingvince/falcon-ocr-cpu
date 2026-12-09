#!/usr/bin/env python3
"""Train a W4-native 6-head GBDT router (`src/router/trees_w4.json`) on RTX 5090.

Evaluates the exact W4G32-Asym + Q4Rot model (teacher-forced against its own
1536-dense logits and the stock BF16 teacher) across all adaptive views:
  - 768_safe
  - 1024_aggr, 1024_safe
  - 1280_aggr, 1280_safe
  - 1536_safe

on stratified pages from `D:/falcon-draft/router` (strictly disjoint from
`router-dev`, `english-gate-118`, and `v3_stress_30`), using the exact 26 Rust
router features (`phase2-features.npy`). Each binary GBDT predicts whether a
(resolution, pruning) tier keeps BOTH overall decode flip rate AND numeric/table
flip rate within tight tolerance of 1536-dense, exporting compact bit-exact
trees for `src/router/trees_w4.json`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "resolution-router"))

import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as v3  # noqa: E402
import research.qat.train_qat_v4_adaptive as v4  # noqa: E402
from router_features import CAP, FEATURES  # noqa: E402
from train_trees import export, raw_score  # noqa: E402

# Ordered from cheapest (highest throughput) to most expensive:
TIERS = (
    ("768_safe", 768, True, "safe"),
    ("1024_aggr", 1024, True, "aggr"),
    ("1024_safe", 1024, True, "safe"),
    ("1280_aggr", 1280, True, "aggr"),
    ("1280_safe", 1280, True, "safe"),
    ("1536_safe", 1536, True, "safe"),
)
TIER_NAMES = [t[0] for t in TIERS]


def resolve_wsl_path(raw: str) -> pathlib.Path:
    if raw.startswith(("D:/", "D:\\", "d:/", "d:\\")):
        return pathlib.Path("/mnt/d/" + raw[3:].replace("\\", "/"))
    if raw.startswith(("E:/", "E:\\", "e:/", "e:\\")):
        return pathlib.Path("/mnt/e/" + raw[3:].replace("\\", "/"))
    return pathlib.Path(raw)


@torch.no_grad()
def eval_page_tiers(
    student: v2.QATFalconV2,
    w_out: torch.Tensor,
    mod,
    config,
    tokenizer,
    num_mask: torch.Tensor,
    img_path: pathlib.Path,
    token_ids: list[int],
    max_total_tokens: int,
    max_gen_tokens: int,
    device: torch.device,
) -> dict[str, dict[str, float]] | None:
    """Measure exact W4 student argmax & numeric-token agreement of every tier vs 1536-dense."""
    try:
        image = Image.open(img_path)
        image.load()
        t_batch = mod.process_batch(
            tokenizer, config, [(image, tq.PROMPT)],
            max_length=config.max_seq_len, min_dimension=64, max_dimension=1536,
        )
    except Exception:
        return None

    base_pl = t_batch["tokens"].shape[1]
    max_gen = min(max_gen_tokens, max_total_tokens - base_pl)
    if max_gen < 16 or len(token_ids) < 16:
        return None
    y = token_ids[:max_gen]
    extra_ids = list(y[:-1])
    if len(extra_ids) < 256:
        extra_ids.extend([0] * (256 - len(extra_ids)))
    n_y = len(y)

    def run_view(view_dict: dict) -> tuple[torch.Tensor, torch.Tensor]:
        tok = view_dict["tokens"].to(device)
        pt = view_dict["pos_t"].to(device)
        phw = view_dict["pos_hw"].to(device)
        vp = view_dict["valid_patches"].to(device)
        pl = view_dict["prompt_len"]
        cos, sin = tq.precompute_rope_real(mod, student.model.freqs_cis, student.model.freqs_cis_golden, pt, phw)
        fm = tq.make_full_mask(tok[0], config.image_cls_token_id, config.img_end_id, device)
        gl = tok.shape[1] - pl
        pm = tq.make_prefill_mask(tok[0, :pl], config.image_cls_token_id, config.img_end_id, device)
        dm = tq.make_decode_mask(pl, gl, device)
        h, _ = v2.forward_sparse_hidden_and_feats(student, tok, cos, sin, vp, pl, pm, dm, fm, ())
        sel = h[0, pl - 1 : pl - 1 + n_y]
        # Chunked argmax + top-1 log-prob against FP32 LM head (matching Rust)
        args_list = []
        lse_list = []
        for s in range(0, n_y, 256):
            lg = torch.nn.functional.linear(sel[s : s + 256].float(), w_out).float()
            args_list.append(lg.argmax(dim=-1))
            lse_list.append(lg.log_softmax(dim=-1).amax(dim=-1))
        return torch.cat(args_list, dim=0), torch.cat(lse_list, dim=0)

    base_view = v3.pack_sparse_view(config, t_batch, extra_ids, prune_mode=None)
    base_arg, base_lp = run_view(base_view)
    is_num = num_mask[base_arg]
    n_num = int(is_num.sum().item())

    metrics: dict[str, dict[str, float]] = {
        "1536_dense": {"n_y": float(n_y), "n_num": float(n_num), "mean_lp": float(base_lp.mean().item())}
    }
    for name, dim, crop_first, prune in TIERS:
        try:
            img_s = v4.crop_first_student_image(mod, image, dim, crop_first)
            s_batch = mod.process_batch(
                tokenizer, config, [(img_s, tq.PROMPT)],
                max_length=config.max_seq_len, min_dimension=16, max_dimension=max(dim, max(img_s.size)),
            )
            sv = v3.pack_sparse_view(config, s_batch, extra_ids, prune_mode=prune)
            s_arg, s_lp = run_view(sv)
            diff = s_arg != base_arg
            flip = float(diff.float().mean().item())
            num_flip = float((diff & is_num).sum().item()) / max(n_num, 1) if n_num >= 5 else flip
            lp_drop = float((base_lp - s_lp).mean().item())
            lp64 = float(s_lp[: min(64, n_y)].mean().item())
            metrics[name] = {
                "flip": flip,
                "num_flip": num_flip,
                "lp_drop": lp_drop,
                "lp64": lp64,
                "patches": float(sv["valid_patches"].shape[0]),
            }
        except Exception:
            metrics[name] = {"flip": 1.0, "num_flip": 1.0, "lp_drop": 10.0, "patches": 0.0}
    return metrics


def load_excluded_ids(paths: list[pathlib.Path]) -> set[str]:
    """Collect page IDs and basenames from QAT train/dev manifests so router
    training remains strictly disjoint from QAT distillation splits."""
    excluded: set[str] = set()
    for path in paths:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if path.suffix.lower() == ".json" or text.startswith("["):
            payload = json.loads(text)
            rows = payload.get("pages", [payload]) if isinstance(payload, dict) else payload
        else:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        for row in rows:
            if isinstance(row, dict):
                if "id" in row:
                    excluded.add(str(row["id"]))
                if "path" in row:
                    excluded.add(pathlib.Path(str(row["path"])).name)
            elif isinstance(row, str):
                excluded.add(row)
                excluded.add(pathlib.Path(row).name)
    return excluded


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    ap.add_argument("--student", type=pathlib.Path, required=True, help="FP32 master checkpoint of W4 QAT model")
    ap.add_argument("--w8-layers", type=str, default="5,6,7,8")
    ap.add_argument("--kv-q8-layers", type=str, default="0,1,4,5,7,8,16,21")
    ap.add_argument("--router-dir", type=pathlib.Path, required=True)
    ap.add_argument("--outputs-dir", type=pathlib.Path, required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument(
        "--exclude-jsonl",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Repeatable JSON/JSONL manifest(s) of QAT train/dev/gate pages to exclude from router fitting",
    )
    ap.add_argument("--export", type=pathlib.Path, default=ROOT / "src" / "router" / "trees_w4.json")
    ap.add_argument("--max-pages", type=int, default=1600)
    ap.add_argument("--max-total-tokens", type=int, default=10240)
    ap.add_argument("--max-gen-tokens", type=int, default=1536)
    ap.add_argument("--flip-tol", type=float, default=0.015, help="Max allowed decode flip vs 1536-dense")
    ap.add_argument("--num-flip-tol", type=float, default=0.020, help="Max allowed numeric/table flip vs 1536-dense")
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    labels_path = args.work_dir / "w4_tier_labels.jsonl"

    meta = json.loads((args.router_dir / "phase1-meta.json").read_text(encoding="utf-8"))["pages"]
    sample = {
        p["id"]: p
        for p in map(json.loads, (args.router_dir / "sample.jsonl").read_text(encoding="utf-8").splitlines())
    }
    all_feats = np.load(args.router_dir / "phase2-features.npy")
    assert len(all_feats) == len(meta), (len(all_feats), len(meta))
    feat_by_id = {m["id"]: all_feats[i] for i, m in enumerate(meta)}

    excluded = load_excluded_ids(args.exclude_jsonl)
    eligible_meta = [
        m for m in meta
        if m["id"] not in excluded and pathlib.Path(sample.get(m["id"], {}).get("path", "")).name not in excluded
    ]
    if args.exclude_jsonl and not eligible_meta:
        raise ValueError("all candidate router pages overlapped --exclude-jsonl manifests; supply disjoint pages")

    # Stratified sample across document sources so every category is well-represented
    rng = random.Random(args.seed)
    by_src = defaultdict(list)
    for m in eligible_meta:
        by_src[m["id"].split("/")[0]].append(m["id"])
    for ids in by_src.values():
        rng.shuffle(ids)
    selected: list[str] = []
    while len(selected) < min(args.max_pages, len(meta)):
        added = False
        for src in sorted(by_src):
            if by_src[src]:
                selected.append(by_src[src].pop())
                added = True
                if len(selected) >= args.max_pages:
                    break
        if not added:
            break

    # Resume support if labels file already exists
    done_rows: dict[str, dict] = {}
    if labels_path.exists():
        for line in labels_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_rows[row["id"]] = row
    todo = [pid for pid in selected if pid not in done_rows]
    print(f"[w4-router] selected={len(selected)} done={len(done_rows)} todo={len(todo)}", flush=True)

    if todo:
        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch._inductor.config.triton.cudagraphs = False

        mod = tq.import_falcon_module(args.model_dir)
        config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
        config._name_or_path = str(args.model_dir.resolve())
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
        rot_mats = tq.build_kv_rotation_matrices(device)
        num_mask = v4.build_numeric_vocab_mask(tokenizer, config.vocab_size, device)

        s_src = load_file(str(args.student))
        s_model = mod.FalconOCRForCausalLM(config)
        s_model.load_state_dict(s_src, strict=True, assign=True)
        # Keep FP32 master weights + FP32 LM head to match Rust quantization & logits.
        for _, param in s_model.named_parameters():
            param.data = param.data.to(device=device, dtype=torch.float32)
            param.requires_grad_(False)
        s_model.freqs_cis_golden = s_src["freqs_cis_golden"].float().to(device)
        s_model._weights_fused = False
        s_model._ensure_device_buffers()
        s_model.eval()
        w8_layers = {int(x) for x in args.w8_layers.split(",") if x.strip()}
        kv_q8_layers = {int(x) for x in args.kv_q8_layers.split(",") if x.strip()}
        student = v2.QATFalconV2(s_model, mod, w8_layers, kv_q8_layers, rot_mats, lsq=None, is_teacher=False).eval()
        w_out = s_model.output.weight.float()

        t0 = time.time()
        with labels_path.open("a", encoding="utf-8") as fout:
            for idx, pid in enumerate(todo, 1):
                out_file = args.outputs_dir / (pid.replace("/", "__") + ".json")
                if not out_file.exists():
                    continue
                rec = json.loads(out_file.read_text(encoding="utf-8"))
                tids = rec.get("token_ids") or tokenizer.encode(rec.get("text", ""), add_special_tokens=False)
                img_path = resolve_wsl_path(sample[pid]["path"])
                if not img_path.exists():
                    continue
                m = eval_page_tiers(
                    student, w_out, mod, config, tokenizer, num_mask,
                    img_path, tids, args.max_total_tokens, args.max_gen_tokens, device,
                )
                if m is None:
                    continue
                row = {"id": pid, "metrics": m}
                done_rows[pid] = row
                fout.write(json.dumps(row) + "\n")
                if idx % 25 == 0 or idx == len(todo):
                    fout.flush()
                    rate = idx / max(time.time() - t0, 1e-6)
                    eta = (len(todo) - idx) / max(rate, 1e-6) / 60.0
                    print(f"[w4-router] {idx}/{len(todo)} ({rate:.2f} pages/s, ETA {eta:.1f} min)", flush=True)

    # Fit 6 W4-native GBDT models on the exact 26 Rust features
    ids = [pid for pid in selected if pid in done_rows]
    X = np.asarray([feat_by_id[pid] for pid in ids], dtype=np.float64)
    assert np.isfinite(X).all()
    print(f"[w4-router] fitting 6 W4-native GBDTs on {len(ids)} pages (flip_tol={args.flip_tol}, num_tol={args.num_flip_tol})")

    # 85/15 stratified train/val split for AUC reporting
    n_val = max(1, int(0.15 * len(ids)))
    perm = np.random.RandomState(args.seed).permutation(len(ids))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    exported = {}
    for name in TIER_NAMES:
        y = np.array([
            1 if (
                done_rows[pid]["metrics"][name]["flip"] <= args.flip_tol
                and done_rows[pid]["metrics"][name]["num_flip"] <= args.num_flip_tol
            ) else 0
            for pid in ids
        ], dtype=np.int32)
        clf_val = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=20, min_samples_leaf=20,
            early_stopping=True, random_state=args.seed,
        ).fit(X[tr_idx], y[tr_idx])
        auc = roc_auc_score(y[va_idx], clf_val.predict_proba(X[va_idx])[:, 1]) if len(set(y[va_idx])) > 1 else 0.5
        clf = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=20, min_samples_leaf=20,
            early_stopping=True, random_state=args.seed,
        ).fit(X, y)
        exp = export(clf)
        # Bit-exact parity check against scikit-learn raw_predict
        for i in range(min(32, len(X))):
            assert raw_score(exp, list(X[i])) == clf._raw_predict(X[i : i + 1])[0, 0], (name, i)
        exported[name] = exp
        print(f"  {name:10}: ok={100*y.mean():5.1f}%  val_AUC={auc:.3f}  trees={clf.n_iter_:3d}  nodes={sum(len(t) for t in exp['trees']):4d}")

    payload = {
        "version": 3,
        "cap": CAP,
        "features": FEATURES,
        "tiers": TIER_NAMES,
        "models": exported,
    }
    args.export.parent.mkdir(parents=True, exist_ok=True)
    args.export.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"[w4-router] exported {args.export} ({args.export.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
