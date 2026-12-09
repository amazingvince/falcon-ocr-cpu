#!/usr/bin/env python3
"""Stage 3: Fast, audited EAGLE-3 Draft Head fine-tuning against the QAT (W4G32-Asym + Q4Rot) student.

The verifier provides full-vocabulary greedy IDs on transcript prefixes. The KL
term uses its conditional distribution over the draft vocabulary. Validation
uses the deployment weight grid and reports teacher-forced chain acceptance.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import random
import sys
import time

import einops as E
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "draft-head" / "train"))
sys.path.insert(0, str(ROOT))

import research.qat.train_qat as tq  # noqa: E402
from research.qat.crop_views import paired_split  # noqa: E402
from research.qat import paired_run  # noqa: E402
from eagle3 import DIM, FFN, HEADS, HEAD_DIM, KV_HEADS, LAYERS, DraftHead, gated_speedups, unroll  # noqa: E402

FORMAT = "falcon-ocr-draft-head-v1"


def verifier_targets(hidden, output_weight, vocab_ids, *, need_probs, chunk_size=128):
    """Global greedy IDs and optional conditional draft probabilities, bounded in token dimension."""
    winners, probs = [], []
    for rows in hidden.split(chunk_size):
        logits = F.linear(rows.to(output_weight.dtype), output_weight)
        winners.append(logits.argmax(dim=-1))
        if need_probs:
            probs.append(logits.index_select(-1, vocab_ids).float().softmax(dim=-1).to(torch.bfloat16))
    return torch.cat(winners), torch.cat(probs) if need_probs else None


@torch.no_grad()
def student_features_and_dist(
    student: tq.QATFalconWrapper,
    mod,
    item: dict,
    vocab_ids: torch.Tensor,
    output_weight: torch.Tensor,
    img_cls_id: int,
    img_end_id: int,
    device: torch.device,
    *,
    need_probs: bool = True,
    head_samples=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Runs the exact compiled fake-quantized W4G32-Asym + Q4Rot student on one page and returns:
      - `text_feats`: `(n, 3 * DIM)` FP32 concatenated layer (2, 11, 19) hidden states
      - `y_orig`: `(n,)` Long transcript tokens aligned with `text_feats`
      - `student_argmax`: `(n,)` Long student greedy argmax token IDs (full vocab)
      - `student_draft_probs`: `(n, V_draft)` BF16 softmax probabilities over `vocab_ids`
    """
    tokens = item["tokens"].to(device, non_blocking=True)
    pos_t = item["pos_t"].to(device, non_blocking=True)
    pos_hw = item["pos_hw"].to(device, non_blocking=True)
    pv = item["pixel_values"].to(device, non_blocking=True)
    pm = item["pixel_mask"].to(device, non_blocking=True)
    y_orig = item["targets"].to(device, non_blocking=True)
    pl = item["prompt_len"]
    n = y_orig.shape[0]
    gl = tokens.shape[1] - pl

    m = student.model
    c = m.config
    cos_all, sin_all = tq.precompute_rope_real(mod, m.freqs_cis, m.freqs_cis_golden, pos_t, pos_hw)
    prefill_mask = tq.make_prefill_mask(tokens[0, :pl], img_cls_id, img_end_id, device)
    decode_mask = tq.make_decode_mask(pl, gl, device)

    h = m.tok_embeddings(tokens).to(torch.bfloat16)
    pvb = pv.to(torch.bfloat16)
    pmb = pm.to(torch.bfloat16)
    patches = E.rearrange(
        pvb,
        "n (t pt) (h ph) (w pw) c -> n (t h w) (pt ph pw c)",
        pt=c.temporal_patch_size,
        ph=c.spatial_patch_size,
        pw=c.spatial_patch_size,
    )
    patch_mask = E.rearrange(
        pmb,
        "n (t pt) (h ph) (w pw) -> (n t h w) (pt ph pw)",
        pt=c.temporal_patch_size,
        ph=c.spatial_patch_size,
        pw=c.spatial_patch_size,
    ).any(dim=-1)
    valid_feats = F.linear(E.rearrange(patches, "n p c -> (n p) c")[patch_mask], m.img_projector.weight.to(torch.bfloat16))
    h = torch.masked_scatter(h, E.repeat(tokens == c.img_id, "b s -> b s d", d=h.size(-1)), valid_feats)

    captured = []
    for i in range(c.n_layers):
        l = m.layers[str(i)]
        a, f = l.attention, l.feed_forward
        h = tq._compiled_student_layer_split(
            h,
            a.wqkv.weight,
            a.wo.weight,
            a.sinks,
            f.w13.weight,
            f.w2.weight,
            cos_all,
            sin_all,
            pl,
            prefill_mask,
            decode_mask,
            student.rot_mats_t,
            student.rot_mats,
            student.w_mode,
            2 if i in student.kv_q8_layers else 1,
        )
        if i in LAYERS:
            captured.append(h[0, pl - 1 : pl - 1 + n].float())

    h_norm = F.rms_norm(h[0, pl - 1 : pl - 1 + n], (h.size(-1),), m.norm.weight.to(h.dtype), eps=c.norm_eps)
    if head_samples is not None:
        indices = torch.linspace(0, n - 1, min(n, 24), device=device).round().long()
        head_samples.append(h_norm[indices].detach().float().cpu())
    student_argmax, draft_probs = verifier_targets(h_norm, output_weight, vocab_ids, need_probs=need_probs)
    return torch.cat(captured, dim=-1), y_orig, student_argmax, draft_probs


@torch.no_grad()
def deployment_weight(weight):
    """Weight grid selected by Rust DraftHead::load for this projection."""
    if weight.shape[1] % 32 == 0:
        return tq.fake_quant_w4g32_asym(weight)
    padded = F.pad(weight, (0, (-weight.shape[1]) % 64))
    groups = padded.reshape(weight.shape[0], -1, 64)
    scales = (groups.abs().amax(-1, keepdim=True).double() / 127).float()
    codes = (groups.double() / torch.where(scales > 0, scales, 1.)).round().clamp(-127, 127)
    return (codes.float() * scales).reshape_as(padded)[:, :weight.shape[1]].contiguous()


class StraightThroughWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master, quantized):
        return quantized

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class DraftQAT(torch.nn.Module):
    """Reuse each deployed weight grid until its FP32 master is updated."""
    def __init__(self, draft):
        super().__init__()
        self.draft = draft
        self.grids = {}

    def refresh(self):
        self.grids = {f"draft.{name}.weight": deployment_weight(layer.weight)
                      for name, layer in self.draft.named_modules() if isinstance(layer, torch.nn.Linear)}

    def forward(self, feats, tokens, start, width, steps):
        return unroll(self.draft, feats, tokens, None, start, width, steps, q8_prefix=True)

    def quantized_forward(self, *args, **kwargs):
        if not self.grids:
            raise RuntimeError("refresh the deployment weight grids before unrolling")
        proxies = {name: StraightThroughWeight.apply(self.get_parameter(name), grid)
                   for name, grid in self.grids.items()}
        return torch.func.functional_call(self, proxies, args, kwargs)


@torch.no_grad()
def evaluate_draft(
    draft: DraftHead,
    val_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int,
    device: torch.device,
):
    """Per-step accuracy and verifiable accepted prefix on teacher-forced histories.

    A correct proposal that diverges from the transcript earns one acceptance.
    Later verifier logits on that branch are unavailable in the cached histories.
    """
    # Evaluate a disposable copy with the same weight quantization used by DraftHead::load.
    # Share the large frozen embedding with the training head.
    draft = copy.deepcopy(draft, {id(draft.embedding): draft.embedding}).eval()
    for layer in draft.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.weight.copy_(deployment_weight(layer.weight))
    correct = torch.zeros(steps)
    counted = torch.zeros(steps)
    accepted, confs, hits = [], [], []
    with torch.autocast(device.type, enabled=False):
        for text_feats, y_orig, student_argmax in val_cache:
            n = y_orig.shape[0]
            if n < 8:
                continue
            in_tokens = torch.cat([y_orig, torch.full((steps + 1,), -1, dtype=torch.long, device=device)])
            tg_tokens = torch.cat([student_argmax, torch.full((steps + 1,), -1, dtype=torch.long, device=device)])
            for start in range(0, n - 1, 1024):
                width = min(1024, n - 1 - start)
                logits, _ = unroll(draft, text_feats, in_tokens, None, start, width, steps, q8_prefix=True)
                window = torch.arange(start, start + width, device=device)
                ok_prev = torch.ones(width, dtype=torch.bool, device=device)
                run = torch.zeros(width, device=device)
                step_conf, step_hit = [], []
                for j, lg in enumerate(logits):
                    tg = tg_tokens[window + j + 1]
                    valid = tg >= 0
                    pred = draft.vocab_ids[lg.argmax(-1)]
                    hit = (pred == tg) & valid
                    step_conf.append(lg.float().softmax(-1).amax(-1).masked_fill(~valid, 0.))
                    # Later verifier logits are valid on this branch only while the
                    # accepted tokens also match the recorded transcript prefix.
                    step_hit.append(ok_prev & hit)
                    correct[j] += hit.sum().item()
                    counted[j] += valid.sum().item()
                    ok_prev = ok_prev & hit
                    run += ok_prev.float()
                    ok_prev = ok_prev & (tg == in_tokens[window + j + 1])
                accepted.append(run.cpu())
                confs.append(torch.stack(step_conf, 1).cpu())
                hits.append(torch.stack(step_hit, 1).cpu())
    acc = [round(x, 4) for x in (correct / counted.clamp(min=1)).tolist()]
    if not accepted:
        raise ValueError("no validation page contains enough tokens to score a draft chain")
    runs = torch.cat(accepted)
    confidences, verified = torch.cat(confs), torch.cat(hits)
    gated = gated_speedups(confidences, verified, single=5.0, rows=(1.2, 0.8), draft_ms=0.5)
    proposals = (confidences >= .45).int().cumprod(1)
    gated["confidence_0.45"] = dict(proposed_per_base=proposals.sum(1).float().mean().item(),
                                    verified_per_base=(proposals * verified).sum(1).float().mean().item())
    return acc, float(runs.mean().item()), gated


def export_safetensors(draft: DraftHead, out_path: pathlib.Path, extra_meta: dict[str, str]):
    state = {k: v.detach().cpu() for k, v in draft.state_dict().items() if k != "embedding.weight"}
    tensors = {
        name: state[name].float().contiguous()
        for name in ["fc.weight", "qkv.weight", "o.weight", "w13.weight", "w2.weight", "norm.weight"]
    }
    if "head.0.weight" in state:
        tensors["head_down.weight"] = state["head.0.weight"].float().contiguous()
        tensors["head_up.weight"] = state["head.1.weight"].float().contiguous()
    else:
        tensors["head.weight"] = state["head.weight"].float().contiguous()
    tensors["vocab_ids"] = state["vocab_ids"].to(torch.int32).contiguous()
    meta = {
        "format": FORMAT,
        "layers": ",".join(map(str, LAYERS)),
        "dim": str(DIM),
        "heads": str(HEADS),
        "kv_heads": str(KV_HEADS),
        "head_dim": str(HEAD_DIM),
        "ffn": str(FFN),
        "rope_theta": "10000",
        "norm_eps": "1e-5",
        "draft_vocab": str(len(state["vocab_ids"])),
        "image": "false",
        "acceptance_metric": "verified_teacher_forced_prefix_full_vocab_w4_draft_q8_kv",
        **extra_meta,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp = out_path.with_suffix(".partial")
    save_file(tensors, str(temp), metadata=meta)
    temp.replace(out_path)


def restore_head(state, embedding, output_weight, final_norm):
    state = dict(state)
    if "head_down.weight" in state:
        state["head.0.weight"] = state.pop("head_down.weight")
        state["head.1.weight"] = state.pop("head_up.weight")
    vocab = state["vocab_ids"].long()
    if (vocab.ndim != 1 or not len(vocab) or vocab.unique().numel() != len(vocab)
            or vocab.min() < 0 or vocab.max() >= output_weight.shape[0]):
        raise ValueError("invalid draft vocabulary")
    device = embedding.device
    draft = DraftHead(vocab.to(device), embedding, output_weight, image=False, final_norm=final_norm)
    if "head.0.weight" in state:
        rank = state["head.0.weight"].shape[0]
        if rank == 0 or rank % 64:
            raise ValueError("the deployed factorized draft head needs a positive rank divisible by 64")
        draft.head = torch.nn.Sequential(torch.nn.Linear(DIM, rank, bias=False),
                                         torch.nn.Linear(rank, len(vocab), bias=False))
    # The Rust drafter borrows the verifier embedding. Older .pt files may
    # carry the BF16 version from the original teacher.
    state["embedding.weight"] = embedding
    draft.to(device).load_state_dict(state, strict=True)
    return draft


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=pathlib.Path, default=ROOT / "artifacts" / "model")
    p.add_argument("--student", type=pathlib.Path, default=None, help="FP32 QAT student checkpoint (v1)")
    p.add_argument("--overlay", type=pathlib.Path, default=None, help="Bit-exact V1/V2 mixed W4/W8 overlay safetensors")
    p.add_argument("--init-draft", type=pathlib.Path, default=None)
    p.add_argument("--init-safetensors", type=pathlib.Path, default=None, help="Optional warm-start from exported draft-head.safetensors")
    p.add_argument("--index", type=pathlib.Path, required=True, help="JSONL training index")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--weight-qat", choices=["none", "w4g32_asym", "w4g64"], default="w4g32_asym")
    p.add_argument("--max-pages", type=int, default=4000)
    p.add_argument("--paired-views", action="store_true", help="Use both views of every training page at --max-dimension")
    p.add_argument("--draft-qat", action="store_true", help="Train the drafter on the Rust weight grids and Q8 prefix cache")
    p.add_argument("--resume-paired", action="store_true", help="Save optimizer state and resume the paired pass")
    p.add_argument("--screen-sample-views", type=int, default=0,
                   help="Save target hidden rows from this many training views and every internal validation view")
    p.add_argument("--max-dimension", type=int, default=1536)
    p.add_argument("--max-gen-tokens", type=int, default=1536)
    p.add_argument("--max-total-tokens", type=int, default=10240)
    p.add_argument("--student-dims", type=str, default="", help="Optional multi-res dims e.g. '768,1024,1536' for draft training")
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--step-decay", type=float, default=0.8)
    p.add_argument("--window", type=int, default=384)
    p.add_argument("--windows-per-page", type=int, default=3)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-only", action="store_true", help="Score the current head and write draft-validation.json")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261131)
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    torch._inductor.config.triton.cudagraphs = False

    mod = tq.import_falcon_module(args.model_dir)
    config = mod.FalconOCRConfig.from_json_file(str(args.model_dir / "config.json"))
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir.resolve()), local_files_only=True, trust_remote_code=True)
    rot_mats = tq.build_kv_rotation_matrices(device)

    # Load frozen QAT student: either bit-exact V1/V2 overlay on top of base checkpoint (fastest & exact!),
    # or FP32 student checkpoint with live weight fake-quantization.
    src_path = args.student if args.student is not None else (args.model_dir / "model.safetensors")
    if args.student and args.overlay is None:
        with safe_open(str(src_path), framework="pt") as checkpoint:
            master_meta = checkpoint.metadata() or {}
        if master_meta.get("lsq") == "true" or "w8_matrices" in master_meta or "w8_layers" in master_meta:
            sibling = src_path.with_name(src_path.name.replace("_model.safetensors", "_w4_mixed.safetensors"))
            if sibling == src_path or not sibling.is_file():
                raise ValueError("mixed/LSQ student needs its exported --overlay")
            args.overlay = sibling
    src = load_file(str(src_path))
    s_model = mod.FalconOCRForCausalLM(config)
    s_model.load_state_dict(src, strict=True, assign=True)
    metadata_path = args.overlay or src_path
    with safe_open(str(metadata_path), framework="pt") as checkpoint:
        kv_list = (checkpoint.metadata() or {}).get("kv_q8_layers", "")
    kv_q8_layers = {int(x) for x in kv_list.split(",") if x.strip()}
    if any(i < 0 or i >= config.n_layers for i in kv_q8_layers):
        raise ValueError(f"invalid Q8 KV layer list: {kv_list}")
    if args.overlay is not None:
        ov = load_file(str(args.overlay))
        with torch.no_grad():
            if "img_projector.weight" in ov:
                s_model.img_projector.weight.copy_(ov["img_projector.weight"].float())
            if "norm.weight" in ov:
                s_model.norm.weight.copy_(ov["norm.weight"].float())
            n_w8, n_w4 = 0, 0
            for i in range(config.n_layers):
                layer = s_model.layers[str(i)]
                sinks_k = f"layers.{i}.attention.sinks"
                if sinks_k in ov:
                    layer.attention.sinks.copy_(ov[sinks_k].float())
                for suffix, lin in (
                    ("attention.wqkv", layer.attention.wqkv),
                    ("attention.wo", layer.attention.wo),
                    ("feed_forward.w13", layer.feed_forward.w13),
                    ("feed_forward.w2", layer.feed_forward.w2),
                ):
                    base = f"layers.{i}.{suffix}"
                    if f"{base}.w8_codes" in ov:
                        codes = ov[f"{base}.w8_codes"].float()
                        scales = ov[f"{base}.w8_scales"].float().unsqueeze(-1)
                        w_deq = (codes.view(codes.shape[0], -1, 64) * scales).reshape_as(codes)
                        lin.weight.copy_(w_deq)
                        n_w8 += 1
                    else:
                        qw = ov[f"{base}.qweight"]
                        sc = ov[f"{base}.scales"].float().unsqueeze(-1)
                        zr = ov[f"{base}.zeros"].float().unsqueeze(-1)
                        rows, half_cols = qw.shape
                        qw_g = qw.view(rows, half_cols // 16, 16)
                        q_lo = (qw_g & 0x0F).float()
                        q_hi = (qw_g >> 4).float()
                        q_full = torch.cat([q_lo, q_hi], dim=-1)
                        w_deq = (q_full * sc + zr).reshape(rows, half_cols * 2)
                        lin.weight.copy_(w_deq)
                        n_w4 += 1
        print(f"[stage3] loaded bit-exact overlay {args.overlay} ({n_w8} W8 matrices, {n_w4} W4 matrices)", flush=True)
        effective_wqat = "none"
    else:
        effective_wqat = args.weight_qat
    for _, param in s_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.float32)
        param.requires_grad_(False)
    s_model.freqs_cis_golden = src["freqs_cis_golden"].float().to(device)
    s_model._weights_fused = False
    s_model._ensure_device_buffers()
    s_model.eval()
    student = tq.QATFalconWrapper(s_model, mod, "q4r", effective_wqat, kv_q8_layers, rot_mats, is_teacher=False).eval()

    # A safetensors export carries its own row ordering and all trainable weights.
    if args.init_safetensors:
        with safe_open(str(args.init_safetensors), framework="pt") as src_head:
            meta = src_head.metadata() or {}
            if (meta.get("format") != FORMAT or meta.get("layers") != ",".join(map(str, LAYERS))
                    or meta.get("image") != "false"):
                raise ValueError("incompatible draft format, feature layers or image branch")
            state = {key: src_head.get_tensor(key) for key in src_head.keys()}
        if args.init_draft:
            pt_vocab = torch.load(args.init_draft, map_location="cpu", weights_only=False)["state"]["vocab_ids"]
            if not torch.equal(pt_vocab.long(), state["vocab_ids"].long()):
                raise ValueError("draft vocabulary order differs between the two warm starts")
    else:
        if args.init_draft is None:
            raise ValueError("pass --init-safetensors or --init-draft to initialize the draft head")
        state = torch.load(args.init_draft, map_location="cpu", weights_only=False)["state"]

    draft = restore_head(state, s_model.tok_embeddings.weight.detach(), s_model.output.weight.detach(),
                         s_model.norm.weight.detach())
    del state
    vocab_ids_gpu = draft.vocab_ids
    t2d = torch.full((config.vocab_size,), -1, dtype=torch.long, device=device)
    t2d[vocab_ids_gpu] = torch.arange(len(vocab_ids_gpu), device=device)
    output_weight = s_model.output.weight.detach()
    records = tq.load_stage3_records(pathlib.Path("."), pathlib.Path("."), args.index)
    rng = random.Random(args.seed)
    if args.paired_views:
        if args.student_dims.strip():
            raise ValueError("--paired-views uses the single --max-dimension value")
        train_records, val_records = paired_split(records, args.val_pages, args.seed)
        (args.run / "validation-ids.json").write_text(json.dumps([r["id"] for r in val_records]))
        val_records = [dict(r, crop_view=c) for r in val_records for c in (False, True)]
    else:
        rng.shuffle(records)
        val_records = records[: args.val_pages]
        train_records = records[args.val_pages : args.val_pages + args.max_pages]
    val_dim = args.max_dimension if args.paired_views else 1536
    val_ds = tq.PageDataset(val_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens, max_dimension=val_dim)
    val_cache = []
    screen_val = [] if args.screen_sample_views else None
    for i in range(len(val_ds)):
        it = val_ds[i]
        if it is None and args.paired_views:
            raise ValueError(f"missing validation view {val_records[i]['id']}")
        if it is not None:
            feats, y_orig, s_arg, _ = student_features_and_dist(
                student, mod, it, vocab_ids_gpu, output_weight, config.image_cls_token_id, config.img_end_id, device,
                need_probs=False, head_samples=screen_val
            )
            val_cache.append((feats, y_orig, s_arg))
    if screen_val is not None:
        save_file({"hidden": torch.cat(screen_val)}, str(args.run / "screen-validation.safetensors"))
    def validation(step):
        acc, mean, gated = evaluate_draft(draft, val_cache, args.steps, device)
        record = dict(step=step, val_dim=val_dim, views=len(val_cache), teacher_forced_mean_verified_prefix=mean,
                      teacher_forced_step_accuracy=acc, confidence_045=gated["confidence_0.45"])
        with (args.run / "metrics.jsonl").open("a", encoding="utf8") as metrics:
            metrics.write(json.dumps(record) + "\n")
        return acc, mean, gated

    acc0, mean0, gated0 = validation(0)
    print(f"[step    0] VAL@{val_dim} views={len(val_cache)} mean_accept={mean0:.3f} acc={acc0[:4]} gated={gated0}", flush=True)
    if args.eval_only:
        result = dict(pages=len(val_cache), steps=args.steps, teacher_forced_mean_verified_prefix=mean0,
                      teacher_forced_step_accuracy=acc0, simulated_gating=gated0)
        (args.run / "draft-validation.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        return
    best_mean = -math.inf if args.paired_views else mean0
    metadata = {"steps_trained": str(args.steps), "draft_qat": str(args.draft_qat).lower(),
                "validation_dim": str(val_dim), "paired_views": str(args.paired_views).lower()}
    if not args.paired_views:
        export_safetensors(draft, args.run / "best-draft-head.safetensors", {**metadata, "stage": "init"})
    qat = DraftQAT(draft) if args.draft_qat else None
    trainable = [p for p in draft.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    total_steps = math.ceil(len(train_records) / args.accum)
    print(f"[stage3] views={len(train_records)} updates={total_steps} draft_qat={args.draft_qat}", flush=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / 30) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s / max(total_steps, 1), 1.0)))),
    )

    if args.student_dims.strip():
        s_dims = [int(x) for x in args.student_dims.split(",") if x.strip()]
        class MultiResPageDataset(tq.PageDataset):
            def __getitem__(self, idx: int):
                self.max_dimension = random.choice(s_dims)
                return super().__getitem__(idx)
        train_ds = MultiResPageDataset(train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens,
                                       max_dimension=args.max_dimension)
        print(f"[stage3] multi-res draft training enabled: dims={s_dims}", flush=True)
    else:
        train_ds = tq.PageDataset(train_records, mod, config, tokenizer, args.max_total_tokens, args.max_gen_tokens,
                                  max_dimension=args.max_dimension)
    step = seen = 0
    if args.resume_paired and (not args.paired_views or args.screen_sample_views > args.eval_every * args.accum):
        raise ValueError("resuming requires paired views and a screen sample collected before the first checkpoint")
    state_path = args.run / "paired-state.pt"
    state_config = paired_run.signature(args) if args.resume_paired else None
    if args.resume_paired and state_path.exists():
        step, seen, best_mean = paired_run.restore(state_path, draft, opt, sched, state_config)
        print(f"[paired] resuming at step {step} after {seen} views", flush=True)
    loader = DataLoader(
        train_ds,
        batch_size=1,
        sampler=paired_run.view_order(len(train_records), args.seed, seen) if args.paired_views else None,
        shuffle=not args.paired_views,
        num_workers=args.workers,
        collate_fn=tq.collate_single,
        pin_memory=True,
        prefetch_factor=4 if args.workers > 0 else None,
    )
    weights = torch.tensor([args.step_decay ** j for j in range(args.steps)], device=device)
    start_seen = seen
    acc_loss = 0.0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    screen_train, screen_train_ids = [], []

    for item in loader:
        if item is None:
            if args.paired_views:
                raise ValueError("missing draft training view")
            continue
        collect_screen = seen < args.screen_sample_views
        text_feats, y_orig, s_arg, s_probs = student_features_and_dist(
            student, mod, item, vocab_ids_gpu, output_weight, config.image_cls_token_id, config.img_end_id, device,
            need_probs=args.kl_weight > 0, head_samples=screen_train if collect_screen else None
        )
        if collect_screen:
            screen_train_ids.append(item["id"])
            if len(screen_train) == args.screen_sample_views:
                (args.run / "screen-train-ids.json").write_text(json.dumps(screen_train_ids))
                save_file({"hidden": torch.cat(screen_train)}, str(args.run / "screen-training.safetensors"))
                screen_train.clear()
        n = y_orig.shape[0]
        if n < 2:
            if args.paired_views:
                raise ValueError(f"need at least two transcript tokens for draft training on {item['id']}")
            continue
        if qat is not None and seen % args.accum == 0:
            qat.refresh()
        in_tokens = torch.cat([y_orig, torch.full((args.steps + 1,), -1, dtype=torch.long, device=device)])
        tg_tokens = torch.cat([s_arg, torch.full((args.steps + 1,), -1, dtype=torch.long, device=device)])
        width = min(args.window, n - 1)
        n_win = args.windows_per_page if n - 1 > width else 1
        for _ in range(n_win):
            start = random.randint(0, n - 1 - width)
            window = torch.arange(start, start + width, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if qat is None:
                    logits, _ = unroll(draft, text_feats, in_tokens, None, start, width, args.steps)
                else:
                    logits, _ = qat.quantized_forward(text_feats, in_tokens, start, width, args.steps)
                loss = 0.0
                for j, lg in enumerate(logits):
                    pos_j = window + j + 1
                    valid = pos_j < n
                    if not valid.any():
                        continue
                    lg_v = lg[valid].float()
                    tg_v = tg_tokens[pos_j[valid]]
                    d = t2d[tg_v.clamp(min=0)]
                    ce = F.cross_entropy(lg_v, d, ignore_index=-1, reduction="sum") / (d >= 0).sum().clamp_min(1)
                    if args.kl_weight > 0.0:
                        sp_v = s_probs[pos_j[valid]].float()
                        kl = F.kl_div(F.log_softmax(lg_v, dim=-1), sp_v, reduction="batchmean")
                        step_loss = args.kl_weight * kl + (1.0 - args.kl_weight) * ce
                    else:
                        step_loss = ce
                    loss = loss + weights[j] * step_loss
                loss = loss / (weights.sum() * n_win)
            (loss / args.accum).backward()
            acc_loss += float(loss.detach().item())
        seen += 1
        if seen % args.accum == 0 or seen == len(train_records):
            if seen % args.accum:
                for param in trainable:
                    if param.grad is not None:
                        param.grad.mul_(args.accum / (seen % args.accum))
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == 1:
                dt = time.time() - t0
                print(
                    f"[step {step:4d}/{total_steps}] pages={seen} lr={sched.get_last_lr()[0]:.2e} "
                    f"loss={acc_loss / (args.accum * (25 if step > 1 else 1)):.4f} {(seen-start_seen) / max(dt, 1e-6):.2f} pages/s",
                    flush=True,
                )
                acc_loss = 0.0
            if step % args.eval_every == 0 or step == total_steps:
                acc, mean, gated = validation(step)
                selected = gated["confidence_0.45"]["verified_per_base"] if args.paired_views else mean
                print(
                    f"[step {step:4d}] VAL@{val_dim} mean_accept={mean:.3f} selection={selected:.3f} (best={best_mean:.3f}) "
                    f"acc={acc[:4]} gated={gated}",
                    flush=True,
                )
                export_safetensors(
                    draft, args.run / "last-draft-head.safetensors", {**metadata, "step": str(step)}
                )
                if selected > best_mean:
                    best_mean = selected
                    export_safetensors(
                        draft,
                        args.run / "best-draft-head.safetensors",
                        {**metadata, "step": str(step), "mean_accept": f"{mean:.4f}",
                         "verified_at_confidence_045": str(gated["confidence_0.45"]["verified_per_base"])},
                    )
                    print(f"[step {step:4d}] -> saved new BEST draft head (selection={best_mean:.3f})", flush=True)
                if args.resume_paired:
                    paired_run.save(state_path, draft, opt, sched, state_config, step, seen, best_mean)


if __name__ == "__main__":
    main()
