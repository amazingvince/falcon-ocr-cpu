"""Distill a W4 vocabulary screen on captured target states, preserving the FP32 reference."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.qat.train_qat import fake_quant_w4g32_asym


def screen_w8_grid(weights):
    groups = weights.reshape(weights.shape[0], -1, 64).double()
    peak = groups.abs().amax(-1, keepdim=True)
    scale = (peak / 127).float().double()
    codes = (groups / torch.where(scale > 0, scale, 1.)).round().clamp(-127, 127)
    return (codes * scale).reshape_as(weights)


@torch.no_grad()
def score_screen(reference, grid, hidden, group):
    """Offline group Cauchy-Schwarz intervals, evaluated in FP64.

    These measure ambiguity for an ideal dot product. A Rust kernel needs
    roundoff bounds for its own reduction and packed arithmetic.
    """
    w, q = reference.double(), grid.double()
    vocab, dim = w.shape
    errors = (w - q).reshape(vocab, -1, group).norm(dim=-1)
    counts, flips, missed, kl = [], 0, 0, 0.
    for rows in hidden.double().split(32):
        expected, approx = rows @ w.T, rows @ q.T
        winner = expected.argmax(-1)
        radius = rows.reshape(len(rows), -1, group).norm(dim=-1) @ errors.T
        survivors = approx + radius >= (approx - radius).amax(-1, keepdim=True)
        missed += (~survivors.gather(1, winner[:, None])).sum().item()
        counts.append(survivors.sum(-1).cpu())
        flips += (approx.argmax(-1) != winner).sum().item()
        kl += F.kl_div(approx.log_softmax(-1), expected.softmax(-1), reduction="sum").item()
    counts = torch.cat(counts).float()
    return dict(rows=len(hidden), direct_argmax_flips=flips, flip_pct=100*flips/len(hidden),
                kl_per_token=kl/len(hidden), interval_missed_winners=missed,
                mean_candidates=counts.mean().item(), p50_candidates=counts.quantile(.5).item(),
                p90_candidates=counts.quantile(.9).item(), max_candidates=counts.max().item(),
                fraction_above_rust_candidate_limit=(counts > 1024).float().mean().item())


def fit(reference, hidden, batch, lr):
    master = torch.nn.Parameter(reference.clone())
    opt = torch.optim.AdamW([master], lr=lr, weight_decay=0)
    for ids in torch.randperm(len(hidden), device=hidden.device).split(batch):
        x = hidden[ids]
        with torch.no_grad():
            target = (x @ reference.T).softmax(-1)
        q = fake_quant_w4g32_asym(master)
        logits = x @ q.T
        loss = F.kl_div(logits.log_softmax(-1), target, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([master], 1.)
        opt.step()
    return master.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "samples", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--require-gpu-substr", type=str, default=None, help="Optional required substring in active CUDA device name")
    args = parser.parse_args()
    torch.manual_seed(20261130)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    dev_name = torch.cuda.get_device_name(0)
    if args.require_gpu_substr and args.require_gpu_substr not in dev_name:
        raise RuntimeError(f"Active CUDA device {dev_name!r} does not match --require-gpu-substr={args.require_gpu_substr!r}")
    print(f"[probe-screen] active CUDA device: {dev_name}", flush=True)
    with safe_open(str(args.base), framework="pt") as f:
        reference = f.get_tensor("output.weight").float().cuda()
    ids = lambda file: set(json.loads((args.samples / file).read_text()))
    if ids("screen-train-ids.json") & ids("validation-ids.json"):
        raise ValueError("training pages overlap the internal validation pages")
    hidden = {key: load_file(str(args.samples / f"screen-{key}.safetensors"))["hidden"].cuda()
              for key in ("training", "validation")}
    args.out.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name, quant, group in (("w8_rtn", screen_w8_grid, 64), ("w4_rtn", fake_quant_w4g32_asym, 32)):
        scores[name] = score_screen(reference, quant(reference), hidden["validation"], group)
    master = fit(reference, hidden["training"], args.batch, args.lr)
    scores["w4_qat"] = score_screen(reference, fake_quant_w4g32_asym(master), hidden["validation"], 32)
    if any(row["interval_missed_winners"] for row in scores.values()):
        raise RuntimeError("screen intervals discarded reference winners")
    save_file({"output.weight": master.cpu()}, str(args.out / "screen-master.safetensors"),
              metadata={"purpose": "experimental W4G32 screening proxy for the frozen FP32 vocabulary head"})
    report = dict(training_rows=len(hidden["training"]), learning_rate=args.lr, batch=args.batch,
                  training_passes=1, validation=scores)
    (args.out / "screen.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
