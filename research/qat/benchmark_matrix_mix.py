"""Compare projection-level W4/W8 allocations on a fixed page list using the Rust CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from ocr_scores import score


PROJECTIONS = ("attention.wqkv", "attention.wo", "feed_forward.w13", "feed_forward.w2")
OUTPUTS = {"attention.wo", "feed_forward.w2"}
INPUTS = set(PROJECTIONS) - OUTPUTS
BRIDGE = {5, 6, 7, 8}
TAPS = {2, 11, 19, 21}


def w8_map(arm):
    bridge = {(i, p) for i in BRIDGE for p in PROJECTIONS}
    if arm == "v2":
        return bridge
    if arm == "protect-late-outputs":
        return bridge | {(i, p) for i in {18, 19, 20, 21} for p in OUTPUTS}
    if arm == "protect-tap-outputs":
        return bridge | {(i, p) for i in TAPS for p in OUTPUTS}
    moved = {"move-outputs": OUTPUTS, "move-inputs": INPUTS}[arm]
    return {(i, p) for i, p in bridge if p not in moved} | {(i, p) for i in TAPS for p in moved}


def encode(weight, w8):
    rows, cols = weight.shape
    g = weight.float().view(rows, -1, 64 if w8 else 32)
    if w8:
        scale = g.abs().amax(-1, keepdim=True) * (1 / 127)
        safe = torch.where(scale > 0, scale, 1.)
        return {"w8_codes": (g / safe).round().clamp(-127, 127).to(torch.int8).view_as(weight),
                "w8_scales": scale.squeeze(-1)}
    mn = g.amin(-1, keepdim=True)
    step = (g.amax(-1, keepdim=True) - mn) * (1 / 15)
    # Ceil positive FP32 scales to the next representable BF16.
    scale = ((step.view(torch.int32) + 0xffff) & -65536).view(torch.float32)
    zero = mn.bfloat16().float()
    q = ((g - zero) / torch.where(scale > 0, scale, 1.)).round().clamp(0, 15).byte()
    return {"qweight": (q[..., :16] | (q[..., 16:] << 4)).reshape(rows, cols // 2),
            "scales": scale.squeeze(-1).bfloat16(), "zeros": zero.squeeze(-1).bfloat16()}


def make_overlay(arm, baseline, master, dest):
    tensors = load_file(str(baseline))
    with safe_open(str(baseline), framework="pt") as src:
        meta = src.metadata()
    actual = {k.removesuffix(".w8_codes") for k in tensors if k.endswith(".w8_codes")}
    expected = {f"layers.{i}.{p}" for i, p in w8_map("v2")}
    if actual != expected:
        raise ValueError("expected the V2 control with W8 layers 5 through 8")
    target = {f"layers.{i}.{p}" for i, p in w8_map(arm)}
    with safe_open(str(master), framework="pt") as src:
        for base in sorted(actual ^ target):
            for suffix in ("w8_codes", "w8_scales") if base in actual else ("qweight", "scales", "zeros"):
                del tensors[f"{base}.{suffix}"]
            weight = src.get_tensor(f"{base}.weight")
            for suffix, value in encode(weight, base in target).items():
                tensors[f"{base}.{suffix}"] = value
    meta["w8_matrices"] = ",".join(sorted(target))
    meta["w8_layers"] = ",".join(str(i) for i in sorted({i for i, _ in w8_map(arm)})
                                 if all(f"layers.{i}.{p}" in target for p in PROJECTIONS))
    save_file(tensors, str(dest), metadata=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "master", "baseline", "draft", "fast-draft", "pages", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["v2", "move-outputs", "fast", "move-inputs", "protect-late-outputs", "v2"])
    parser.add_argument("--overlay", action="append", default=[], metavar="ARM=PATH",
                        help="Reuse the exact overlay from an earlier run of this arm")
    parser.add_argument("--decode-threads", default="16", help="Decode team size, or auto for deployment")
    parser.add_argument("--pipeline", action="store_true", help="Overlap Rust CPU prefill and decode")
    parser.add_argument("--draft-confidence", type=float, help="Rust draft confidence threshold")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    binary = Path(shutil.copy2(args.binary, args.out / args.binary.name)).resolve()
    pages = [Path(s.strip()) for s in args.pages.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    torch.set_num_threads(4)
    overlays = {"v2": args.baseline}
    for override in args.overlay:
        arm, path = override.split("=", 1)
        overlays[arm] = Path(path)
    for arm in dict.fromkeys(args.arms):
        if arm != "fast" and arm not in overlays:
            overlays[arm] = args.out / f"{arm}.safetensors"
            make_overlay(arm, args.baseline, args.master, overlays[arm])
    summary = dict(binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), pages=len(pages),
                   manifest_sha256=hashlib.sha256(args.pages.read_bytes()).hexdigest(), runs=[])
    for i, arm in enumerate(args.arms):
        label = f"{i+1:02d}-{arm}"
        raw = args.out / f"{label}.jsonl"
        cmd = [binary, "--no-config", "eval", "batch", "--model", args.model, "--threads", "32", "--decode-threads", args.decode_threads,
               "--batch-size", "4", "--draft-head", args.fast_draft if arm == "fast" else args.draft]
        if args.draft_confidence is not None:
            cmd += ["--draft-confidence", str(args.draft_confidence)]
        cmd += ["--mode", "fast"] if arm == "fast" else ["--w4-artifact", overlays[arm]]
        cmd += ["--list", args.pages, "--max-dimension", "1536", "--records", raw]
        if args.pipeline:
            cmd += ["--pipeline"]
        print(f"Starting {label}", flush=True)
        with (args.out / f"{label}.log").open("w", encoding="utf8") as log:
            start = time.perf_counter()
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log, check=True)
            wall = time.perf_counter() - start
        records = list(map(json.loads, raw.read_text(encoding="utf-8-sig").splitlines()))
        result = dict(arm=arm, wall_s=wall, pages_per_hour=3600*len(pages)/wall, **score(records, pages),
                      overlay_sha256=records[0]["plan"]["overlay_sha256"], command=list(map(str, cmd)))
        logged = (args.out / f"{label}.log").read_text(encoding="utf8")
        proc = re.search(r"pages: \d+ done, 0 failed, 0 skipped in ([\d.]+) s \(([\d.]+) pages/hour\)", logged)
        if proc:
            result.update(engine_s=float(proc[1]), engine_pages_per_hour=float(proc[2]))
        summary["runs"].append(result)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(label, result["pages_per_hour"], result["cer"], result["finishes"], flush=True)


if __name__ == "__main__":
    main()
