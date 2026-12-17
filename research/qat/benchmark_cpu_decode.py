"""Run serialized Rust B4 trials. Each invocation keeps a command, timings and OCR outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from ocr_scores import score


def run_trial(cmd, raw, log_path, pages):
    """Run one command, read its page records and score them."""
    with log_path.open("w", encoding="utf8") as log:
        start = time.perf_counter()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log, check=True)
        elapsed = time.perf_counter() - start
    records = [json.loads(line) for line in raw.read_text(encoding="utf-8-sig").splitlines()]
    return elapsed, records, score(records, pages)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "overlay", "head", "pages", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--threads", type=int, default=0, help="0 lets the Rust engine choose")
    p.add_argument("--backend", choices=("auto", "avx2", "neon", "scalar"), default="auto")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-dimension", type=int, default=1536)
    p.add_argument("--phases", action="store_true")
    p.add_argument("--both", action="store_true", help="try a 4-token n-gram match before the head")
    p.add_argument("--crop-margins", action="store_true", help="apply the Rust page-margin detector")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.with_suffix(".jsonl")
    if raw.exists() or args.out.with_suffix(".json").exists():
        raise FileExistsError(raw)
    cmd = [str(args.binary.resolve()), "--no-config", "eval", "batch", "--model", str(args.model), "--threads", str(args.threads),
           "--decode-threads", "auto", "--batch-size", "4", "--w4-artifact", str(args.overlay),
           "--draft-head", str(args.head), "--draft-confidence", "0.45"]
    if args.backend != "auto":
        cmd += ["--backend", args.backend]
    if args.phases:
        cmd += ["--tune", "phases=1"]
    if args.both:
        cmd += ["--drafter", "both", "--speculate-min-match", "4"]
    cmd += ["--list", str(args.pages), "--max-dimension", str(args.max_dimension), "--pipeline",
            "--records", str(raw)]
    if args.limit:
        cmd += ["--max-new-tokens", str(args.limit)]
    if args.crop_margins:
        cmd += ["--crop-margins"]
    pages = [Path(s) for s in args.pages.read_text(encoding="utf-8-sig").splitlines() if s]
    elapsed, _, scores = run_trial(cmd, raw, args.out.with_suffix(".log"), pages)
    result = dict(command=cmd, binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                  manifest_sha256=hashlib.sha256(args.pages.read_bytes()).hexdigest(),
                  wall_s=elapsed, pages_hour=len(pages)*3600/elapsed, **scores)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(args.out.name, round(elapsed, 2), result["tokens"], result["cer"], flush=True)
