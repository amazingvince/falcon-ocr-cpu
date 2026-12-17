"""Time a second Rust process that retries repetition stops.

Pass the summary from benchmark_cpu_decode.py as --first. Report both process
times, retain the raw first passes, and score complete pages in the original order.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

from ocr_scores import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--fast-draft", type=Path, help="retry with the stock Fast target and draft")
    policy.add_argument("--crop-at", type=int, metavar="PIXELS",
                        help="retry with the same weights and a margin crop at this pixel cap")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    first = json.loads(args.first.read_text(encoding="utf8"))
    cmd = first["command"].copy()
    if "--no-config" not in cmd:
        cmd.insert(1, "--no-config")
    pages = [Path(p) for p in Path(cmd[cmd.index("--list") + 1]).read_text(encoding="utf-8-sig").splitlines() if p]
    records = [json.loads(s) for s in args.first.with_suffix(".jsonl").read_text(encoding="utf-8-sig").splitlines()]
    if [Path(r["path"]) for r in records] != pages:
        raise ValueError("first-pass outputs differ from the page manifest")
    slots = [i for i, r in enumerate(records) if r["finish_reason"] == "repetition"]
    raw = args.out.with_suffix(".jsonl")
    merged = args.out.with_suffix(".merged.jsonl")
    if raw.exists() or merged.exists() or args.out.with_suffix(".json").exists():
        raise FileExistsError(args.out)
    elapsed = 0.0
    if slots:
        manifest = args.out.with_suffix(".txt")
        manifest.write_text("".join(str(pages[i]) + "\n" for i in slots), encoding="utf8")
        if args.fast_draft is not None:
            i = cmd.index("--w4-artifact")
            cmd[i:i+2] = ["--mode", "fast"]
            cmd[cmd.index("--draft-head") + 1] = str(args.fast_draft)
        else:
            cmd[cmd.index("--max-dimension") + 1] = str(args.crop_at)
            if "--crop-margins" not in cmd:
                cmd += ["--crop-margins"]
        for flag, value in (("--list", manifest), ("--records", raw)):
            cmd[cmd.index(flag) + 1] = str(value)
        with args.out.with_suffix(".log").open("w", encoding="utf8") as stream:
            start = time.perf_counter()
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
            elapsed = time.perf_counter() - start
        reruns = [json.loads(s) for s in raw.read_text(encoding="utf-8-sig").splitlines()]
        if [Path(r["path"]) for r in reruns] != [pages[i] for i in slots]:
            raise ValueError("retry outputs differ from the retry manifest")
        for i, record in zip(slots, reruns):
            record["page"] = records[i]["page"]
            record["path"] = records[i]["path"]
            records[i] = record
    with merged.open("w", encoding="utf8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    wall = first["wall_s"] + elapsed
    result = dict(first=str(args.first), retry_command=cmd if slots else [], retry_slots=slots,
                  first_s=first["wall_s"], retry_s=elapsed, wall_s=wall,
                  pages_hour=len(pages)*3600/wall, **score(records, pages))
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(args.out.name, len(slots), round(wall, 2), result["cer"], flush=True)


if __name__ == "__main__":
    main()
