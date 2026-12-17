#!/usr/bin/env python3
"""Compare speculative drafters using the published CPU model catalog.

The mode defaults to fast; each mode loads its encoding-specific packed file.

Arms: no speculation, the n-gram drafter, the trained draft head, and both.
Each (arm, round) invokes `falcon-ocr run` once per image; rounds alternate
the arm order. Wall time includes each model load; reported inference times
come from the image results. An `@@` legacy arm keeps its multi-image call.
Reports per arm the median over rounds of total and decode
time, decode ms per token, drafted/accepted counts, and whether every page's
tokens equal the no-speculation arm's (speculation must never change output).

  python research/draft-head/cpu_ab.py --pages pages.txt \
      --head artifacts/packed/falcon-ocr-v1.5-draft-head.safetensors \
      --out artifacts/draft-ab
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

BINARY = str(
    (Path("target/release") / ("falcon-ocr.exe" if sys.platform == "win32" else "falcon-ocr")).resolve()
)
SPEC = re.compile(r"speculation: (\d+) tokens; (\d+) single steps \(([\d.]+) ms\), (\d+) verify steps \(([\d.]+) ms\),\s+"
                  r"drafted (\d+), accepted (\d+)")


def speculation_off(flags: list[str]) -> bool:
    """Whether the arm's last `--speculate` flag is 0 (speculation is on otherwise)."""
    off = False
    for i, flag in enumerate(flags):
        if flag == "--speculate" and i + 1 < len(flags):
            off = flags[i + 1] == "0"
        elif flag.startswith("--speculate="):
            off = flag.split("=", 1)[1] == "0"
    return off


def main(argv: list[str] | None = None) -> int:
    """Run the requested arms and compare each output with speculation disabled."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--decode-threads", default="12")
    ap.add_argument("--confidence", default="0.45")
    ap.add_argument("--max-new-tokens", default="4096")
    ap.add_argument("--mode", choices=["exact", "near-exact", "fast"], default="fast")
    ap.add_argument("--arm", action="append", default=[],
                    help="name=extra flags (replaces the default arms; `nospec` is always added); "
                         "a first flag `@<exe>` runs that binary instead of target/release, "
                         "with --no-config --json like the default binary; "
                         "a first flag `@@<exe>` runs an older binary whose flags differ with the arm's "
                         "flags verbatim, adding neither --no-config nor --json (so the arm reads the "
                         "user's config file, and a `quiet = true` there removes the speculation "
                         "telemetry; pass the flag that makes the binary print one JSON record per "
                         "page on stdout yourself)")
    a = ap.parse_args(argv)
    if a.rounds < 1:
        ap.error("--rounds must be at least 1")
    pages = [p.strip() for p in a.pages.read_text(encoding="utf-8").splitlines() if p.strip()]
    if not pages:
        ap.error("--pages must contain at least one page")
    arms = {
        "nospec": ["--speculate", "0"],
        "ngram": ["--speculate", "4", "--drafter", "ngram"],
        "head": ["--speculate", "4", "--drafter", "head", "--draft-head", a.head, "--draft-confidence", a.confidence],
        "both": ["--speculate", "4", "--drafter", "both", "--draft-head", a.head, "--draft-confidence", a.confidence],
    }
    if a.arm:
        custom = {"nospec": arms["nospec"]}
        for spec in a.arm:
            name, flags = spec.split("=", 1)
            custom[name] = flags.replace("{head}", a.head).split()
        arms = custom
    a.out.mkdir(parents=True, exist_ok=True)
    runs: dict[str, list[dict]] = {name: [] for name in arms}
    for r in range(a.rounds):
        order = list(arms) if r % 2 == 0 else list(reversed(arms))
        for name in order:
            # An arm may set its own --decode-threads.
            threads = [] if "--decode-threads" in arms[name] else ["--decode-threads", a.decode_threads]
            flags = arms[name]
            # The records are read from stdout: this tree's binary prints text unless --json,
            # and --no-config keeps a user's config file (e.g. quiet = true) out of the run.
            # `@@<exe>` is an older binary whose flags differ: it gets neither.
            binary, records = BINARY, ["--no-config", "--json"]
            if flags and flags[0].startswith("@@"):
                binary, flags, records = str(Path(flags[0][2:]).resolve()), flags[1:], []
            elif flags and flags[0].startswith("@"):
                binary, flags = str(Path(flags[0][1:]).resolve()), flags[1:]
            base = [binary, "--mode", a.mode, "--model", "artifacts/packed", *threads, *records]
            if not records:
                base.append("--document-drafts=false")
            base += ["--tune", "phases=1"]
            groups = [pages] if not records else [[page] for page in pages]
            out, err = a.out / f"{name}-r{r}.jsonl", a.out / f"{name}-r{r}.stderr"
            t0 = time.time()
            with out.open("w", encoding="utf-8") as fo, err.open("w", encoding="utf-8") as fe:
                for group in groups:
                    cmd = base + flags + ["run", *group, "--max-new-tokens", a.max_new_tokens]
                    code = subprocess.call(cmd, stdout=fo, stderr=fe)
                    if code:
                        break
            wall = time.time() - t0
            results = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
            if code != 0 or len(results) != len(pages):
                print(f"error: round {r} {name}: exit {code}, {len(results)} of {len(pages)} pages; "
                      f"see {out} and {err}", file=sys.stderr)
                return 1
            spec = [tuple(map(float, m.groups())) for m in SPEC.finditer(err.read_text(encoding="utf-8"))]
            runs[name].append({"code": code, "wall": wall, "results": results, "spec": spec})
            print(f"round {r} {name}: exit {code}, {wall:.1f} s, {len(results)} pages", flush=True)
    # An arm that does not switch speculation off must have printed a `speculation:` line.
    # A missing line (a quiet config, a binary without the telemetry) is not zero drafts.
    silent = [f"{name} (round {r})" for name, rs in runs.items() if not speculation_off(arms[name])
              for r, x in enumerate(rs) if x["code"] == 0 and len(x["results"]) == len(pages) and not x["spec"]]
    if silent:
        print("error: no `speculation:` line on stderr for " + ", ".join(silent)
              + "; a quiet config or a binary without the telemetry hides it (see --arm, `@` and `@@`)",
              file=sys.stderr)
        return 1
    reference = runs["nospec"][0]["results"]
    summary = {}
    for name, rs in runs.items():
        ok = [x for x in rs if x["code"] == 0 and len(x["results"]) == len(pages)]
        if not ok:
            continue
        identical = all(res["token_ids"] == ref["token_ids"]
                        for x in ok for res, ref in zip(x["results"], reference, strict=True))
        decode = statistics.median(sum(p["timings"]["decode_ms"] for p in x["results"]) for x in ok) / 1e3
        total = statistics.median(sum(p["timings"]["total_ms"] for p in x["results"]) for x in ok) / 1e3
        tokens = sum(p["output_tokens"] for p in ok[0]["results"])
        drafted = sum(s[5] for s in ok[0]["spec"])
        accepted = sum(s[6] for s in ok[0]["spec"])
        verifies = sum(s[3] for s in ok[0]["spec"])
        summary[name] = {"total_s": round(total, 2), "decode_s": round(decode, 2), "tokens": tokens,
                         "decode_ms_per_token": round(1e3 * decode / max(tokens, 1), 3),
                         "verify_steps": verifies, "drafted": drafted, "accepted": accepted,
                         "tokens_identical_to_nospec": identical}
    base = summary.get("nospec", {})
    for name, s in summary.items():
        speed = base.get("decode_s", 0) / s["decode_s"] if s["decode_s"] else 0
        print(f"{name:7} total {s['total_s']:7.1f} s  decode {s['decode_s']:7.1f} s  {s['decode_ms_per_token']:.2f} ms/token "
              f"(decode {speed:.2f}x vs nospec)  verify steps {s['verify_steps']:.0f}  drafted {s['drafted']:.0f} "
              f"accepted {s['accepted']:.0f}  identical {s['tokens_identical_to_nospec']}")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
