"""Alternate two release executables over a fixed run command and verify OCR parity.

Pass arguments after -- exactly as for falcon-ocr run. The optional psutil module
adds sampled process CPU and memory metrics. Logs include page text and paths.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def decisions(value):
    if isinstance(value, dict):
        return {k: decisions(v) for k, v in value.items() if not k.endswith("_ms")}
    if isinstance(value, list):
        return [decisions(v) for v in value]
    return value


def verify(reference, rows):
    if not rows or len(reference) != len(rows):
        raise ValueError("missing or extra output pages")
    fields = (
        "path page text token_ids finish_reason input_tokens output_tokens mode precision "
        "low_margin_digits route crop pruned_patches escalated_from escalation_error budget_clamped"
    ).split()
    for i, (ref, row) in enumerate(zip(reference, rows, strict=True)):
        if not isinstance(row.get("token_ids"), list) or len(row["token_ids"]) != row["output_tokens"]:
            raise ValueError(f"page {i} lacks a complete token stream")
        for field in fields:
            if decisions(ref.get(field)) != decisions(row.get(field)):
                raise ValueError(f"page {i} ({row['path']}) differs in {field}")


def measure(cmd, env, prefix):
    metrics = {}
    with prefix.with_suffix(".jsonl").open("xb") as out, prefix.with_suffix(".log").open("xb") as err:
        start = time.perf_counter()
        with subprocess.Popen(cmd, stdout=out, stderr=err, env=env) as proc:
            if psutil:
                try:
                    child = psutil.Process(proc.pid)
                    while proc.poll() is None:
                        memory = child.memory_info()
                        cpu = child.cpu_times()
                        metrics["cpu_s"] = cpu.user + cpu.system
                        rss = getattr(memory, "peak_wset", memory.rss)
                        metrics["peak_rss"] = max(metrics.get("peak_rss", 0), rss)
                        if hasattr(memory, "peak_pagefile"):
                            metrics["peak_commit"] = max(metrics.get("peak_commit", 0), memory.peak_pagefile)
                        try:
                            proc.wait(timeout=0.02)
                        except subprocess.TimeoutExpired:
                            pass
                except psutil.Error:
                    pass
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        metrics["wall_s"] = time.perf_counter() - start
    rows = [json.loads(line) for line in prefix.with_suffix(".jsonl").read_bytes().splitlines() if line.strip()]
    return metrics, rows


def summarize(rows):
    # Page timers overlap in batches. Prior rungs are nested in total_ms.
    samples = defaultdict(list)
    for row in rows:
        t = row["timings"]
        samples["page_ms"].append(t["total_ms"])
        samples["first_token_ms"].append(t["time_to_first_token_ms"])
        samples[row["mode"] + "_decode_ms"].append(t["decode_ms"])
        samples[row["mode"] + "_prefill_ms"].append(t["prefill_ms"])
        if previous := row.get("escalated_from"):
            samples["prior_" + previous["mode"] + "_ms"].append(previous["total_ms"])
        if retry := (row.get("route") or {}).get("safety_net"):
            samples["safety_net_ms"].append(retry["total_ms"])
    return {
        key: {"n": len(v), "p50": statistics.median(v), "p95": sorted(v)[math.ceil(0.95 * len(v)) - 1]}
        for key, v in samples.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--enable", default="", help="enable options on the candidate")
    parser.add_argument("--disable", default="", help="disable options on the candidate")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    if a.rounds < 1 or len(a.args) < 2 or a.args[0] != "--":
        parser.error("supply positive rounds and use -- followed by run arguments")
    binaries = {"baseline": a.baseline.resolve(), "candidate": a.candidate.resolve()}
    a.out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ["FALCON_OCR_ENABLE", "FALCON_OCR_DISABLE", "FALCON_OCR_SCREEN_CACHE"]:
        env.pop(key, None)
    manifest = {
        "binary_sha256": {name: digest(path) for name, path in binaries.items()},
        "platform": platform.platform(),
        "processor": platform.processor(),
        "candidate_enable": a.enable,
        "candidate_disable": a.disable,
        "working_directory": os.getcwd(),
        "runs": [],
    }
    reference = None
    for i in range(a.rounds):
        for arm in list(binaries)[:: (-1 if i % 2 else 1)]:
            cmd = [str(binaries[arm]), "run", *a.args[1:]]
            run_env = env.copy()
            if arm == "candidate":
                run_env.update(FALCON_OCR_ENABLE=a.enable, FALCON_OCR_DISABLE=a.disable)
            prefix = a.out / f"{i:02}-{arm}"
            metrics, rows = measure(cmd, run_env, prefix)
            if reference is None:
                reference = rows
                paths = [Path(row["path"]) for row in rows]
                hashes = [digest(path) for path in paths]
                if len(set(hashes)) != len(paths):
                    raise ValueError("duplicate page bytes in input order")
                manifest["page_sha256"] = hashes
            verify(reference, rows)
            for row in rows:
                if head := row["plan"].get("draft_head"):
                    if head not in manifest.setdefault("draft_sha256", {}):
                        manifest["draft_sha256"][head] = digest(head)
            metrics.update(
                arm=arm,
                command=cmd,
                round=i,
                pages=len(rows),
                tokens=sum(r["output_tokens"] for r in rows),
                timings=summarize(rows),
            )
            manifest["runs"].append(metrics)
            (a.out / "results.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
            print(f"{prefix.name} matched {metrics['tokens']} tokens in {metrics['wall_s']:.3f}s", flush=True)
    for arm in binaries:
        wall = [r["wall_s"] for r in manifest["runs"] if r["arm"] == arm]
        print(f"{arm} median wall {statistics.median(wall):.3f}s, total {sum(wall):.3f}s")


if __name__ == "__main__":
    main()
