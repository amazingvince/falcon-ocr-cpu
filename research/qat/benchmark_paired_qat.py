"""Compare V2 and a paired-view target/drafter in serialized native Rust B4 runs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys

from rapidfuzz.distance import Levenshtein
from ocr_scores import normalized


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def draft_counts(log):
    counts = Counter()
    for line in log.splitlines():
        if line.startswith("batch drafts:"):
            for key, value in re.findall(r"(\w+)=(\d+(?:\.\d+)?)", line):
                counts[key] += float(value)
    if counts["page_steps"] <= 0:
        raise ValueError("batch draft counters missing from Rust output")
    return dict(counts, matched_per_page_step=counts["matched"] / counts["page_steps"])


def paired_cer_interval(diffs, reference_lengths):
    rng = random.Random(20261130)
    estimates = []
    for _ in range(5000):
        indices = rng.choices(range(len(diffs)), k=len(diffs))
        chars = sum(reference_lengths[i] for i in indices)
        if chars:
            estimates.append(100 * sum(diffs[i] for i in indices) / chars)
    estimates.sort()
    return [estimates[int((len(estimates)-1)*q)] for q in (.025, .975)]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "v2-overlay", "v2-head", "target", "draft", "stress", "english", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model_paths = dict(v2=(args.v2_overlay, args.v2_head), paired=(args.target, args.draft),
                       target_only=(args.target, args.v2_head), draft_only=(args.v2_overlay, args.draft))
    files = [args.binary, args.model / "model.safetensors", args.stress, args.english,
             args.v2_overlay, args.v2_head, args.target, args.draft]
    provenance = {str(p.resolve()): digest(p) for p in files}
    fingerprint = args.out / "inputs.json"
    if fingerprint.exists() and json.loads(fingerprint.read_text()) != provenance:
        raise ValueError("benchmark inputs changed since the first trial")
    fingerprint.write_text(json.dumps(provenance, indent=2))
    summary = {}
    for crop, dim in ((True, 1280), (False, 1280), (False, 1536)):
        for suite, manifest, expected in (("stress", args.stress, 30), ("english", args.english, 118)):
            pages = [Path(p) for p in manifest.read_text(encoding="utf-8-sig").splitlines() if p]
            if len(pages) != expected or len(set(pages)) != expected:
                raise ValueError(f"expected {expected} unique {suite} pages")
            references = [normalized(p.with_name("ground-truth.txt").read_text(encoding="utf-8-sig")) for p in pages]
            lengths = list(map(len, references))
            subsets = {"pages_with_tables": [], "pages_with_display_math": []}
            for i, page in enumerate(pages):
                annotation = json.loads(page.with_name("annotation.json").read_text(encoding="utf-8-sig"))
                types = {region["category_type"] for region in annotation["layout_dets"]}
                if "table" in types:
                    subsets["pages_with_tables"].append(i)
                if "equation_isolated" in types:
                    subsets["pages_with_display_math"].append(i)
            arms = ["v2"] if dim == 1536 else ["v2", "paired"]
            if suite == "english":
                arms.reverse()
            if crop:
                arms.extend(("target_only", "draft_only"))
            errors = {}
            for arm in arms:
                key = f"{suite}-{dim}{'-crop' if crop else ''}-{arm}"
                prefix = args.out / key
                overlay, head = model_paths[arm]
                if not prefix.with_suffix(".json").exists():
                    # Keep failed runs available for diagnosis while allowing a retry.
                    for suffix in (".jsonl", ".log"):
                        old = prefix.with_suffix(suffix)
                        if old.exists():
                            old.rename(old.with_name(f"{old.name}.{old.stat().st_mtime_ns}.partial"))
                    cmd = [sys.executable, str(Path(__file__).with_name("benchmark_cpu_decode.py")),
                           "--binary", str(args.binary), "--model", str(args.model), "--overlay", str(overlay),
                           "--head", str(head), "--pages", str(manifest), "--out", str(prefix),
                           "--max-dimension", str(dim), "--phases"]
                    if crop:
                        cmd.append("--crop-margins")
                    subprocess.run(cmd, check=True)
                result = json.loads(prefix.with_suffix(".json").read_text(encoding="utf8"))
                rows = [json.loads(line) for line in prefix.with_suffix(".jsonl").read_text(encoding="utf-8-sig").splitlines()]
                if [Path(row["path"]) for row in rows] != pages:
                    raise ValueError(f"page order or count changed in {key}")
                errors[arm] = [Levenshtein.distance(truth, normalized(r["text"])) for truth, r in zip(references, rows)]
                summary[key] = {field: result[field] for field in
                                ("pages_hour", "wall_s", "cer", "mean_page_cer", "edits", "reference_chars", "tokens", "finishes")}
                summary[key]["draft"] = draft_counts(prefix.with_suffix(".log").read_text(encoding="utf8"))
                summary[key]["pages"] = len(pages)
                summary[key]["output_tokens_per_wall_second"] = result["tokens"] / result["wall_s"]
                summary[key]["input_tokens"] = sum(r["input_tokens"] for r in rows)
                summary[key]["transformer_prefill_sum_s"] = sum(r["timings"]["transformer_prefill_ms"] for r in rows) / 1000
                summary[key]["decode_sum_s"] = sum(r["timings"]["decode_ms"] for r in rows) / 1000
                summary[key]["annotated_page_subsets"] = {
                    name: dict(pages=len(ids), page_text_cer=sum(errors[arm][i] for i in ids) / sum(lengths[i] for i in ids))
                    for name, ids in subsets.items() if sum(lengths[i] for i in ids)
                }
            for arm in arms:
                if arm == "v2":
                    continue
                prefix = f"{suite}-{dim}{'-crop' if crop else ''}"
                ref, item = summary[prefix + "-v2"], summary[prefix + "-" + arm]
                diffs = [a - b for a, b in zip(errors[arm], errors["v2"])]
                item["delta_vs_matched_v2"] = dict(speed_ratio=item["pages_hour"]/ref["pages_hour"],
                                                   cer_points=100*(item["cer"]-ref["cer"]),
                                                   cer_points_page_bootstrap_95=paired_cer_interval(diffs, lengths),
                                                   improved=sum(d < 0 for d in diffs), worsened=sum(d > 0 for d in diffs),
                                                   tied=diffs.count(0),
                                                   page_edit_differences=dict(zip(map(str, pages), diffs)))
            staging = args.out / "summary.tmp"
            staging.write_text(json.dumps(summary, indent=2), encoding="utf8")
            staging.replace(args.out / "summary.json")


if __name__ == "__main__":
    run()
