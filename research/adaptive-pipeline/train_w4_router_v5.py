#!/usr/bin/env python3
"""Train the W4-native 6-head 30-feature adaptive router (`src/router/trees_w4.json`)
using free-running Rust `falcon-ocr --mode w4` sweeps.

Reproduces `RoutePolicy::Adaptive` (`src/runner/routed.rs` + `src/router/mod.rs`)
100% identically:
  - Step A (Resumable feature cache): resizes each page in source mode at
    `CAP = 1536` (`min_dimension=64, max_dimension=1536`), converts to RGB, and
    extracts the exact 30 `LAYOUT_FEATURES` via `router_features.extract_layout`
    on the uncropped capped page (matching `route_adaptive_with_crop` calling
    `layout_statistics(page)` on `&capped`). Also saves the
    `margin_box_adaptive(pad=24)` crop of `&capped` when it exists. Otherwise,
    it computes fallback crops after the first resize at each lower tier.
  - Step B (Resumable free-running Rust tier sweep): executes `falcon-ocr`
    (`--mode w4 --batch-size auto run --pipeline`) across all 7 adaptive views:
      * `1536_dense`: uncropped, `--max-dimension 1536`
      * `1536_safe`:  24px crop-first at 1536 + `--prune-patches safe`
      * `1280_safe`:  24px crop-first at 1536 -> 1280 + `--prune-patches safe`
      * `1280_aggr`:  24px crop-first at 1536 -> 1280 + `--prune-patches aggressive`
      * `1024_safe`:  24px crop-first at 1536 -> 1024 + `--prune-patches safe`
      * `1024_aggr`:  24px crop-first at 1536 -> 1024 + `--prune-patches aggressive`
      * `768_safe`:   24px crop-first at 1536 -> 768 + `--prune-patches safe`
    applying `promote_tier_for_min_patch_side` and exact crop-first ordering.
  - Step C (Labeling & 6-head GBDT fitting): labels each candidate tier `ok = 1`
    iff it avoids repetition loops (unless `1536_dense` also looped), keeps CER
    within `--cer-tol` (against `ground-truth.txt` when present alongside the
    image, else against `1536_dense`), and keeps numeric-token Levenshtein error
    vs `1536_dense` within `--num-tol` when `1536_dense` has >= 3 numeric tokens.
    Fits 6 `HistGradientBoostingClassifier` models, reports 85/15 validation AUC,
    asserts bit-exact `raw_score` parity against `clf._raw_predict`, and exports
    version-4 `src/router/trees_w4.json`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import tempfile
from contextlib import contextmanager
from collections.abc import Callable, Iterable
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "resolution-router"))

CAP = 1536
LAYOUT_FEATURES_EXPECTED = [
    "width", "height", "aspect", "megapixels", "gray_mean", "gray_std", "ink", "dark", "saturation",
    "edge", "row_coverage", "lines", "line_height", "line_height_p10", "line_gap", "line_height_px",
    "col_gaps", "col_coverage", "ink_rows_std", "small_blobs",
    "loss_1024", "loss_768", "lossy_ink_1024", "lossy_ink_768", "ink_edge_ratio", "laplacian",
    "col_gutter_valleys", "h_rule_ratio", "v_rule_ratio", "row_cell_gaps",
]

# Ordered from cheapest (highest throughput) to most expensive:
TIERS: tuple[tuple[str, int, bool, str], ...] = (
    ("768_safe", 768, True, "safe"),
    ("1024_aggr", 1024, True, "aggressive"),
    ("1024_safe", 1024, True, "safe"),
    ("1280_aggr", 1280, True, "aggressive"),
    ("1280_safe", 1280, True, "safe"),
    ("1536_safe", 1536, True, "safe"),
)
TIER_NAMES = [t[0] for t in TIERS]
ALL_VIEWS: tuple[tuple[str, int, bool, str | None], ...] = (
    ("1536_dense", 1536, False, None),
    *TIERS,
)

NUM_PAT = re.compile(r"[+-]?\d+(?:[.,]\d+)*")


def _numeric_tokens(text: str) -> list[str]:
    """Compare mathematical minus and ASCII negative signs as the same sign."""
    return NUM_PAT.findall(re.sub(r"−\s*(?=\d)", "-", text))


def to_cli_arg(p: str | pathlib.Path, is_windows_exe: bool) -> str:
    """Format a path argument for `falcon-ocr` (converts `/mnt/<d>/...` to `<D>:\\...` when invoking `.exe` from WSL)."""
    s = str(p)
    if is_windows_exe and os.name != "nt" and len(s) > 6 and s.startswith("/mnt/") and s[5].isalpha() and s[6] == "/":
        drive = s[5].upper()
        return f"{drive}:\\" + s[7:].replace("/", "\\")
    return s


def resolve_host_path(raw: str | pathlib.Path, repo_root: pathlib.Path = ROOT) -> pathlib.Path:
    """Resolve Windows, WSL (`/mnt/<drive>/...`), or repo-relative paths for the active OS."""
    s = str(raw).strip()
    if os.name == "nt":
        if len(s) > 7 and s.startswith("/mnt/") and s[5].isalpha() and s[6] == "/":
            drive = s[5].upper()
            s = f"{drive}:\\" + s[7:].replace("/", "\\")
    else:
        if len(s) >= 3 and s[1] == ":" and s[2] in ("/", "\\"):
            drive = s[0].lower()
            s = f"/mnt/{drive}/" + s[3:].replace("\\", "/")
    p = pathlib.Path(s)
    if not p.is_absolute():
        p = repo_root / p
    return p


def _stable_cache_key(pid: str, path: pathlib.Path) -> str:
    """Identify a page and its current image bytes in the feature and OCR caches."""
    digest = hashlib.sha1(f"{pid}\0{path}\0{_sha256_file(path)}".encode("utf-8")).hexdigest()[:16]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", pid).strip("_")[:48]
    return f"{stem}_{digest}" if stem else digest


def load_pages_list(list_paths: list[pathlib.Path], repo_root: pathlib.Path = ROOT) -> list[dict[str, Any]]:
    """Load deduplicated page entries from `.txt`, `.json`, or `.jsonl`."""
    pages: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    used_ids: set[str] = set()

    def add_entry(raw_path: str, raw_id: str | None) -> None:
        resolved = resolve_host_path(raw_path, repo_root)
        norm_key = str(resolved).lower() if os.name == "nt" else str(resolved)
        if norm_key in seen_paths:
            return
        seen_paths.add(norm_key)
        if raw_id:
            pid = str(raw_id)
        elif resolved.name in {"canonical-rgb.png", "source.png", "source.jpg", "source.jpeg"}:
            pid = resolved.parent.name
        else:
            pid = f"{resolved.parent.name}/{resolved.name}"
        if pid in used_ids:
            pid = f"{pid}#{hashlib.sha1(norm_key.encode('utf-8')).hexdigest()[:8]}"
        used_ids.add(pid)
        pages.append({"id": pid, "path": resolved})

    for lp in list_paths:
        lp_resolved = resolve_host_path(lp, repo_root)
        text = lp_resolved.read_text(encoding="utf-8-sig").strip()
        if not text:
            continue
        suffix = lp_resolved.suffix.lower()
        if suffix == ".json":
            payload = json.loads(text)
            rows = payload["pages"] if isinstance(payload, dict) and "pages" in payload else payload
            for row in rows:
                if isinstance(row, dict):
                    p_val = row.get("path") or row.get("canonical_path") or row.get("source_path")
                    if p_val:
                        add_entry(str(p_val), row.get("id"))
                elif isinstance(row, str) and row.strip():
                    add_entry(row.strip(), None)
        elif suffix == ".jsonl":
            for line in text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                p_val = row.get("path") or row.get("canonical_path") or row.get("source_path")
                if p_val:
                    add_entry(str(p_val), row.get("id"))
        else:
            for line in text.splitlines():
                raw = line.strip()
                if not raw or raw.startswith("#"):
                    continue
                add_entry(raw, None)
    return pages


_GENERIC_IMAGE_NAMES = frozenset({"canonical-rgb.png", "source.png", "source.jpg", "source.jpeg"})
_SHA256_KEYS = (
    "source_sha256",
    "canonical_png_sha256",
    "rgb_sha256",
    "reviewed_source_sha256",
    "sha256",
    "image_sha256",
)


def _sha256_file(path: pathlib.Path) -> str:
    """Compute hex SHA-256 digest of `path`."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def canonical_page_id(raw_id: str) -> str:
    """Canonicalize a page identifier across manifest conventions (`:` vs `/`, `#` suffixes)."""
    base = raw_id.strip().split("#", 1)[0].strip().replace("\\", "/")
    return base.replace(":", "/").lower()


def default_protected_manifests(repo_root: pathlib.Path = ROOT) -> list[pathlib.Path]:
    """Return existing `reference/english-gate-v1-*.json` manifests under `repo_root`."""
    ref_dir = repo_root / "reference"
    if not ref_dir.is_dir():
        return []
    return sorted(ref_dir.glob("english-gate-v1-*.json"))


def load_protected_index(
    manifest_paths: list[pathlib.Path],
    repo_root: pathlib.Path = ROOT,
) -> tuple[set[str], set[str]]:
    """Extract canonical page IDs and image SHA-256 digests from protected manifests."""
    protected_ids: set[str] = set()
    protected_shas: set[str] = set()

    def register_path(raw_path: str, hash_if_needed: bool) -> None:
        resolved = resolve_host_path(raw_path, repo_root)
        if resolved.name.lower() in _GENERIC_IMAGE_NAMES and resolved.parent.name:
            protected_ids.add(canonical_page_id(resolved.parent.name))
        else:
            protected_ids.add(canonical_page_id(f"{resolved.parent.name}/{resolved.name}"))
        if hash_if_needed and resolved.is_file():
            protected_shas.add(_sha256_file(resolved))

    def register_dict(row: dict[str, Any]) -> None:
        raw_id = row.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            protected_ids.add(canonical_page_id(raw_id))
        found_sha = False
        for k in _SHA256_KEYS:
            val = row.get(k)
            if isinstance(val, str) and len(val.strip()) == 64:
                protected_shas.add(val.strip().lower())
                found_sha = True
        for pk in ("path", "source_path", "canonical_path", "reviewed_source_path"):
            pval = row.get(pk)
            if isinstance(pval, str) and pval.strip():
                register_path(pval.strip(), hash_if_needed=not found_sha)

    for mp in manifest_paths:
        mp_resolved = resolve_host_path(mp, repo_root)
        if not mp_resolved.exists():
            raise FileNotFoundError(f"Protected manifest not found: {mp_resolved}")
        text = mp_resolved.read_text(encoding="utf-8-sig").strip()
        if not text:
            continue
        suffix = mp_resolved.suffix.lower()
        if suffix == ".json":
            payload = json.loads(text)
            if isinstance(payload, dict):
                rows = (
                    payload["pages"]
                    if isinstance(payload.get("pages"), list)
                    else (payload["records"] if isinstance(payload.get("records"), list) else [])
                )
            elif isinstance(payload, list):
                rows = payload
            else:
                rows = []
            for row in rows:
                if isinstance(row, dict):
                    register_dict(row)
                elif isinstance(row, str) and row.strip():
                    register_path(row.strip(), hash_if_needed=True)
        elif suffix == ".jsonl":
            for line in text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, dict):
                    register_dict(row)
        else:
            for line in text.splitlines():
                raw = line.strip()
                if raw and not raw.startswith("#"):
                    register_path(raw, hash_if_needed=True)

    return protected_ids, protected_shas


def verify_decontamination(
    pages: list[dict[str, Any]],
    protected_manifests: list[pathlib.Path] | None = None,
    repo_root: pathlib.Path = ROOT,
) -> dict[str, int]:
    """Verify no router training page overlaps protected manifests by canonical ID or image SHA-256."""
    manifests = (
        default_protected_manifests(repo_root)
        if protected_manifests is None
        else list(protected_manifests)
    )
    protected_ids, protected_shas = load_protected_index(manifests, repo_root)

    for page in pages:
        raw_id = str(page.get("id", ""))
        cid = canonical_page_id(raw_id)
        if cid and cid in protected_ids:
            raise ValueError(
                f"Decontamination failure: page ID {raw_id!r} (canonical {cid!r}) overlaps protected manifest"
            )
        raw_sha = page.get("sha256")
        if isinstance(raw_sha, str) and raw_sha.strip().lower() in protected_shas:
            raise ValueError(
                f"Decontamination failure: page {raw_id!r} SHA-256 {raw_sha} overlaps protected manifest"
            )
        raw_path = page.get("path")
        if raw_path is not None:
            resolved = resolve_host_path(raw_path, repo_root)
            if resolved.name.lower() in _GENERIC_IMAGE_NAMES and resolved.parent.name:
                dir_cid = canonical_page_id(resolved.parent.name)
                if dir_cid in protected_ids:
                    raise ValueError(
                        f"Decontamination failure: page directory {resolved.parent.name!r} overlaps protected manifest"
                    )
            if protected_shas and resolved.is_file():
                sha = _sha256_file(resolved)
                if sha in protected_shas:
                    raise ValueError(
                        f"Decontamination failure: page {raw_id!r} ({resolved}) image SHA-256 {sha} overlaps protected manifest"
                    )

    return {
        "checked_pages": len(pages),
        "manifests": len(manifests),
        "protected_ids": len(protected_ids),
        "protected_shas": len(protected_shas),
    }


def promote_tier_for_min_patch_side(chosen: int, width: int, height: int) -> int:
    """Match Rust `router::promote_tier_for_min_patch_side` and `bounded_dimensions` truncation."""
    long = max(width, height)
    short = min(width, height)
    if long <= chosen or short == 0:
        return chosen
    for t in (768, 1024, 1280, CAP):
        if t < chosen:
            continue
        if long <= t:
            return t
        if int(short * (t / max(long, 1))) >= 16:
            return t
    return CAP


def is_tabular_or_multicol_py(feats: list[float]) -> bool:
    """Match Rust `router::is_tabular_or_multicol` exactly."""
    est_p75 = feats[4] + 0.6745 * feats[5]
    non_inverted_bg = feats[4] >= 120.0 and est_p75 >= 176.0 and feats[6] < 0.65
    return (
        (non_inverted_bg and feats[27] >= 0.030 and feats[28] >= 0.008)
        or (feats[6] < 0.65 and feats[26] >= 3.0)
        or (non_inverted_bg and feats[29] >= 8.5)
    )


def default_halo_prune_py(feats: list[float]) -> str | None:
    """Match Rust `router::default_halo_prune` (`'safe'`, `'scan-safe'`, or `None`)."""
    gray_mean = feats[4]
    slide_like = feats[2] > 1.15 and feats[8] > 15.0
    if gray_mean < 85.0 or slide_like:
        return None
    if gray_mean >= 200.0 and feats[8] <= 15.0:
        return "safe"
    return "scan-safe"


def _extract_one_page(task: tuple[str, str, str, str]) -> dict[str, Any]:
    """Worker: compute 30 LAYOUT_FEATURES on capped (1536) RGB page + optional 24px adaptive margin crop."""
    pid, img_path_str, cache_key, crop_dir_str = task
    from PIL import Image
    from research.qat.crop_views import margin_box, margin_box_adaptive
    from router_features import capped_page, extract_layout, resize_image_if_necessary

    capped_rgb = capped_page(img_path_str)
    feats = [float(v) for v in extract_layout(capped_rgb)]
    h, w = capped_rgb.shape[:2]
    pil_capped = Image.fromarray(capped_rgb, mode="RGB")
    legacy_box = margin_box(pil_capped, pad=24)
    box = margin_box_adaptive(pil_capped, pad=24)

    def save_crop(image: Image.Image, box: tuple[int, int, int, int], key: str) -> dict[str, Any]:
        crop_path = pathlib.Path(crop_dir_str) / f"{key}.png"
        crop_img = image.crop(box)
        if not crop_path.exists():
            tmp_path = crop_path.with_suffix(".tmp.png")
            crop_img.save(tmp_path, format="PNG")
            tmp_path.replace(crop_path)
        return {"crop_box": list(box), "crop_dims": list(crop_img.size), "crop_path": str(crop_path)}

    cap_crop = {"crop_box": None, "crop_dims": None, "crop_path": None}
    fallback_crops = {}
    if box is not None:
        cap_crop = save_crop(pil_capped, box, cache_key)
    else:
        tiers = {promote_tier_for_min_patch_side(dim, w, h) for _, dim, _, _ in TIERS}
        with Image.open(img_path_str) as source:
            for dim in sorted(tier for tier in tiers if tier < max(w, h)):
                resized = resize_image_if_necessary(source, 64, dim).convert("RGB")
                if fallback_box := margin_box_adaptive(resized, pad=24):
                    fallback_crops[str(dim)] = save_crop(resized, fallback_box, f"{cache_key}-{dim}")
    return {
        "id": pid,
        "path": img_path_str,
        "cache_key": cache_key,
        "capped_dims": [int(w), int(h)],
        **cap_crop,
        "legacy_crop_box": list(legacy_box) if legacy_box is not None else None,
        "halo_prune": default_halo_prune_py(feats),
        "fallback_crops": fallback_crops,
        "features": feats,
    }


def step_a_feature_cache(
    pages: list[dict[str, Any]],
    work_dir: pathlib.Path,
    workers: int,
) -> dict[str, dict[str, Any]]:
    """Step A: resumable 30-feature extraction + 1536 adaptive margin-crop PNG cache."""
    import numpy as np
    from router_features import LAYOUT_FEATURES

    assert list(LAYOUT_FEATURES) == LAYOUT_FEATURES_EXPECTED, (
        f"router_features.LAYOUT_FEATURES mismatch: {LAYOUT_FEATURES}"
    )

    # Recompute boxes and PNGs made by the paper-white stroke detector.
    # OCR reuse still depends on the actual crop box in _view_signature.
    cache_jsonl = work_dir / "features_v52_strokes.jsonl"
    crop_dir = work_dir / "cropped_cache_v52_strokes"
    crop_dir.mkdir(parents=True, exist_ok=True)

    cache_keys = {p["id"]: _stable_cache_key(p["id"], p["path"]) for p in pages}
    cached: dict[str, dict[str, Any]] = {}
    if cache_jsonl.exists():
        for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = rec["id"]
            if pid not in cache_keys or rec.get("cache_key") != cache_keys[pid] or "fallback_crops" not in rec:
                continue
            feats = rec.get("features")
            if isinstance(feats, list) and len(feats) == 30 and "halo_prune" in rec and np.isfinite(feats).all():
                if rec.get("crop_box") is not None:
                    cp = rec.get("crop_path")
                    if not cp or not pathlib.Path(cp).exists():
                        continue
                if any(not pathlib.Path(view["crop_path"]).is_file() for view in rec["fallback_crops"].values()):
                    continue
                cached[pid] = rec

    todo = [p for p in pages if p["id"] not in cached]
    print(f"[step-a] total={len(pages)} cached={len(cached)} todo={len(todo)}", flush=True)

    if todo:
        tasks = [
            (p["id"], str(p["path"]), cache_keys[p["id"]], str(crop_dir))
            for p in todo
        ]
        t0 = time.time()
        with cache_jsonl.open("a", encoding="utf-8") as fout:
            if workers <= 1:
                iterator = map(_extract_one_page, tasks)
                for idx, rec in enumerate(iterator, 1):
                    cached[rec["id"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    if idx % 50 == 0 or idx == len(tasks):
                        fout.flush()
                        rate = idx / max(time.time() - t0, 1e-6)
                        print(f"[step-a] {idx}/{len(tasks)} ({rate:.1f} pages/s)", flush=True)
            else:
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                    for idx, rec in enumerate(pool.map(_extract_one_page, tasks, chunksize=8), 1):
                        cached[rec["id"]] = rec
                        fout.write(json.dumps(rec) + "\n")
                        if idx % 50 == 0 or idx == len(tasks):
                            fout.flush()
                            rate = idx / max(time.time() - t0, 1e-6)
                            print(f"[step-a] {idx}/{len(tasks)} ({rate:.1f} pages/s)", flush=True)
    return cached


def _compact_view_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Keep only the sweep fields needed to recompute tier labels and regret weights."""
    signature = {"router_view": rec["router_view"]} if "router_view" in rec else {}
    if "error" in rec:
        return {**signature, "error": rec["error"]}
    return {
        **signature,
        "text": str(rec.get("text", "")),
        "finish_reason": str(rec.get("finish_reason", "")),
        "output_tokens": int(rec.get("output_tokens", 0)),
    }


def load_completed_label_records(labels_out: pathlib.Path) -> tuple[dict[str, dict[str, Any]], bool]:
    """Load already-completed 7-view page records from `--labels-out`."""
    completed: dict[str, dict[str, Any]] = {}
    needs_compaction = False
    if not labels_out.exists():
        return completed, needs_compaction

    expected_views = {vn for vn, _, _, _ in ALL_VIEWS}
    seen_ids: set[str] = set()
    for line in labels_out.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            needs_compaction = True
            continue
        pid = rec.get("id")
        views = rec.get("views")
        if (
            isinstance(pid, str)
            and isinstance(views, dict)
            and len(views) == len(ALL_VIEWS)
            and expected_views.issubset(views.keys())
            and all(isinstance(views[vn], dict) for vn in expected_views)
        ):
            if pid in seen_ids:
                needs_compaction = True
            seen_ids.add(pid)
            completed[pid] = rec
        else:
            needs_compaction = True
    return completed, needs_compaction


def _stage_lines(path: pathlib.Path, lines: Iterable[str]) -> pathlib.Path:
    """Write a complete replacement on the same filesystem as its destination."""
    out = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, prefix=f".{path.name}.resweep-", delete=False,
    )
    temporary = pathlib.Path(out.name)
    try:
        with out:
            out.writelines(lines)
        return temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _finish_resweep(journal: pathlib.Path, labels_out: pathlib.Path) -> None:
    """Finish a published invalidation before any label or tier is reused."""
    if journal.exists():
        replacements = [(pathlib.Path(src), pathlib.Path(dst))
                        for src, dst in json.loads(journal.read_text(encoding="utf-8"))]
        tiers = (journal.parent / "tiers").resolve()
        for staged, target in replacements:
            is_tier = target.parent == tiers and target.suffix == ".jsonl"
            if (target != labels_out.resolve() and not is_tier
                    or staged.parent != target.parent or not staged.name.startswith(f".{target.name}.resweep-")):
                raise ValueError(f"Unexpected resweep destination in {journal}: {target}. Check --labels-out.")
        for staged, target in replacements:
            if staged.exists():  # A missing staged file was already renamed.
                staged.replace(target)
        journal.unlink()


@contextmanager
def _resweep_transaction(journal: pathlib.Path, labels_out: pathlib.Path):
    staged = []

    def stage(path, lines):
        staged.append((str(_stage_lines(path, lines).resolve()), str(path.resolve())))

    try:
        yield stage
        if staged:
            _stage_lines(journal, [json.dumps(staged)]).replace(journal)
    finally:
        if not journal.exists():
            for source, _ in staged:
                pathlib.Path(source).unlink(missing_ok=True)
    _finish_resweep(journal, labels_out)


def _sweep_crop(features: dict, dim: int) -> tuple[int, dict]:
    """Select the CAP crop or the adaptive crop found after resizing to a tier."""
    dim = promote_tier_for_min_patch_side(dim, *features["capped_dims"])
    if features.get("crop_path"):
        return promote_tier_for_min_patch_side(dim, *features["crop_dims"]), features
    return dim, features.get("fallback_crops", {}).get(str(dim), {})


def _view_signature(
    features: dict, dim: int, crop_first: bool, prune_mode: str | None, model_sha256: str | None,
) -> dict:
    pruning = features.get("halo_prune", "safe") if prune_mode == "safe" else prune_mode
    crop = _sweep_crop(features, dim)[1].get("crop_box") if crop_first else None
    signature = {"crop": crop, "prune": pruning}
    if "cache_key" in features:
        signature["source"] = features["cache_key"]
    if model_sha256 is not None:
        signature["model_sha256"] = model_sha256
    return signature


def _existing_line_count(path: pathlib.Path) -> int:
    """Count rows the CLI preserves when repairing an unterminated final record."""
    if not path.exists():
        return 0
    with path.open("rb") as src:
        count = 0
        for line in src:
            if not line.endswith(b"\n"):
                try:
                    json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    break
            count += 1
        return count


def _stamp_new_views(path: pathlib.Path, previous_lines: int, signatures: dict) -> None:
    """Attach the actual crop and prune policy only to rows this decoder invocation appended."""
    if not path.exists():
        return
    def stamped():
        with path.open(encoding="utf-8") as src:
            for i, line in enumerate(src):
                if i >= previous_lines:
                    try:
                        row = json.loads(line)
                    except ValueError:  # The CLI may have stopped during the last write.
                        yield line
                        continue
                    if row.get("path") in signatures:
                        row["router_view"] = signatures[row["path"]]
                        line = json.dumps(row) + "\n"
                yield line
    _stage_lines(path, stamped()).replace(path)


def _needs_resweep(
    record: dict, features: dict, dim: int, crop_first: bool, prune_mode: str | None, model_sha256: str | None,
    resweep_truncated: bool, max_new_tokens: int,
) -> bool:
    """Reject changed inputs or weights and optionally refresh truncated or changed views."""
    # A completed view fits any cap that reaches its last token. A length
    # stop only describes the cap at which the sweep actually stopped.
    tokens = record.get("output_tokens", 0)
    if tokens > max_new_tokens or (record.get("finish_reason") == "length" and tokens != max_new_tokens):
        return True
    signature = _view_signature(features, dim, crop_first, prune_mode, model_sha256)
    recorded = record.get("router_view", {})
    if any(recorded.get(key) != signature.get(key) for key in ("source", "model_sha256")):
        return True
    if features.get("cache_key") is not None and recorded.get("crop") != signature.get("crop"):
        return True
    if not resweep_truncated:
        return False
    if record.get("finish_reason") == "length":
        return True
    if "router_view" in record:
        return recorded != signature
    # Older runs used the legacy crop and safe halo.
    if not crop_first and prune_mode is None:
        return False
    crop_changed = features.get("crop_box") != features.get("legacy_crop_box")
    return crop_changed or (prune_mode != "aggressive" and features.get("halo_prune", "safe") != "safe")


def _load_tier_records(
    tiers_dir: pathlib.Path,
    view_name: str,
    input_path_to_pid: dict[str, str],
    discard: Callable[[str, dict], bool] | None = None,
    stage: Callable[[pathlib.Path, Iterable[str]], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load a view's tier records, atomically removing invalidated rows before CLI resume."""
    records_by_pid: dict[str, dict[str, Any]] = {}
    candidates = sorted(
        p for p in tiers_dir.glob(f"{view_name}*.jsonl")
        if p.name == f"{view_name}.jsonl" or p.name.startswith(f"{view_name}.")
    )
    for jsonl_path in candidates:
        lines = jsonl_path.read_text(encoding="utf-8").splitlines(keepends=True)
        removed = set()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            raw_path = rec.get("path")
            if not raw_path:
                continue
            key = raw_path.lower() if os.name == "nt" else raw_path
            pid = input_path_to_pid.get(key)
            if pid is None:
                norm_key = str(resolve_host_path(raw_path)).lower() if os.name == "nt" else str(resolve_host_path(raw_path))
                pid = input_path_to_pid.get(norm_key)
            if pid is not None:
                if discard is not None and discard(pid, rec):
                    removed.add(i)
                else:
                    records_by_pid[pid] = rec
        if removed:
            assert stage is not None
            stage(jsonl_path, (line for i, line in enumerate(lines) if i not in removed))
    return records_by_pid


def step_b_rust_sweep(
    pages: list[dict[str, Any]],
    feat_cache: dict[str, dict[str, Any]],
    binary: pathlib.Path,
    model_dir: pathlib.Path,
    work_dir: pathlib.Path,
    labels_out: pathlib.Path,
    max_new_tokens: int,
    batch_size: str,
    cer_tol: float,
    num_tol: float,
    resume_sweeps: bool,
    relabel_all: bool,
    sweep_batch_pages: int,
    resweep_truncated: bool = False,
) -> tuple[dict[str, dict[str, dict[str, Any]]], bool]:
    """Step B: incremental, resume-safe `falcon-ocr --mode w4` sweep across all 7 adaptive views."""
    packed_w4 = model_dir / "falcon-ocr-v1.5-int4-qat-g32.safetensors"
    model_sha256 = _sha256_file(packed_w4) if packed_w4.is_file() else None
    tiers_dir = work_dir / "tiers"
    lists_dir = work_dir / "lists"
    tiers_dir.mkdir(parents=True, exist_ok=True)
    lists_dir.mkdir(parents=True, exist_ok=True)
    labels_out.parent.mkdir(parents=True, exist_ok=True)

    journal = work_dir / "resweep-pending.json"
    _finish_resweep(journal, labels_out)

    if relabel_all:
        for old_jsonl in tiers_dir.glob("*.jsonl"):
            old_jsonl.unlink()
        if labels_out.exists():
            labels_out.unlink()

    preloaded_by_id: dict[str, dict[str, Any]] = {}
    partial_seed: dict[str, dict[str, Any]] = {}
    raw_preloaded, needs_compaction = (
        load_completed_label_records(labels_out)
        if (resume_sweeps or resweep_truncated) and not relabel_all
        else ({}, False)
    )
    for p in pages:
        pid = p["id"]
        rec = raw_preloaded.get(pid)
        fc = feat_cache.get(pid)
        if rec is None or fc is None:
            continue
        kept_for_page = {
            vn: rec["views"][vn]
            for vn, dim, crop_first, prune_mode in ALL_VIEWS
            if not _needs_resweep(
                rec["views"][vn], fc, dim, crop_first, prune_mode, model_sha256, resweep_truncated, max_new_tokens,
            )
        }
        if len(kept_for_page) == len(ALL_VIEWS):
            preloaded_by_id[pid] = rec
        else:
            partial_seed[pid] = kept_for_page
            needs_compaction = True
    if partial_seed:
        partial_views_kept = sum(map(len, partial_seed.values()))
        print(
            f"[step-b] refreshing {len(partial_seed)} pages "
            f"({partial_views_kept} unchanged view records reused)",
            flush=True,
        )

    # Map both original paths and cached crop paths back to page IDs.
    input_path_to_pid: dict[str, str] = {}
    for p in pages:
        pid = p["id"]
        orig_s = str(p["path"])
        input_path_to_pid[orig_s.lower() if os.name == "nt" else orig_s] = pid
        if fc := feat_cache.get(pid):
            for crop in (fc, *fc.get("fallback_crops", {}).values()):
                if cp_s := crop.get("crop_path"):
                    input_path_to_pid[cp_s.lower() if os.name == "nt" else cp_s] = pid

    if not relabel_all:
        with _resweep_transaction(journal, labels_out) as stage:
            for vn, dim, crop_first, prune_mode in ALL_VIEWS:
                # The label and every subgroup JSONL are independent resume sources.
                # Also handle interrupted tier sweeps that never produced a label.
                def discard(pid: str, record: dict) -> bool:
                    return pid in feat_cache and (
                        (pid in partial_seed and vn not in partial_seed[pid])
                        or _needs_resweep(
                            record, feat_cache[pid], dim, crop_first, prune_mode, model_sha256, resweep_truncated,
                            max_new_tokens,
                        )
                    )
                _load_tier_records(tiers_dir, vn, input_path_to_pid, discard, stage)

            if partial_seed:
                # A subsequent ordinary resume must not revive the obsolete complete
                # labels if a refreshed decode fails or this sweep is interrupted.
                stage(
                    labels_out,
                    (json.dumps(rec) + "\n" for pid, rec in raw_preloaded.items() if pid not in partial_seed),
                )

    if not resume_sweeps:
        preloaded_by_id.clear()
        partial_seed.clear()

    all_records: dict[str, dict[str, dict[str, Any]]] = {vn: {} for vn, _, _, _ in ALL_VIEWS}
    for p in pages:
        pid = p["id"]
        rec = preloaded_by_id.get(pid)
        if rec is not None:
            for vn, _, _, _ in ALL_VIEWS:
                all_records[vn][pid] = rec["views"][vn]
        elif pid in partial_seed:
            for vn, v_rec in partial_seed[pid].items():
                all_records[vn][pid] = v_rec

    remaining_pages = [
        p for p in pages
        if p["id"] in feat_cache and p["id"] not in preloaded_by_id
    ]
    print(
        f"[step-b] total={len(pages)} preloaded_labels={len(preloaded_by_id)} "
        f"remaining={len(remaining_pages)} resume_sweeps={resume_sweeps} relabel_all={relabel_all}",
        flush=True,
    )

    if not remaining_pages:
        return all_records, needs_compaction

    batch_len = len(remaining_pages) if sweep_batch_pages <= 0 else sweep_batch_pages
    batches = [remaining_pages[i : i + batch_len] for i in range(0, len(remaining_pages), batch_len)]

    for batch_idx, batch_pages in enumerate(batches, 1):
        print(
            f"[step-b] batch {batch_idx}/{len(batches)} ({len(batch_pages)} pages)",
            flush=True,
        )
        for view_name, dim, crop_first, prune_mode in ALL_VIEWS:
            done_by_pid = (
                {}
                if (relabel_all or not resume_sweeps) and batch_idx == 1
                else _load_tier_records(tiers_dir, view_name, input_path_to_pid)
            )
            todo_pages = [
                p for p in batch_pages
                if p["id"] not in all_records[view_name]
                and p["id"] not in done_by_pid
                and p["id"] in feat_cache
            ]
            print(
                f"[step-b] view={view_name:11s} batch={len(batch_pages)} "
                f"done={len(done_by_pid)} todo={len(todo_pages)}",
                flush=True,
            )

            if todo_pages:
                if not binary.exists():
                    raise FileNotFoundError(f"falcon-ocr binary not found: {binary}")
                if not model_dir.exists():
                    raise FileNotFoundError(f"model directory not found: {model_dir}")

                # Group todo pages by exact effective Rust flags so every page matches
                # `RoutePolicy::Adaptive` (`plan_route` + `recognize_first_with_crop`) bit-for-bit.
                groups: dict[tuple[int, int, str | None], list[str]] = defaultdict(list)
                for p in todo_pages:
                    fc = feat_cache[p["id"]]
                    eff_prune = fc.get("halo_prune", "safe") if prune_mode == "safe" else prune_mode
                    eff_dim, crop = _sweep_crop(fc, dim) if crop_first else (dim, {})
                    if crop_path := crop.get("crop_path"):
                        cw, ch = crop["crop_dims"]
                        # A prepared crop within the cap must not be upscaled.
                        min_dim = 16 if max(cw, ch) <= eff_dim and min(cw, ch) < 64 else 64
                        groups[(eff_dim, min_dim, eff_prune)].append(str(crop_path))
                    else:
                        groups[(eff_dim, 64, eff_prune)].append(str(p["path"]))

                # Separate subgroups whose resolution, minimum or pruning differs.
                primary_key = (dim, 64, prune_mode)
                for (eff_dim, min_dim, eff_prune), group_paths in sorted(
                    groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or "")
                ):
                    if (eff_dim, min_dim, eff_prune) == primary_key:
                        out_jsonl = tiers_dir / f"{view_name}.jsonl"
                        list_file = lists_dir / f"{view_name}_todo.txt"
                    else:
                        ptag = eff_prune.replace("-", "") if eff_prune else "dense"
                        tag = f"d{eff_dim}_m{min_dim}_precrop_{ptag}"
                        out_jsonl = tiers_dir / f"{view_name}.{tag}.jsonl"
                        list_file = lists_dir / f"{view_name}_{tag}_todo.txt"

                    win_exe = str(binary).lower().endswith(".exe")
                    cli_group_paths = [to_cli_arg(gp, win_exe) for gp in group_paths]
                    list_file.write_text("\n".join(cli_group_paths) + "\n", encoding="utf-8")
                    # Only the sweep can validate the image and model signatures.
                    # CLI resume could reuse a held page from an older sweep.
                    cmd = [
                        str(binary),
                        "--model", to_cli_arg(model_dir, win_exe),
                        "--mode", "w4",
                        "--batch-size", str(batch_size),
                        "run",
                        "--list", to_cli_arg(list_file, win_exe),
                        "--pipeline",
                        "--max-new-tokens", str(max_new_tokens),
                        "--min-dimension", str(min_dim),
                        "--max-dimension", str(eff_dim),
                        "--output", to_cli_arg(out_jsonl, win_exe),
                        "--keep-going",
                        "--progress",
                    ]
                    if eff_prune is not None:
                        cmd.extend(["--prune-patches", eff_prune])

                    print(f"[step-b] running {view_name} ({len(group_paths)} pages): {' '.join(cmd)}", flush=True)
                    previous_lines = _existing_line_count(out_jsonl)
                    proc = subprocess.run(cmd, check=False)
                    group_ids = [input_path_to_pid[p.lower() if os.name == "nt" else p] for p in group_paths]
                    signatures = {
                        raw: _view_signature(feat_cache[pid], dim, crop_first, prune_mode, model_sha256)
                        for raw, pid in zip(cli_group_paths, group_ids)
                    }
                    _stamp_new_views(out_jsonl, previous_lines, signatures)
                    after = _load_tier_records(tiers_dir, view_name, input_path_to_pid)
                    missing_after = set(group_ids).difference(after)
                    if missing_after:
                        raise RuntimeError(
                            f"falcon-ocr exited with code {proc.returncode} on {view_name} "
                            f"with {len(missing_after)} unrecorded pages"
                        )
                    if proc.returncode != 0:
                        print(
                            f"[step-b] warning: falcon-ocr exited {proc.returncode} on {view_name} "
                            f"(likely per-page --keep-going error); all pages recorded",
                            flush=True,
                        )

                done_by_pid = _load_tier_records(tiers_dir, view_name, input_path_to_pid)

            for p in batch_pages:
                pid = p["id"]
                if pid in done_by_pid:
                    all_records[view_name].setdefault(pid, done_by_pid[pid])

        # Incrementally append newly completed 7-view page records as each batch finishes.
        appended = 0
        with labels_out.open("a", encoding="utf-8") as fout:
            for p in batch_pages:
                pid = p["id"]
                if pid in preloaded_by_id:
                    continue
                if not all(pid in all_records[vn] for vn, _, _, _ in ALL_VIEWS):
                    continue
                views_compact = {
                    vn: _compact_view_record(all_records[vn][pid])
                    for vn, _, _, _ in ALL_VIEWS
                }
                page_tiers = evaluate_page_tiers(p["path"], views_compact, cer_tol, num_tol) or {}
                fout.write(json.dumps({"id": pid, "views": views_compact, "tiers": page_tiers}) + "\n")
                appended += 1
            fout.flush()
        print(
            f"[step-b] batch {batch_idx}/{len(batches)} appended {appended} records to {labels_out}",
            flush=True,
        )

    return all_records, needs_compaction


def _levenshtein(a: str | list[str], b: str | list[str]) -> int:
    """Compute exact Levenshtein edit distance (using `rapidfuzz` when available)."""
    try:
        from rapidfuzz.distance import Levenshtein
        return int(Levenshtein.distance(a, b))
    except ImportError:
        if len(a) < len(b):
            a, b = b, a
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            curr = [i]
            for j, cb in enumerate(b, 1):
                cost = 0 if ca == cb else 1
                curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
            prev = curr
        return prev[-1]


def _norm_ws(text: str) -> str:
    """NFC-normalize and collapse whitespace runs so indentation/newline formatting noise does not corrupt labels."""
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", text).split())


def evaluate_page_tiers(
    page_path: str | pathlib.Path,
    views_by_name: dict[str, dict[str, Any]],
    cer_tol: float,
    num_tol: float,
) -> dict[str, dict[str, Any]] | None:
    """Evaluate all 6 candidate tiers for a single 7-view page, including edit-distance regret."""
    d_rec = views_by_name.get("1536_dense")
    if not d_rec or "error" in d_rec or "text" not in d_rec:
        return None
    if any(t not in views_by_name for t in TIER_NAMES):
        return None

    dense_text = _norm_ws(str(d_rec["text"]))
    if len(dense_text) < 10 and int(d_rec.get("output_tokens", 0)) < 5:
        return None
    dense_finish = str(d_rec.get("finish_reason", ""))
    ref_loop = dense_finish in ("repetition", "length")
    dense_nums = _numeric_tokens(dense_text)

    gt_path = pathlib.Path(page_path).with_name("ground-truth.txt")
    gt_text: str | None = None
    ref_1536_dist = 0
    dense_gt_cer: float | None = None
    if gt_path.exists():
        gt_raw = _norm_ws(gt_path.read_text(encoding="utf-8-sig"))
        if gt_raw:
            gt_text = gt_raw
            ref_1536_dist = _levenshtein(dense_text, gt_text)
            dense_gt_cer = ref_1536_dist / max(1, len(gt_text))

    page_tiers: dict[str, dict[str, Any]] = {}
    for tier_name in TIER_NAMES:
        t_rec = views_by_name[tier_name]
        if "error" in t_rec or "text" not in t_rec:
            cand_dist = len(gt_text) if gt_text is not None else len(dense_text)
            regret_edits = max(0, cand_dist - ref_1536_dist)
            page_tiers[tier_name] = {
                "ok": 0,
                "stop_ok": False,
                "cer_ok": False,
                "num_ok": False,
                "has_gt": gt_text is not None,
                "cer_metric": 1.0,
                "num_err": 1.0,
                "finish_reason": "error",
                "cand_dist": int(cand_dist),
                "ref_dist": int(ref_1536_dist),
                "regret_edits": int(regret_edits),
                "cand_loop": False,
                "ref_loop": ref_loop,
            }
            continue

        tier_text = _norm_ws(str(t_rec["text"]))
        tier_finish = str(t_rec.get("finish_reason", ""))
        cand_loop = tier_finish in ("repetition", "length")
        stop_ok = (not cand_loop) or (ref_loop and tier_finish == dense_finish)

        if gt_text is not None and dense_gt_cer is not None:
            cand_dist = _levenshtein(tier_text, gt_text)
            tier_gt_cer = cand_dist / max(1, len(gt_text))
            cer_metric = tier_gt_cer - dense_gt_cer
            cer_ok = tier_gt_cer <= dense_gt_cer + cer_tol
        else:
            cand_dist = _levenshtein(tier_text, dense_text)
            cer_vs_dense = cand_dist / max(1, len(dense_text))
            cer_metric = cer_vs_dense
            cer_ok = cer_vs_dense <= cer_tol

        regret_edits = max(0, cand_dist - ref_1536_dist)

        if len(dense_nums) >= 3:
            tier_nums = _numeric_tokens(tier_text)
            num_err = _levenshtein(tier_nums, dense_nums) / len(dense_nums)
            num_ok = num_err <= num_tol
        else:
            num_err = 0.0
            num_ok = True

        ok = 1 if (stop_ok and cer_ok and num_ok) else 0
        page_tiers[tier_name] = {
            "ok": ok,
            "stop_ok": stop_ok,
            "cer_ok": cer_ok,
            "num_ok": num_ok,
            "has_gt": gt_text is not None,
            "cer_metric": float(cer_metric),
            "num_err": float(num_err),
            "finish_reason": tier_finish,
            "cand_dist": int(cand_dist),
            "ref_dist": int(ref_1536_dist),
            "regret_edits": int(regret_edits),
            "cand_loop": cand_loop,
            "ref_loop": ref_loop,
        }

    return page_tiers


def compute_tier_labels(
    pages: list[dict[str, Any]],
    feat_cache: dict[str, dict[str, Any]],
    sweep_records: dict[str, dict[str, dict[str, Any]]],
    cer_tol: float,
    num_tol: float,
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    """Step C (part 1): label every page and tier against `1536_dense` and optional `ground-truth.txt`."""
    valid_ids: list[str] = []
    labels: dict[str, dict[str, dict[str, Any]]] = {}

    for p in pages:
        pid = p["id"]
        if pid not in feat_cache:
            continue
        if any(pid not in sweep_records.get(vn, {}) for vn, _, _, _ in ALL_VIEWS):
            continue
        views_by_name = {vn: sweep_records[vn][pid] for vn, _, _, _ in ALL_VIEWS}
        page_tiers = evaluate_page_tiers(p["path"], views_by_name, cer_tol, num_tol)
        if page_tiers is None:
            continue
        valid_ids.append(pid)
        labels[pid] = page_tiers

    return valid_ids, labels


def fit_and_export_models(
    ids: list[str],
    feat_cache: dict[str, dict[str, Any]],
    sweep_records: dict[str, dict[str, dict[str, Any]]],
    labels: dict[str, dict[str, dict[str, Any]]],
    export_path: pathlib.Path,
    labels_out: pathlib.Path,
    needs_compaction: bool,
    cer_tol: float,
    num_tol: float,
    regret_scale: float,
    seed: int,
    neg_prior_scale: float = 1.6,
) -> dict[str, Any]:
    """Step C (part 2): fit 6 cost-sensitive GBDTs on 30 `LAYOUT_FEATURES`, verify raw_score parity, export v4 JSON."""
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from router_features import LAYOUT_FEATURES
    from train_trees import export, raw_score

    if not ids:
        raise RuntimeError("No labeled pages available to fit W4 v5 router models.")

    if needs_compaction or not labels_out.exists():
        existing_completed, _ = load_completed_label_records(labels_out)
        merged: dict[str, dict[str, Any]] = dict(existing_completed)
        for pid in ids:
            merged[pid] = {
                "id": pid,
                "views": {vn: _compact_view_record(sweep_records[vn][pid]) for vn, _, _, _ in ALL_VIEWS},
                "tiers": labels[pid],
            }
        labels_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_labels = labels_out.with_suffix(".tmp.jsonl")
        with tmp_labels.open("w", encoding="utf-8") as fout:
            for rec in merged.values():
                fout.write(json.dumps(rec) + "\n")
        tmp_labels.replace(labels_out)

    X = np.asarray([feat_cache[pid]["features"] for pid in ids], dtype=np.float64)
    assert X.shape == (len(ids), 30), f"Expected (N, 30), got {X.shape}"
    assert np.isfinite(X).all(), "Non-finite values in LAYOUT_FEATURES matrix"

    print(
        f"[step-c] fitting 6 cost-sensitive W4 v5 GBDTs on {len(ids)} pages x 30 LAYOUT_FEATURES "
        f"(cer_tol={cer_tol}, num_tol={num_tol}, regret_scale={regret_scale})",
        flush=True,
    )

    n_val = max(1, int(0.15 * len(ids)))
    perm = np.random.RandomState(seed).permutation(len(ids))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    min_leaf = min(20, max(1, len(ids) // 10))

    exported: dict[str, dict[str, Any]] = {}
    for name in TIER_NAMES:
        y = np.array([labels[pid][name]["ok"] for pid in ids], dtype=np.int32)
        regret_edits = np.array([float(labels[pid][name]["regret_edits"]) for pid in ids], dtype=np.float64)
        cand_loop = np.array([bool(labels[pid][name]["cand_loop"]) for pid in ids], dtype=bool)
        ref_loop = np.array([bool(labels[pid][name]["ref_loop"]) for pid in ids], dtype=bool)
        if regret_scale > 0.0:
            raw_w = (
                1.0
                + np.minimum(25.0, regret_edits / regret_scale)
                + np.where(cand_loop & ~ref_loop, 8.0, 0.0)
            )
            if name == "1536_safe":
                # Preserve the unweighted class prior on `1536_safe` so `24px` margin
                # crop + safe/scan-safe blank-patch pruning at `CAP = 1536` is not suppressed
                # into uncropped `1536_dense`, while still concentrating negative
                # weights on high-regret / looping pages within `y == 0`.
                sample_weight = np.ones(len(ids), dtype=np.float64)
                neg_mask = y == 0
                if bool(neg_mask.any()):
                    sample_weight[neg_mask] = raw_w[neg_mask] / max(1e-9, float(raw_w[neg_mask].mean()))
            elif neg_prior_scale > 0.0:
                # Calibrated prior-preserving regret weighting on `< 1536` heads:
                # keeps exact proportional edit/loop penalties inside `y == 0` while
                # capping aggregate negative class prior inflation to `neg_prior_scale`.
                sample_weight = np.ones(len(ids), dtype=np.float64)
                neg_mask = y == 0
                if bool(neg_mask.any()):
                    sample_weight[neg_mask] = (
                        raw_w[neg_mask] / max(1e-9, float(raw_w[neg_mask].mean())) * neg_prior_scale
                    )
            else:
                sample_weight = raw_w
        else:
            sample_weight = np.ones(len(ids), dtype=np.float64)

        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())

        if n_pos == 0 or n_neg == 0:
            # Degenerate constant target (e.g., 100% ok on 1536_safe or tiny synthetic fixture).
            const_logit = 10.0 if n_pos == len(y) else -10.0
            exp = {"baseline": const_logit, "trees": [[[0.0]]]}
            exported[name] = exp
            print(
                f"  {name:10s}: ok={100 * y.mean():5.1f}%  val_AUC=  N/A  "
                f"(constant class -> single-leaf baseline={const_logit:+.1f})",
                flush=True,
            )
            continue

        tr_y = y[tr_idx]
        va_y = y[va_idx]
        if len(set(tr_y.tolist())) > 1 and len(set(va_y.tolist())) > 1:
            tr_min_class = min(int((tr_y == 0).sum()), int((tr_y == 1).sum()))
            use_es_val = len(tr_idx) >= 100 and tr_min_class >= 10
            clf_val = HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.05,
                max_leaf_nodes=20,
                min_samples_leaf=min(min_leaf, max(1, len(tr_idx) // 4)),
                early_stopping=use_es_val,
                random_state=seed,
            ).fit(X[tr_idx], tr_y, sample_weight=sample_weight[tr_idx])
            auc_str = f"{roc_auc_score(va_y, clf_val.predict_proba(X[va_idx])[:, 1]):.3f}"
        else:
            auc_str = "0.500"

        min_class = min(n_pos, n_neg)
        use_es = len(ids) >= 100 and min_class >= 10
        clf = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=20,
            min_samples_leaf=min_leaf,
            early_stopping=use_es,
            random_state=seed,
        ).fit(X, y, sample_weight=sample_weight)
        exp = export(clf)

        for i in range(min(64, len(X))):
            got = raw_score(exp, list(X[i]))
            expected = float(clf._raw_predict(X[i : i + 1])[0, 0])
            assert got == expected, f"raw_score parity mismatch on {name} row {i}: {got} != {expected}"

        exported[name] = exp
        print(
            f"  {name:10s}: ok={100 * y.mean():5.1f}%  val_AUC={auc_str}  "
            f"trees={clf.n_iter_:3d}  nodes={sum(len(t) for t in exp['trees']):4d}  "
            f"mean_w={sample_weight.mean():.2f} max_w={sample_weight.max():.1f}",
            flush=True,
        )

    payload = {
        "version": 4,
        "cap": CAP,
        "features": list(LAYOUT_FEATURES),
        "tiers": TIER_NAMES,
        "models": exported,
    }
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        f"[step-c] exported {export_path} ({export_path.stat().st_size / 1024:.1f} KiB)",
        flush=True,
    )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the free-running W4 v5 30-feature router trainer."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--binary",
        type=pathlib.Path,
        default=ROOT / "target" / "release" / ("falcon-ocr.exe" if os.name == "nt" else "falcon-ocr"),
        help="Path to the compiled falcon-ocr binary (default: native release build)",
    )
    ap.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=ROOT / "artifacts" / "model",
        help="Directory holding the packed W4 model and tokenizer",
    )
    ap.add_argument(
        "--pages-list",
        type=pathlib.Path,
        action="append",
        required=True,
        help="Repeatable .txt, .json, or .jsonl list of router training pages",
    )
    ap.add_argument(
        "--protected-manifests",
        type=pathlib.Path,
        nargs="*",
        action="extend",
        default=None,
        help=(
            "Protected evaluation/calibration manifests (.json, .jsonl, .txt) checked by "
            "canonical page ID and image SHA-256 before training (default: reference/english-gate-v1-*.json)"
        ),
    )
    ap.add_argument(
        "--work-dir",
        type=pathlib.Path,
        default=ROOT / "artifacts" / "router-v5",
        help="Resumable working directory for feature cache, cropped PNGs, and tier JSONLs",
    )
    ap.add_argument(
        "--labels-out",
        type=pathlib.Path,
        default=None,
        help="Path to incremental 7-view labels JSONL (default: <work-dir>/w4_v5_labels.jsonl)",
    )
    ap.add_argument(
        "--resume-sweeps",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse completed 7-view records from --labels-out (default: True when --labels-out already exists)",
    )
    ap.add_argument(
        "--relabel-all",
        action="store_true",
        help="Force fresh sweeps across all pages and overwrite --labels-out and work-dir/tiers",
    )
    ap.add_argument(
        "--export",
        type=pathlib.Path,
        default=ROOT / "src" / "router" / "trees_w4.json",
        help="Output path for the exported version-4 W4 router JSON",
    )
    ap.add_argument("--max-pages", type=int, default=0, help="Optional stratified cap on total pages (0 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=6144, help="Output token budget per tier sweep (default: 6144)")
    ap.add_argument(
        "--resweep-truncated",
        action="store_true",
        help="Invalidate cached label records that hit `length` or whose ScanSafe/adaptive-crop view changed",
    )
    ap.add_argument("--cer-tol", type=float, default=0.015, help="Max allowed CER increase vs 1536_dense / GT")
    ap.add_argument("--num-tol", type=float, default=0.015, help="Max allowed numeric-token Levenshtein error vs 1536_dense")
    ap.add_argument(
        "--regret-scale",
        type=float,
        default=160.0,
        help="Edit-distance divisor for cost-sensitive regret sample weighting (0 = uniform, default: 160.0)",
    )
    ap.add_argument(
        "--neg-prior-scale",
        type=float,
        default=1.6,
        help="Target mean weight of y==0 samples on <1536 heads when > 0 (0 = unnormalized raw_w, default: 1.6)",
    )
    ap.add_argument(
        "--sweep-batch-pages",
        type=int,
        default=64,
        help="Pages per incremental Rust sweep batch appended to --labels-out (0 = single batch)",
    )
    ap.add_argument("--batch-size", type=str, default="auto", help="Batch size passed to `falcon-ocr --batch-size`")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Parallel workers for Step A")
    ap.add_argument("--seed", type=int, default=20261201, help="Random seed for validation split and GBDTs")
    return ap


def main() -> None:
    """Run Steps A, B, and C end-to-end with full resumability."""
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.regret_scale < 0.0:
        raise ValueError(f"--regret-scale must be >= 0, got {args.regret_scale}")

    work_dir = resolve_host_path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    binary = resolve_host_path(args.binary)
    model_dir = resolve_host_path(args.model_dir)
    export_path = resolve_host_path(args.export)
    labels_out = resolve_host_path(args.labels_out) if args.labels_out is not None else (work_dir / "w4_v5_labels.jsonl")

    if args.relabel_all:
        resume_sweeps = False
    elif args.resume_sweeps is not None:
        resume_sweeps = bool(args.resume_sweeps)
    else:
        resume_sweeps = labels_out.exists()

    pages = load_pages_list(args.pages_list)
    if not pages:
        raise ValueError("No pages loaded from --pages-list")
    decontam_stats = verify_decontamination(pages, args.protected_manifests)
    print(
        f"[decontam] verified {decontam_stats['checked_pages']} pages against "
        f"{decontam_stats['manifests']} protected manifests "
        f"(ids={decontam_stats['protected_ids']}, shas={decontam_stats['protected_shas']})",
        flush=True,
    )
    if args.max_pages > 0 and len(pages) > args.max_pages:
        import random
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in pages:
            src = p["id"].split("/")[0] if "/" in p["id"] else "corpus"
            by_src[src].append(p)
        rng = random.Random(args.seed)
        for grp in by_src.values():
            rng.shuffle(grp)
        sampled: list[dict[str, Any]] = []
        while len(sampled) < args.max_pages:
            progressed = False
            for src in sorted(by_src):
                if by_src[src]:
                    sampled.append(by_src[src].pop())
                    progressed = True
                    if len(sampled) >= args.max_pages:
                        break
            if not progressed:
                break
        pages = sampled
        print(f"[router-v5] stratified sample selected {len(pages)} disjoint pages", flush=True)

    feat_cache = step_a_feature_cache(pages, work_dir, max(1, args.workers))
    sweep_records, needs_compaction = step_b_rust_sweep(
        pages=pages,
        feat_cache=feat_cache,
        binary=binary,
        model_dir=model_dir,
        work_dir=work_dir,
        labels_out=labels_out,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        cer_tol=args.cer_tol,
        num_tol=args.num_tol,
        resume_sweeps=resume_sweeps,
        relabel_all=args.relabel_all,
        sweep_batch_pages=args.sweep_batch_pages,
        resweep_truncated=args.resweep_truncated,
    )
    ids, labels = compute_tier_labels(
        pages=pages,
        feat_cache=feat_cache,
        sweep_records=sweep_records,
        cer_tol=args.cer_tol,
        num_tol=args.num_tol,
    )
    fit_and_export_models(
        ids=ids,
        feat_cache=feat_cache,
        sweep_records=sweep_records,
        labels=labels,
        export_path=export_path,
        labels_out=labels_out,
        needs_compaction=needs_compaction,
        cer_tol=args.cer_tol,
        num_tol=args.num_tol,
        regret_scale=args.regret_scale,
        seed=args.seed,
        neg_prior_scale=args.neg_prior_scale,
    )


if __name__ == "__main__":
    main()
