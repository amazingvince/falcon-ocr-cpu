#!/usr/bin/env python3
"""Build strictly decontaminated 8,192-token BF16 teacher transcripts and V5.1 long-context index.

Pipeline:
  1. Strict decontamination against protected evaluation/calibration/router
     manifests (defaulting to `reference/english-gate-v1-*.json` plus any
     user-supplied `--protected-manifests` / `--blocklist-json`) via canonical
     page keys, normalized paths, SHA-256 hashes, and 4-rotation 64-bit dHash
     (Hamming distance <= 3).
  2. Candidate selection of truncated long pages (len >= 4080 OR missing stop
     token with len >= 2800) from v25_english_index.jsonl (cap 700) plus up to
     100 non-duplicate len >= 4080 pages from stage3_index.jsonl.
  3. Parity sanity check on 2 short pages (len < 300) comparing KV-cached
     FalconOCRForCausalLM (BF16 body + FP32 output.weight) against
     train_qat_v5.py's non-cached teacher forward pass (>= 99% greedy match).
  4. Greedy KV-cached BF16 + FP32 LM head generation up to max_new_tokens=8192
     with periodic n-gram repetition loop filtering and incremental JSONL saving.
  5. Merge clean 8k transcripts with clean v25 records, carve out stratified
     long_val_36.json (excluding those 36 IDs from v51_longctx_index.jsonl),
     and write dataset_summary.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import pathlib
import random
import re
import sys
import time

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.qat.train_qat as tq  # noqa: E402
import research.qat.train_qat_v2 as v2  # noqa: E402
import research.qat.train_qat_v3_sparse as v3  # noqa: E402

DEFAULT_MODEL_DIR = ROOT / "artifacts" / "model"

GENERIC_IMAGE_NAMES = frozenset(
    {"source.png", "source.jpg", "source.jpeg", "canonical-rgb.png"}
)
STOP_TOKEN_IDS = frozenset({11, 263})
EOS_ID = 11
EOQ_ID = 263

TABLE_SOURCES = frozenset({"hf_fintabnet", "hf_pubtabnet", "hf_doclaynet_v12", "doclaynet"})
NEWSPAPER_SOURCES = frozenset({"loc_newspapers", "olmocr_loc"})
MULTICOL_SOURCES = frozenset({"olmocr_documents", "pdfa", "idl", "olmocr_books", "olmocr_archives"})


def ensure_cuda_device(require_gpu_substr: str | None = None) -> str:
    """Verify CUDA is available and optionally require a device-name substring."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    name = torch.cuda.get_device_name(0)
    if require_gpu_substr and require_gpu_substr not in name:
        raise RuntimeError(
            f"Active CUDA device {name!r} does not match --require-gpu-substr={require_gpu_substr!r}"
        )
    return name


def to_wsl_path(raw: str) -> pathlib.Path:
    """Convert Windows or relative path string to normalized WSL pathlib.Path."""
    s = raw.strip().replace("\\", "/")
    if len(s) > 2 and s[1] == ":" and s[2] == "/":
        s = f"/mnt/{s[0].lower()}{s[2:]}"
    p = pathlib.Path(s)
    if not p.is_absolute():
        p = ROOT / p
    return pathlib.Path(os.path.normpath(str(p)))


def normalize_path_key(raw: str) -> str:
    """Canonical lowercase POSIX path string for exact path comparison (zero syscalls)."""
    p = to_wsl_path(raw)
    return os.path.normpath(str(p)).replace("\\", "/").lower()


def compute_dhash64(im: Image.Image) -> int:
    """Compute standard 64-bit horizontal difference hash (9x8 LANCZOS grayscale)."""
    g = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def compute_4rot_dhashes(im: Image.Image) -> tuple[int, int, int, int]:
    """Compute 64-bit dHashes for 0, 90, 180, and 270 degree rotations."""
    h0 = compute_dhash64(im)
    h90 = compute_dhash64(im.transpose(Image.Transpose.ROTATE_90))
    h180 = compute_dhash64(im.transpose(Image.Transpose.ROTATE_180))
    h270 = compute_dhash64(im.transpose(Image.Transpose.ROTATE_270))
    return (h0, h90, h180, h270)


def fingerprint_file(path_str: str) -> tuple[str, str, tuple[int, int, int, int]] | None:
    """Compute (path_str, sha256_hex, 4-rot dHashes) for an image path."""
    p = to_wsl_path(path_str)
    if not p.exists():
        return None
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        dhashes = compute_4rot_dhashes(im)
    return (str(p), sha, dhashes)


def _popcount64_u64(arr: np.ndarray) -> np.ndarray:
    """Vectorized uint64 population count in NumPy."""
    x = arr.copy()
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    mul = np.uint64(0x0101010101010101)
    x = x - ((x >> np.uint64(1)) & m1)
    x = (x & m2) + ((x >> np.uint64(2)) & m2)
    x = (x + (x >> np.uint64(4))) & m4
    return ((x * mul) >> np.uint64(56)).astype(np.uint8)


class DecontamBlocklist:
    """Strict blocklist across keys, normalized paths, SHA-256, and 4-rot dHash."""

    def __init__(
        self,
        blocked_ids: set[str],
        blocked_dir_keys: set[str],
        blocked_basenames: set[str],
        blocked_paths: set[str],
        blocked_shas: set[str],
        blocked_dhashes: np.ndarray,
    ) -> None:
        self.blocked_ids = blocked_ids
        self.blocked_dir_keys = blocked_dir_keys
        self.blocked_basenames = blocked_basenames
        self.blocked_paths = blocked_paths
        self.blocked_shas = blocked_shas
        self.blocked_dhashes = blocked_dhashes  # shape (M,), dtype=uint64

    @classmethod
    def build(
        cls,
        cache_path: pathlib.Path | None = None,
        workers: int = 16,
        blocklist_json: pathlib.Path | None = None,
        protected_manifests: list[pathlib.Path] | None = None,
    ) -> "DecontamBlocklist":
        """Load and fingerprint protected evaluation/calibration/router manifests."""
        blocked_ids: set[str] = set()
        blocked_dir_keys: set[str] = set()
        blocked_basenames: set[str] = set()
        blocked_paths: set[str] = set()
        blocked_shas: set[str] = set()
        dhash_set: set[int] = set()

        if blocklist_json is not None and blocklist_json.exists():
            raw_bl = json.loads(blocklist_json.read_text(encoding="utf-8"))
            for hx in raw_bl:
                dhash_set.add(int(str(hx).strip(), 16))

        protected_img_files: set[str] = set()

        def register_path(raw_p: str) -> None:
            wsl_p = to_wsl_path(raw_p)
            blocked_paths.add(normalize_path_key(raw_p))
            blocked_paths.add(str(wsl_p).lower())
            if wsl_p.name in GENERIC_IMAGE_NAMES:
                blocked_dir_keys.add(wsl_p.parent.name.lower())
                for sib in list(wsl_p.parent.glob("source.*")) + [
                    wsl_p.parent / "canonical-rgb.png"
                ]:
                    if sib.exists():
                        protected_img_files.add(str(sib))
                        blocked_paths.add(normalize_path_key(str(sib)))
            else:
                stem_l = wsl_p.stem.lower()
                if len(stem_l) >= 16 and not re.fullmatch(r"page_\d+", stem_l):
                    blocked_basenames.add(wsl_p.name.lower())
            if wsl_p.exists():
                protected_img_files.add(str(wsl_p))

        def register_record(item: dict) -> None:
            rid = str(item.get("id", "")).strip()
            if rid:
                blocked_ids.add(rid)
                tail = rid.split("/")[-1].split(":")[-1]
                if len(tail) >= 12 and all(c in "0123456789abcdefABCDEF" for c in tail):
                    blocked_dir_keys.add(tail.lower())
            for sha_key in (
                "source_sha256",
                "canonical_png_sha256",
                "rgb_sha256",
                "reviewed_source_sha256",
                "sha256",
                "image_sha256",
            ):
                val = item.get(sha_key)
                if isinstance(val, str) and len(val.strip()) == 64:
                    blocked_shas.add(val.strip().lower())
            dh = item.get("difference_hash_64")
            if isinstance(dh, str) and dh.strip():
                try:
                    # Corpus locks encode left > right. Reversing the 8x8
                    # bit grid gives our right > left hash at 180 degrees,
                    # one of the four rotations we check. Ties stay zero.
                    bits = format(int(dh.strip(), 16), "064b")
                    dhash_set.add(int(bits[::-1], 2))
                except ValueError:
                    pass
            for path_key in ("path", "source_path", "canonical_path", "reviewed_source_path"):
                if item.get(path_key):
                    register_path(str(item[path_key]))

        manifests = (
            sorted((ROOT / "reference").glob("english-gate-v1-*.json"))
            if protected_manifests is None and (ROOT / "reference").is_dir()
            else list(protected_manifests or ())
        )
        for mf_path in manifests:
            if not mf_path.exists():
                raise FileNotFoundError(f"Protected manifest not found: {mf_path}")
            suffix = mf_path.suffix.lower()
            raw_text = mf_path.read_text(encoding="utf-8-sig")
            if suffix == ".json":
                payload = json.loads(raw_text)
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
                        register_record(row)
                    elif isinstance(row, str) and row.strip():
                        register_path(row.strip())
            elif suffix == ".jsonl":
                for line in raw_text.splitlines():
                    if line.strip():
                        row = json.loads(line)
                        if isinstance(row, dict):
                            register_record(row)
            else:
                for line in raw_text.splitlines():
                    raw = line.strip()
                    if raw and not raw.startswith("#"):
                        register_path(raw)

        sorted_files = sorted(protected_img_files)
        # The effective protection policy includes manifest metadata, loose hashes
        # and the current versions of the images whose fingerprints we cached.
        inputs = [sorted(blocked_ids), sorted(blocked_dir_keys), sorted(blocked_basenames),
                  sorted(blocked_paths), sorted(blocked_shas), sorted(dhash_set),
                  [(path, file_stamp(path)) for path in sorted_files]]
        inputs_sha256 = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
        if cache_path is not None and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("inputs_sha256") == inputs_sha256:
                return cls(
                    blocked_ids=set(cached["blocked_ids"]),
                    blocked_dir_keys=set(cached["blocked_dir_keys"]),
                    blocked_basenames=set(cached["blocked_basenames"]),
                    blocked_paths=set(cached["blocked_paths"]),
                    blocked_shas=set(cached["blocked_shas"]),
                    blocked_dhashes=np.array(cached["blocked_dhashes"], dtype=np.uint64),
                )

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(fingerprint_file, sorted_files):
                if res is None:
                    continue
                _, sha, dhashes = res
                blocked_shas.add(sha)
                dhash_set.update(dhashes)

        arr = np.array(sorted(dhash_set), dtype=np.uint64)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "inputs_sha256": inputs_sha256,
                        "blocked_ids": sorted(blocked_ids),
                        "blocked_dir_keys": sorted(blocked_dir_keys),
                        "blocked_basenames": sorted(blocked_basenames),
                        "blocked_paths": sorted(blocked_paths),
                        "blocked_shas": sorted(blocked_shas),
                        "blocked_dhashes": arr.tolist(),
                    }
                ),
                encoding="utf-8",
            )
        return cls(
            blocked_ids=blocked_ids,
            blocked_dir_keys=blocked_dir_keys,
            blocked_basenames=blocked_basenames,
            blocked_paths=blocked_paths,
            blocked_shas=blocked_shas,
            blocked_dhashes=arr,
        )

    def match_metadata(self, rec: dict) -> str | None:
        """Check fast metadata keys/paths before reading image bytes."""
        rid = str(rec.get("id", ""))
        if rid in self.blocked_ids:
            return "id"
        tail = rid.split("/")[-1].split(":")[-1].lower()
        if tail in self.blocked_dir_keys:
            return "dir_key_id"
        raw_p = str(rec.get("path", ""))
        if raw_p:
            norm = normalize_path_key(raw_p)
            if norm in self.blocked_paths or str(to_wsl_path(raw_p)).lower() in self.blocked_paths:
                return "path"
            wsl_p = to_wsl_path(raw_p)
            if wsl_p.name in GENERIC_IMAGE_NAMES:
                if wsl_p.parent.name.lower() in self.blocked_dir_keys:
                    return "dir_key_path"
            elif wsl_p.name.lower() in self.blocked_basenames:
                return "basename"
        return None

    def match_fingerprints_batch(
        self, fps: list[tuple[str, tuple[int, int, int, int]]], hamming_thresh: int = 3
    ) -> list[str | None]:
        """Vectorized SHA-256 + 4-rotation dHash check (exact ham==0, fuzzy ham<=3 on non-degenerate hashes)."""
        reasons: list[str | None] = [None] * len(fps)
        if not fps:
            return reasons
        bl = self.blocked_dhashes
        bl_pop = _popcount64_u64(bl)
        bl_nondeg = (bl_pop >= 12) & (bl_pop <= 52)  # (M,)
        hs = np.array([fp[1] for fp in fps], dtype=np.uint64)  # (N, 4)
        hs_pop = _popcount64_u64(hs)
        hs_nondeg = (hs_pop >= 12) & (hs_pop <= 52)  # (N, 4)
        chunk = 256
        for s in range(0, len(fps), chunk):
            e = min(s + chunk, len(fps))
            sub = hs[s:e]  # (C, 4)
            sub_nondeg = hs_nondeg[s:e]  # (C, 4)
            xor = sub.reshape(-1, 1) ^ bl.reshape(1, -1)
            dists = _popcount64_u64(xor).reshape(e - s, 4, bl.shape[0])
            exact_hit = (dists == 0).any(axis=(1, 2))
            both_nondeg = sub_nondeg[:, :, None] & bl_nondeg[None, None, :]
            fuzzy_hit = (both_nondeg & (dists <= hamming_thresh)).any(axis=(1, 2))
            for i in range(e - s):
                sha = fps[s + i][0]
                if sha in self.blocked_shas:
                    reasons[s + i] = "sha256"
                elif bool(exact_hit[i]):
                    reasons[s + i] = "dhash_exact"
                elif bool(fuzzy_hit[i]):
                    reasons[s + i] = f"dhash_ham<={hamming_thresh}"
        return reasons


def file_stamp(path: str) -> list[int] | None:
    """Identify the on-disk image version used for a fingerprint."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def load_or_compute_fingerprints(
    paths: list[str], cache_path: pathlib.Path, workers: int = 16
) -> dict[str, tuple[str, tuple[int, int, int, int]]]:
    """Load cached (sha256, 4-rot dHashes) and compute only missing paths."""
    cache: dict[str, tuple[str, tuple[int, int, int, int]]] = {}
    unique_paths = {str(to_wsl_path(p)) for p in paths}
    stamps = {path: file_stamp(path) for path in unique_paths}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if stamps.get(row["path"]) is not None and row.get("stamp") == stamps[row["path"]]:
                    cache[row["path"]] = (row["sha256"], tuple(row["dhashes"]))

    missing = sorted(path for path, stamp in stamps.items() if stamp is not None and path not in cache)
    if missing:
        print(f"[decontam] fingerprinting {len(missing)} new images (cached={len(cache)})...", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex, cache_path.open(
            "a", encoding="utf-8"
        ) as out_f:
            for i, res in enumerate(ex.map(fingerprint_file, missing), 1):
                if res is None:
                    continue
                p_str, sha, dhs = res
                cache[p_str] = (sha, dhs)
                out_f.write(json.dumps({"path": p_str, "stamp": stamps[p_str], "sha256": sha, "dhashes": list(dhs)}) + "\n")
                if i % 5000 == 0:
                    dt = time.time() - t0
                    print(f"[decontam]   fingerprinted {i}/{len(missing)} ({i/max(dt,1e-6):.1f} img/s)", flush=True)
    return cache


def decontaminate_records(
    records: list[dict],
    blocklist: DecontamBlocklist,
    fp_cache: dict[str, tuple[str, tuple[int, int, int, int]]],
) -> tuple[list[dict], Counter]:
    """Filter records against metadata + SHA-256 + 4-rotation dHash<=6."""
    rej_counts: Counter = Counter()
    stage1: list[tuple[dict, tuple[str, tuple[int, int, int, int]]]] = []
    for r in records:
        if r.get("crop_view", False):
            rej_counts["crop_view"] += 1
            continue
        meta_reason = blocklist.match_metadata(r)
        if meta_reason is not None:
            rej_counts[meta_reason] += 1
            continue
        p_str = str(to_wsl_path(r["path"]))
        fp = fp_cache.get(p_str)
        if fp is None:
            rej_counts["missing_file"] += 1
            continue
        stage1.append((r, fp))

    fps = [fp for _, fp in stage1]
    fp_reasons = blocklist.match_fingerprints_batch(fps, hamming_thresh=3)
    clean: list[dict] = []
    for (r, _), reason in zip(stage1, fp_reasons):
        if reason is not None:
            rej_counts[reason] += 1
        else:
            clean.append(r)
    return clean, rej_counts


def is_truncated_candidate(rec: dict) -> bool:
    """True for non-crop records truncated at ~4096 or missing stop token with len >= 2800."""
    if rec.get("crop_view", False):
        return False
    tids = rec.get("token_ids", [])
    n = len(tids)
    if n >= 4080:
        return True
    missing_stop = (n == 0) or (tids[-1] not in STOP_TOKEN_IDS)
    return missing_stop and n >= 2800


def candidate_priority(rec: dict) -> tuple[int, int, int]:
    """Prioritize tables + newspapers + multi-column docs, then length."""
    src = rec["id"].split("/")[0]
    has_table = bool(rec.get("has_table", False)) or (src in TABLE_SOURCES)
    is_news = src in NEWSPAPER_SOURCES
    is_multi = src in MULTICOL_SOURCES
    tier = 2 if (has_table or is_news) else (1 if is_multi else 0)
    return (tier, 1 if has_table else 0, len(rec.get("token_ids", [])))


def detect_trailing_loop(tokens: list[int], min_repeats: int = 12, max_period: int = 32) -> tuple[bool, int]:
    """Check if `tokens` ends with `>= min_repeats` consecutive copies of a 1..max_period pattern."""
    n = len(tokens)
    for p in range(1, max_period + 1):
        need = min_repeats * p
        if n < need:
            break
        pat = tokens[-p:]
        if tokens[-need:] == pat * min_repeats:
            return True, p
    return False, 0


def has_any_loop(tokens: list[int], min_repeats: int = 12, max_period: int = 32) -> bool:
    """Scan full generated transcript for degenerate periodic repetition."""
    n = len(tokens)
    for p in range(1, max_period + 1):
        need = min_repeats * p
        if n < need:
            break
        # Each match extends a periodic run by one token beyond its first
        # period. Checking every offset also catches loops between probes.
        matches = 0
        for i in range(n):
            matches = matches + 1 if i >= p and tokens[i] == tokens[i - p] else 0
            if matches >= need - p:
                return True
    return False


def has_extreme_repetition(tokens: list[int]) -> bool:
    """Detect non-periodic extreme repetition when hitting max_new_tokens."""
    if len(tokens) < 512:
        return False
    tail = tokens[-1024:]
    counts = Counter(tail)
    top3 = sum(c for _, c in counts.most_common(3))
    if top3 / len(tail) > 0.72:
        return True
    # Also check 4-gram diversity in last 1024 tokens (catches paragraph-level loops)
    if len(tail) >= 64:
        grams = {tuple(tail[i : i + 4]) for i in range(len(tail) - 3)}
        if len(grams) / (len(tail) - 3) < 0.25:
            return True
    return False


def load_teacher_models(model_dir: pathlib.Path, device: torch.device):
    """Load KV-cached BF16 teacher + FP32 LM head (and uncached v5 teacher if needed)."""
    mod = tq.import_falcon_module(model_dir)
    # Patch decode flex_attention to dynamic=True so varying KV length t1 compiles once
    # instead of recompiling for every decode step.
    attn_mod = sys.modules.get("pinned_falcon_ocr_qat.attention")
    if attn_mod is not None:
        from torch.nn.attention.flex_attention import flex_attention as _flex_attn

        dyn_decode = torch.compile(_flex_attn, dynamic=True, fullgraph=True)
        attn_mod.compiled_flex_attn_decode = dyn_decode
        mod.compiled_flex_attn_decode = dyn_decode
    config = mod.FalconOCRConfig.from_json_file(str(model_dir / "config.json"))
    config._name_or_path = str(model_dir.resolve())
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir.resolve()), local_files_only=True, trust_remote_code=True
    )
    source = load_file(str(model_dir / "model.safetensors"))
    fp32_out = source["output.weight"].float().to(device)

    t_model = mod.FalconOCRForCausalLM(config)
    t_model.load_state_dict(source, strict=True, assign=True)
    for _, param in t_model.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.bfloat16)
        param.requires_grad_(False)
    t_model.freqs_cis_golden = source["freqs_cis_golden"].float().to(device)
    t_model._weights_fused = False
    t_model._ensure_device_buffers()
    t_model.eval()
    t_model._pad_token_id = tokenizer.convert_tokens_to_ids("<|pad|>")
    # Bypass BF16 output linear; compute logits on last token in FP32 via fp32_out.
    t_model.output = nn.Identity()
    t_model.compile_model()
    return mod, config, tokenizer, source, fp32_out, t_model


def evaluate_loop_status(
    generated: list[int], finished: bool, early_looped: bool
) -> bool:
    """Flag degenerate teacher repetition while allowing legitimate finished HTML tables."""
    if early_looped:
        return True
    if not finished:
        if detect_trailing_loop(generated, min_repeats=12, max_period=32)[0]:
            return True
        if detect_trailing_loop(generated, min_repeats=4, max_period=256)[0]:
            return True
        if has_any_loop(generated[-1024:], min_repeats=12, max_period=32):
            return True
        if has_extreme_repetition(generated):
            return True
        return False
    # Finished cleanly with stop token: only reject extreme/runaway loops
    return (
        has_any_loop(generated, min_repeats=32, max_period=32)
        or detect_trailing_loop(generated, min_repeats=4, max_period=256)[0]
        or has_extreme_repetition(generated)
    )


@torch.inference_mode()
def kv_greedy_transcribe_batch(
    t_model,
    mod,
    config,
    tokenizer,
    fp32_out: torch.Tensor,
    image_paths: list[str],
    device: torch.device,
    max_new_limit: int = 8192,
    check_loop_early: bool = True,
) -> list[dict]:
    """Run exact BF16 + FP32 LM head KV-cached greedy transcription on a batch of pages."""
    pad_id = t_model._pad_token_id
    pairs = []
    for image_path in image_paths:
        with Image.open(to_wsl_path(image_path)) as im:
            pairs.append((im.convert("RGB"), tq.PROMPT))

    bi = mod.process_batch(
        tokenizer,
        config,
        pairs,
        max_length=config.max_seq_len,
        min_dimension=64,
        max_dimension=1536,
    )
    bi_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in bi.items()}
    tokens = bi_dev["tokens"]
    B, prompt_len = tokens.size()
    max_new_tokens = min(max_new_limit, 16384 - prompt_len)
    S = min(16384, ((prompt_len + max_new_tokens + 127) // 128) * 128)

    kv_cache = mod.KVCache(
        max_batch_size=B,
        max_seq_length=S,
        n_heads=config.n_heads,
        head_dim=config.head_dim,
        num_layers=config.n_layers,
    )
    padded_tokens = torch.full((B, S), pad_id, dtype=tokens.dtype, device=device)
    padded_tokens[:, :prompt_len] = tokens
    attention_mask = t_model.get_attention_mask(padded_tokens, max_len=S)

    h = t_model.forward(
        tokens=tokens,
        rope_pos_t=bi_dev["pos_t"],
        rope_pos_hw=bi_dev["pos_hw"],
        attention_mask=attention_mask,
        kv_cache=kv_cache,
        pixel_values=bi_dev["pixel_values"],
        pixel_mask=bi_dev["pixel_mask"],
    )

    generated: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    early_looped = [False] * B
    loop_period = [0] * B
    active = [True] * B

    for step_idx in range(max_new_tokens):
        pos = kv_cache.get_pos()
        if pos >= S or not any(active):
            break
        logits = F.linear(h[:, -1].float(), fp32_out)
        nxt_b1 = logits.argmax(dim=-1, keepdim=True)
        nxt_list = nxt_b1[:, 0].tolist()

        for b in range(B):
            if not active[b]:
                continue
            tok = int(nxt_list[b])
            generated[b].append(tok)
            if tok in STOP_TOKEN_IDS:
                finished[b] = True
                active[b] = False
            elif check_loop_early and len(generated[b]) >= 64 and (step_idx % 16 == 15):
                hit, per = detect_trailing_loop(generated[b], min_repeats=32, max_period=32)
                if not hit and len(generated[b]) >= 160 and (step_idx % 32 == 31):
                    hit, per = detect_trailing_loop(generated[b], min_repeats=4, max_period=256)
                if hit:
                    early_looped[b] = True
                    loop_period[b] = per
                    active[b] = False

        if not any(active):
            break

        inactive_mask = torch.tensor([not a for a in active], dtype=torch.bool, device=device)
        if inactive_mask.any():
            nxt_b1 = nxt_b1.clone()
            nxt_b1[inactive_mask, :] = pad_id
        padded_tokens[:, pos] = nxt_b1[:, 0]
        h = t_model.forward(
            tokens=nxt_b1,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )

    results: list[dict] = []
    for b in range(B):
        is_loop = evaluate_loop_status(generated[b], finished[b], early_looped[b])
        if is_loop and loop_period[b] == 0:
            _, lp = detect_trailing_loop(generated[b], min_repeats=12, max_period=32)
            loop_period[b] = lp
        results.append(
            {
                "prompt_len": int(prompt_len),
                "actual_prompt_len": int((tokens[b] != pad_id).sum().item()),
                "max_new_tokens": int(max_new_tokens),
                "S": int(S),
                "token_ids": generated[b],
                "finished": bool(finished[b]),
                "looped": bool(is_loop),
                "loop_period": int(loop_period[b]),
            }
        )
    if B == 1:
        results[0]["batch_inputs_cpu"] = {
            k: (v.cpu() if torch.is_tensor(v) else v) for k, v in bi.items()
        }
    del kv_cache, padded_tokens, attention_mask, bi_dev
    torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def kv_greedy_transcribe(
    t_model,
    mod,
    config,
    tokenizer,
    fp32_out: torch.Tensor,
    image_path: str,
    device: torch.device,
    max_new_limit: int = 8192,
    check_loop_early: bool = True,
) -> dict:
    """Single-page wrapper around kv_greedy_transcribe_batch."""
    return kv_greedy_transcribe_batch(
        t_model,
        mod,
        config,
        tokenizer,
        fp32_out,
        [image_path],
        device,
        max_new_limit=max_new_limit,
        check_loop_early=check_loop_early,
    )[0]


def run_parity_sanity_check(
    t_kv,
    mod,
    config,
    tokenizer,
    source: dict[str, torch.Tensor],
    fp32_out: torch.Tensor,
    clean_records: list[dict],
    device: torch.device,
) -> None:
    """Verify >= 99% greedy argmax match between KV-cached transcriber and v5 non-cached teacher."""
    short_pages = [r for r in clean_records if 40 < len(r["token_ids"]) < 300][:2]
    assert len(short_pages) == 2, "Need 2 short pages (len < 300) for parity check"

    # Build train_qat_v5's exact non-cached teacher wrapper
    t_v5 = mod.FalconOCRForCausalLM(config)
    t_v5.load_state_dict(source, strict=True, assign=True)
    for _, param in t_v5.named_parameters():
        param.data = param.data.to(device=device, dtype=torch.bfloat16)
        param.requires_grad_(False)
    t_v5.freqs_cis_golden = source["freqs_cis_golden"].float().to(device)
    t_v5._weights_fused = False
    t_v5._ensure_device_buffers()
    t_v5.eval()
    rot_mats = tq.build_kv_rotation_matrices(device)
    teacher_v5 = v2.QATFalconV2(t_v5, mod, set(), set(), rot_mats, lsq=None, is_teacher=True).eval()
    teacher_v5.fp32_output_weight = fp32_out

    print("[parity] running 2 short pages (<300 tok) through B=1 & B=2 KV-cached vs v5 non-cached teacher...", flush=True)
    b1_gens = []
    for r in short_pages:
        t0 = time.time()
        res = kv_greedy_transcribe(
            t_kv, mod, config, tokenizer, fp32_out, r["path"], device, max_new_limit=512
        )
        dt = time.time() - t0
        gen = res["token_ids"]
        b1_gens.append(gen)
        extra_ids = list(gen[:-1])
        if len(extra_ids) < 256:
            extra_ids.extend([0] * (256 - len(extra_ids)))
        tv = v3.pack_sparse_view(config, res["batch_inputs_cpu"], extra_ids, prune_mode=None)
        t_tok = tv["tokens"].to(device)
        t_pt = tv["pos_t"].to(device)
        t_phw = tv["pos_hw"].to(device)
        t_vp = tv["valid_patches"].to(device)
        t_pl = tv["prompt_len"]
        t_cos, t_sin = tq.precompute_rope_real(mod, t_v5.freqs_cis, t_v5.freqs_cis_golden, t_pt, t_phw)
        t_fm = tq.make_full_mask(t_tok[0], config.image_cls_token_id, config.img_end_id, device)
        with torch.no_grad():
            t_h, _ = v3.forward_sparse_hidden_and_feats(
                teacher_v5, t_tok, t_cos, t_sin, t_vp, t_pl, None, None, t_fm, ()
            )
            v5_preds = F.linear(t_h[0, t_pl - 1 : t_pl - 1 + len(gen)].float(), fp32_out).argmax(dim=-1).tolist()

        matches = sum(1 for a, b in zip(gen, v5_preds) if a == b)
        pct = 100.0 * matches / max(len(gen), 1)
        print(
            f"[parity B=1] {r['id']}: prompt={res['prompt_len']} gen={len(gen)} finished={res['finished']} "
            f"match={matches}/{len(gen)} ({pct:.2f}%) dt={dt:.2f}s ({len(gen)/max(dt,1e-6):.1f} tok/s)",
            flush=True,
        )
        assert pct >= 99.0, f"Parity check failed on {r['id']}: {pct:.2f}% < 99.0%"

    # Verify batched B=2 parity against B=1
    b2_res = kv_greedy_transcribe_batch(
        t_kv, mod, config, tokenizer, fp32_out, [r["path"] for r in short_pages], device, max_new_limit=512
    )
    for r, g1, r2 in zip(short_pages, b1_gens, b2_res):
        g2 = r2["token_ids"]
        n_cmp = min(len(g1), len(g2))
        matches = sum(1 for a, b in zip(g1[:n_cmp], g2[:n_cmp]) if a == b)
        pct = 100.0 * matches / max(max(len(g1), len(g2)), 1)
        print(
            f"[parity B=2] {r['id']}: len1={len(g1)} len2={len(g2)} match={matches}/{max(len(g1), len(g2))} ({pct:.2f}%)",
            flush=True,
        )
        assert pct >= 99.0, f"Batched B=2 parity check failed on {r['id']}: {pct:.2f}% < 99.0%"

    del teacher_v5, t_v5, rot_mats
    torch.cuda.empty_cache()


def select_candidates(
    clean_v25: list[dict],
    stage3_path: pathlib.Path | None,
    blocklist: DecontamBlocklist,
    fp_cache: dict[str, tuple[str, tuple[int, int, int, int]]],
    v25_cap: int = 700,
    stage3_extra_cap: int = 100,
) -> tuple[list[dict], Counter]:
    """Select truncated long candidates from v25 (cap 700) and extra from stage3 (cap 100)."""
    v25_cands = [r for r in clean_v25 if is_truncated_candidate(r)]
    v25_cands.sort(key=candidate_priority, reverse=True)
    v25_cands = v25_cands[:v25_cap]

    seen_ids = {r["id"] for r in clean_v25}
    seen_paths = {normalize_path_key(r["path"]) for r in clean_v25}
    seen_shas = set()
    for r in clean_v25:
        fp = fp_cache.get(str(to_wsl_path(r["path"])))
        if fp is not None:
            seen_shas.add(fp[0])

    s3_raw_extra: list[dict] = []
    if stage3_path is not None and stage3_path.exists():
        with stage3_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if len(r.get("token_ids", [])) < 4080:
                    continue
                if r["id"] in seen_ids or normalize_path_key(r["path"]) in seen_paths:
                    continue
                s3_raw_extra.append(r)

    s3_clean, s3_rej = decontaminate_records(s3_raw_extra, blocklist, fp_cache)
    s3_final: list[dict] = []
    for r in sorted(s3_clean, key=candidate_priority, reverse=True):
        fp = fp_cache.get(str(to_wsl_path(r["path"])))
        if fp is not None and fp[0] in seen_shas:
            continue
        s3_final.append(r)
        if len(s3_final) >= stage3_extra_cap:
            break

    return v25_cands + s3_final, s3_rej


def classify_long_stratum(rec: dict) -> str:
    """Assign stratum for long_val_36 stratified holdout."""
    src = rec["id"].split("/")[0]
    if bool(rec.get("has_table", False)) or src in TABLE_SOURCES:
        return "table"
    if src in NEWSPAPER_SOURCES:
        return "newspaper"
    return "multicolumn_prose"


def build_stratified_long_val(
    merged_records: list[dict], seed: int = 20261202
) -> list[dict]:
    """Select 36 stratified long pages (2800..8192 tokens, >=20 pages >3500 tokens)."""
    rng = random.Random(seed)
    eligible = [
        r
        for r in merged_records
        if 2800 <= len(r["token_ids"]) <= 8192 and not r.get("looped", False)
    ]
    # Partition into >3500 and 2800..3500 across (table, newspaper, multicolumn_prose)
    buckets_hi: dict[str, list[dict]] = defaultdict(list)
    buckets_lo: dict[str, list[dict]] = defaultdict(list)
    for r in eligible:
        st = classify_long_stratum(r)
        if len(r["token_ids"]) > 3500:
            buckets_hi[st].append(r)
        else:
            buckets_lo[st].append(r)

    for b in (buckets_hi, buckets_lo):
        for k in b:
            b[k].sort(key=lambda x: x["id"])
            rng.shuffle(b[k])

    selected: list[dict] = []
    # Target: 24 pages >3500 (8 table, 8 newspaper, 8 multicolumn_prose; spill proportionally if fewer)
    hi_targets = {"table": 8, "newspaper": 8, "multicolumn_prose": 8}
    for st, tgt in hi_targets.items():
        take = buckets_hi[st][:tgt]
        buckets_hi[st] = buckets_hi[st][len(take) :]
        selected.extend(take)

    # Top up >3500 to 24 if any stratum had <8
    while len(selected) < 24:
        progressed = False
        for st in ("table", "newspaper", "multicolumn_prose"):
            if buckets_hi[st]:
                selected.append(buckets_hi[st].pop(0))
                progressed = True
                if len(selected) == 24:
                    break
        if not progressed:
            break

    # Remaining slots up to 36 from 2800..3500 across all 3 strata (and >3500 if needed)
    while len(selected) < 36:
        progressed = False
        for st in ("table", "newspaper", "multicolumn_prose"):
            if buckets_lo[st]:
                selected.append(buckets_lo[st].pop(0))
                progressed = True
            elif buckets_hi[st]:
                selected.append(buckets_hi[st].pop(0))
                progressed = True
            if len(selected) == 36:
                break
        if not progressed:
            break

    assert len(selected) == 36, f"Expected 36 long val pages, got {len(selected)}"
    n_gt_3500 = sum(1 for r in selected if len(r["token_ids"]) > 3500)
    assert n_gt_3500 >= 20, f"Expected >=20 pages >3500 tokens, got {n_gt_3500}"
    return selected


def token_bucket(n: int) -> str:
    """Bucket token length for dataset_summary.json."""
    if n <= 2048:
        return "<=2048"
    if n <= 3072:
        return "2049..3072"
    if n <= 4096:
        return "3073..4096"
    if n <= 6144:
        return "4097..6144"
    return "6145..8192"


def load_jsonl(path: pathlib.Path) -> list[dict]:
    """Load non-empty JSON lines from path."""
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def teacher_identity(model_dir: pathlib.Path) -> dict[str, str]:
    """Identify the checkpoint, local Falcon implementation, config, and tokenizer."""
    identity = {
        name: tq.file_sha256(model_dir / name)
        for name in ("model.safetensors", "config.json", "tokenizer.json")
    }
    for name in (
        "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
        "modeling_falcon_ocr.py", "configuration_falcon_ocr.py", "processing_falcon_ocr.py",
        "attention.py", "rope.py",
    ):
        path = model_dir / name
        if path.is_file():
            identity[name] = tq.file_sha256(path)
    return identity


def eligible_transcriptions(
    cache_path: pathlib.Path, candidates: list[dict], fingerprints: dict, teacher: dict[str, str],
) -> dict[str, dict]:
    """Reuse the latest transcription matching the current page, image, and teacher."""
    sources = {r["id"]: str(to_wsl_path(r["path"])) for r in candidates}
    result = {}
    for row in load_jsonl(cache_path) if cache_path.exists() else ():
        source = sources.get(row.get("id"))
        if source is None or str(to_wsl_path(row["path"])) != source:
            continue
        digest = fingerprints[source][0]
        if row.get("image_sha256") == digest and row.get("teacher") == teacher:
            result[row["id"]] = row
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v25-index", type=pathlib.Path, required=True, help="Input v25 JSONL index")
    p.add_argument("--stage3-index", type=pathlib.Path, default=None, help="Optional stage3 JSONL index for extra long candidates")
    p.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory for 8k transcripts and v5.1 index")
    p.add_argument("--model-dir", type=pathlib.Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--blocklist-json", type=pathlib.Path, default=None, help="Optional JSON list of 64-bit hex dHashes")
    p.add_argument(
        "--protected-manifests",
        type=pathlib.Path,
        nargs="*",
        action="extend",
        default=None,
        help="Protected manifests (.json/.jsonl/.txt); defaults to reference/english-gate-v1-*.json",
    )
    p.add_argument("--require-gpu-substr", type=str, default=None, help="Optional required substring in active CUDA device name")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--v25-cap", type=int, default=700)
    p.add_argument("--stage3-extra-cap", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--flush-every", type=int, default=1)
    p.add_argument("--rebuild-blocklist", action="store_true")
    p.add_argument("--parity-only", action="store_true")
    p.add_argument("--dry-run-decontam", action="store_true")
    p.add_argument("--finalize-only", action="store_true")
    p.add_argument("--max-pages", type=int, default=0, help="Optional limit for smoke testing")
    args = p.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blocklist_cache_path = args.out_dir / "blocklist_cache.json"
    if args.rebuild_blocklist and blocklist_cache_path.exists():
        blocklist_cache_path.unlink()
    fp_cache_path = args.out_dir / "v25_fingerprints.jsonl"
    retrans_path = args.out_dir / "retranscribed_8k.jsonl"
    final_index_path = args.out_dir / "v51_longctx_index.jsonl"
    long_val_path = args.out_dir / "long_val_36.json"
    summary_path = args.out_dir / "dataset_summary.json"

    print("[init] loading v25_english_index.jsonl...", flush=True)
    v25_raw = load_jsonl(args.v25_index)
    print(f"[init] loaded {len(v25_raw)} records from {args.v25_index}", flush=True)

    print("[decontam] building protected blocklist...", flush=True)
    blocklist = DecontamBlocklist.build(
        cache_path=blocklist_cache_path,
        workers=args.workers,
        blocklist_json=args.blocklist_json,
        protected_manifests=args.protected_manifests,
    )
    print(
        f"[decontam] blocklist ready: ids={len(blocklist.blocked_ids)}, "
        f"dir_keys={len(blocklist.blocked_dir_keys)}, paths={len(blocklist.blocked_paths)}, "
        f"shas={len(blocklist.blocked_shas)}, dhashes={len(blocklist.blocked_dhashes)}",
        flush=True,
    )

    if args.parity_only:
        short_cands = [
            r for r in v25_raw
            if 40 < len(r["token_ids"]) < 300 and blocklist.match_metadata(r) is None
        ][:16]
        fp_short = load_or_compute_fingerprints([r["path"] for r in short_cands], fp_cache_path, workers=args.workers)
        clean_short, _ = decontaminate_records(short_cands, blocklist, fp_short)
        dev_name = ensure_cuda_device(args.require_gpu_substr)
        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch._inductor.config.triton.cudagraphs = False
        torch._dynamo.config.recompile_limit = 64
        print(f"[gpu] active CUDA device: {dev_name}", flush=True)
        mod, config, tokenizer, source, fp32_out, t_kv = load_teacher_models(args.model_dir, device)
        run_parity_sanity_check(t_kv, mod, config, tokenizer, source, fp32_out, clean_short, device)
        print("[parity-only] sanity check passed; exiting.", flush=True)
        return

    all_paths = [r["path"] for r in v25_raw]
    if args.stage3_index is not None and args.stage3_index.exists():
        with args.stage3_index.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if len(r.get("token_ids", [])) >= 4080:
                        all_paths.append(r["path"])
    fp_cache = load_or_compute_fingerprints(all_paths, fp_cache_path, workers=args.workers)

    clean_v25, v25_rej = decontaminate_records(v25_raw, blocklist, fp_cache)
    print(f"[decontam] v25 clean={len(clean_v25)}/{len(v25_raw)} | rejected={dict(v25_rej)}", flush=True)

    candidates, s3_rej = select_candidates(
        clean_v25, args.stage3_index, blocklist, fp_cache, args.v25_cap, args.stage3_extra_cap
    )
    print(
        f"[candidates] selected {len(candidates)} pages for 8k transcription "
        f"(stage3_extra_rej={dict(s3_rej)})",
        flush=True,
    )
    if args.dry_run_decontam:
        print("[dry-run] exiting after decontamination & candidate selection.", flush=True)
        return

    teacher = teacher_identity(args.model_dir)
    retrans_wall_s = 0.0
    if not args.finalize_only:
        dev_name = ensure_cuda_device(args.require_gpu_substr)
        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch._inductor.config.triton.cudagraphs = False
        torch._dynamo.config.recompile_limit = 64
        print(f"[gpu] active CUDA device: {dev_name}", flush=True)

        mod, config, tokenizer, source, fp32_out, t_kv = load_teacher_models(args.model_dir, device)
        run_parity_sanity_check(t_kv, mod, config, tokenizer, source, fp32_out, clean_v25, device)
        if args.parity_only:
            print("[parity-only] sanity check passed; exiting.", flush=True)
            return

        # Resume support
        done_by_id = eligible_transcriptions(retrans_path, candidates, fp_cache, teacher)
        print(f"[resume] loaded {len(done_by_id)} eligible 8k transcripts from {retrans_path}", flush=True)

        todo = [c for c in candidates if c["id"] not in done_by_id]
        if args.max_pages > 0:
            todo = todo[: args.max_pages]

        # Group todo by exact estimated patch count so batches have zero left-padding
        # (prevents flex_attention left-padding slowdown and keeps steady ~49 step/s).
        def _est_patches(rec: dict) -> int:
            try:
                with Image.open(to_wsl_path(rec["path"])) as im:
                    w, h = im.size
                if max(w, h) > 1536:
                    if w < h:
                        nh, nw = 1536, int(1536 * w / h)
                    else:
                        nw, nh = 1536, int(1536 * h / w)
                else:
                    nw, nh = w, h
                return int(round(nh / 16.0) * round(nw / 16.0))
            except Exception:
                return 9216

        by_patches: dict[int, list[dict]] = defaultdict(list)
        for rec in todo:
            by_patches[_est_patches(rec)].append(rec)
        batches: list[list[dict]] = []
        for est_p, grp in sorted(by_patches.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            grp.sort(key=candidate_priority, reverse=True)
            est_s = min(16384, est_p + 8320)
            dyn_bs = max(1, min(args.batch_size, 145000 // max(est_s, 1)))
            for s in range(0, len(grp), dyn_bs):
                batches.append(grp[s : s + dyn_bs])

        print(
            f"[transcribe] remaining={len(todo)}/{len(candidates)} pages across {len(batches)} "
            f"zero-pad batches (batch_size<={args.batch_size})",
            flush=True,
        )

        t_gen0 = time.time()
        buf: list[str] = []
        done_cnt = len(done_by_id)
        fin_cnt = sum(1 for r in done_by_id.values() if r.get("finished"))
        loop_cnt = sum(1 for r in done_by_id.values() if r.get("looped"))

        def run_batch_with_oom_fallback(batch_recs: list[dict]) -> tuple[list[dict], float]:
            t_b = time.time()
            try:
                out = kv_greedy_transcribe_batch(
                    t_kv,
                    mod,
                    config,
                    tokenizer,
                    fp32_out,
                    [r["path"] for r in batch_recs],
                    device,
                    max_new_limit=8192,
                )
                return out, time.time() - t_b
            except torch.cuda.OutOfMemoryError:
                if len(batch_recs) == 1:
                    raise
            # Leave the handler so the traceback releases the failed batch's tensors.
            torch.cuda.empty_cache()
            mid = len(batch_recs) // 2
            print(f"[oom] splitting batch {len(batch_recs)} -> {mid}+{len(batch_recs)-mid}", flush=True)
            left_out, dt1 = run_batch_with_oom_fallback(batch_recs[:mid])
            right_out, dt2 = run_batch_with_oom_fallback(batch_recs[mid:])
            return left_out + right_out, dt1 + dt2

        pos_idx = 0
        with retrans_path.open("a", encoding="utf-8") as out_f:
            for b_num, batch_recs in enumerate(batches, 1):
                pos_idx += len(batch_recs)

                batch_res, dt_batch = run_batch_with_oom_fallback(batch_recs)
                dt_per_page = dt_batch / max(len(batch_recs), 1)
                batch_toks = sum(len(r["token_ids"]) for r in batch_res)

                for rec, res in zip(batch_recs, batch_res):
                    out_row = {
                        "id": rec["id"],
                        "path": str(to_wsl_path(rec["path"])),
                        "image_sha256": fp_cache[str(to_wsl_path(rec["path"]))][0],
                        "teacher": teacher,
                        "token_ids": res["token_ids"],
                        "has_math": bool(rec.get("has_math", False)),
                        "has_table": bool(rec.get("has_table", False)),
                        "orig_len": len(rec.get("token_ids", [])),
                        "prompt_len": res["actual_prompt_len"],
                        "finished": res["finished"],
                        "looped": res["looped"],
                        "loop_period": res["loop_period"],
                        "gen_seconds": round(dt_per_page, 3),
                    }
                    buf.append(json.dumps(out_row) + "\n")
                    done_cnt += 1
                    if res["finished"]:
                        fin_cnt += 1
                    if res["looped"]:
                        loop_cnt += 1

                if len(buf) >= args.flush_every or pos_idx >= len(todo):
                    out_f.writelines(buf)
                    out_f.flush()
                    buf.clear()

                elapsed = time.time() - t_gen0
                rate = pos_idx / max(elapsed, 1e-6)
                eta_min = (len(todo) - pos_idx) / max(rate, 1e-6) / 60.0
                lens = [len(r["token_ids"]) for r in batch_res]
                vram_gb = torch.cuda.max_memory_allocated() / 1e9
                torch.cuda.reset_peak_memory_stats()
                print(
                    f"[transcribe {pos_idx:3d}/{len(todo)} b{b_num}/{len(batches)}] bs={len(batch_recs)} "
                    f"len={min(lens)}..{max(lens)} dt={dt_batch:.1f}s ({batch_toks/max(dt_batch,1e-6):.0f} tok/s) "
                    f"vram={vram_gb:.1f}GB | total_done={done_cnt} fin={fin_cnt} loop={loop_cnt} eta={eta_min:.1f}m",
                    flush=True,
                )

        retrans_wall_s = time.time() - t_gen0

    # Merge clean 8k records with clean v25 records
    retrans_rows = eligible_transcriptions(retrans_path, candidates, fp_cache, teacher).values()
    retrans_clean_by_id: dict[str, dict] = {}
    retrans_looped_ids: set[str] = set()
    for row in retrans_rows:
        is_loop = evaluate_loop_status(
            row.get("token_ids", []),
            bool(row.get("finished", False)),
            bool(row.get("looped", False)),
        )
        if is_loop:
            retrans_looped_ids.add(row["id"])
        else:
            retrans_clean_by_id[row["id"]] = {
                "id": row["id"],
                "path": row["path"],
                "token_ids": row["token_ids"],
                "has_math": bool(row.get("has_math", False)),
                "has_table": bool(row.get("has_table", False)),
                "retranscribed_8k": True,
                "finished": bool(row.get("finished", False)),
            }

    merged: list[dict] = []
    seen_merged_ids: set[str] = set()
    replaced_count = 0
    for r in clean_v25:
        rid = r["id"]
        # Falling back to the truncated prefix would put a rejected page
        # back into the pool for both training and long-context validation.
        if rid in retrans_looped_ids:
            continue
        seen_merged_ids.add(rid)
        if rid in retrans_clean_by_id:
            merged.append(retrans_clean_by_id[rid])
            replaced_count += 1
        else:
            merged.append(
                {
                    "id": rid,
                    "path": str(to_wsl_path(r["path"])),
                    "token_ids": r["token_ids"],
                    "has_math": bool(r.get("has_math", False)),
                    "has_table": bool(r.get("has_table", False)),
                    "retranscribed_8k": False,
                    "finished": bool(r["token_ids"] and r["token_ids"][-1] in STOP_TOKEN_IDS),
                }
            )

    extra_added = 0
    for rid, row in retrans_clean_by_id.items():
        if rid not in seen_merged_ids:
            merged.append(row)
            seen_merged_ids.add(rid)
            extra_added += 1

    # Hold out 36 stratified long pages and exclude from training index
    long_val_records = build_stratified_long_val(merged)
    val_ids = {r["id"] for r in long_val_records}
    val_paths = {normalize_path_key(r["path"]) for r in long_val_records}

    train_records = [
        r
        for r in merged
        if (r["id"] not in val_ids)
        and (normalize_path_key(r["path"]) not in val_paths)
        and not r.get("crop_view", False)
    ]

    long_val_payload = [
        {
            **r,
            "stratum": classify_long_stratum(r),
            "length": len(r["token_ids"]),
        }
        for r in long_val_records
    ]
    long_val_path.write_text(json.dumps(long_val_payload, indent=2) + "\n", encoding="utf-8")

    with final_index_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")

    bucket_counts = Counter(token_bucket(len(r["token_ids"])) for r in train_records)
    retrans_finished = sum(1 for r in retrans_rows if r.get("finished"))
    retrans_clean_cnt = len(retrans_clean_by_id)
    val_strata = Counter(classify_long_stratum(r) for r in long_val_records)

    summary = {
        "v25_raw_count": len(v25_raw),
        "v25_clean_count": len(clean_v25),
        "v25_decontam_rejections": dict(v25_rej),
        "stage3_extra_decontam_rejections": dict(s3_rej),
        "candidates_selected": len(candidates),
        "retranscribed_total": len(retrans_rows),
        "retranscribed_clean": retrans_clean_cnt,
        "retranscribed_loop_filtered": len(retrans_looped_ids),
        "retranscribed_eos_completed": retrans_finished,
        "retranscribed_eos_completion_rate": round(
            retrans_finished / max(len(retrans_rows), 1), 4
        ),
        "merged_replaced_in_v25": replaced_count,
        "merged_extra_from_stage3": extra_added,
        "long_val_36_count": len(long_val_records),
        "long_val_36_gt_3500_count": sum(1 for r in long_val_records if len(r["token_ids"]) > 3500),
        "long_val_36_strata": dict(val_strata),
        "v51_train_count": len(train_records),
        "v51_train_token_buckets": {
            b: bucket_counts.get(b, 0)
            for b in ("<=2048", "2049..3072", "3073..4096", "4097..6144", "6145..8192")
        },
        "retranscribe_wall_seconds": round(retrans_wall_s, 1),
        "total_wall_seconds": round(time.time() - t_start, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[summary]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
