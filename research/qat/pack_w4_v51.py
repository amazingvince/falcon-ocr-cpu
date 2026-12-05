#!/usr/bin/env python3
"""Standalone V5.1 packed W4 exporter (`falcon-ocr-kernel-w4-v1`).

Combines:
  - Stock checkpoint (`--model-dir/model.safetensors`, `config.json`)
  - Mixed W4G32 / W8G64 QAT body overlay (`--overlay`, `best_w4_mixed.safetensors`)
  - Optional FP32 student master checkpoint (`--master`, `best_model.safetensors`)
    so QAT-trained `img_projector.weight`, `norm.weight`, and `layers.*.attention.sinks`
    (plus any layer attention/FFN norms if present) are preserved in FP32 without
    BF16 round-trip loss.
  - Quantized `tok_embeddings` (default `bf16`, or `i8g64` symmetric group-64 INT8
    with BF16 scales, or `f32`) and `output.weight` (`bf16` or `f32`) with exact
    INT8 head screen (`output.__screen_codes`, `output.__screen_scales`,
    `screen_weight_abs_max`, `screen_kappa`) and `tensors_sha256`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
from typing import Iterable

import numpy as np
import torch
from safetensors import safe_open

PACKED_FORMAT_W4 = "falcon-ocr-kernel-w4-v1"
MODEL_REVISION = "fe757d59ecd79d4d68760162306a70a015761ad9"
WEIGHTS_SHA256 = "3df91e403dc48794bf1c48511e75c3508b1cc52df599dcc15f1080d46101ab16"
BODY_MATRICES = (
    "attention.wqkv",
    "attention.wo",
    "feed_forward.w13",
    "feed_forward.w2",
)
SCREEN_GROUP = 64


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def f32_to_hex(value: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    return f"{bits:08x}"


def packed_digest(tensors: Iterable[tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for name, data in tensors:
        name_bytes = name.encode("utf-8")
        h.update(struct.pack("<Q", len(name_bytes)))
        h.update(name_bytes)
        h.update(struct.pack("<Q", len(data)))
        h.update(data)
    return h.hexdigest()


def expected_kappa(dim: int) -> float:
    groups = dim // SCREEN_GROUP
    u = math.ldexp(1.0, -24)  # f32::EPSILON / 2.0

    def gamma(n: int) -> float:
        nu = n * u
        assert nu < 1.0, "gamma dimension overflow"
        return nu / (1.0 - nu)

    k = (
        0.5 * (1.0 + math.ldexp(1.0, -20))
        + gamma(dim) * 127.5 * (1.0 + math.ldexp(1.0, -20))
        + gamma(dim + groups + 8) * 127.0
    ) * (1.0 + 1e-3) + 2e-3
    return float(np.nextafter(np.float32(k), np.float32(np.inf)))


def build_screened_head(weight_f32: torch.Tensor) -> tuple[bytes, bytes, float, float]:
    """Build exact INT8 group-64 screen matching `src/head_screen.rs`."""
    vocab, dim = weight_f32.shape
    if vocab <= 0 or dim <= 0 or dim % SCREEN_GROUP != 0:
        raise ValueError(f"invalid head shape {weight_f32.shape} for screened head")
    if not torch.isfinite(weight_f32).all():
        raise ValueError("output.weight contains non-finite values")

    groups = dim // SCREEN_GROUP
    grouped = weight_f32.float().reshape(vocab, groups, SCREEN_GROUP)
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    weight_abs_max = float(maximum.max().item())

    s_f64 = maximum.to(torch.float64) / 127.0
    s_np = s_f64.numpy().astype(np.float32)
    max_np = maximum.numpy().astype(np.float32)
    tiny = np.float32(np.ldexp(1.0, -149))
    min_normal = np.float32(np.ldexp(1.0, -126))
    nonzero = max_np > 0.0
    s_np = np.where(nonzero, np.maximum(s_np, tiny), np.float32(0.0))
    bump_mask = nonzero & (s_np < min_normal) & (s_np.astype(np.float64) * 127.0 < max_np.astype(np.float64))
    if np.any(bump_mask):
        s_np = np.where(bump_mask, np.nextafter(s_np, np.float32(np.inf)), s_np)

    scales_t = torch.from_numpy(s_np).to(torch.float64)
    safe_scales = torch.where(scales_t > 0.0, scales_t, torch.ones_like(scales_t))
    codes_t = torch.where(
        scales_t > 0.0,
        torch.round(grouped.to(torch.float64) / safe_scales).clamp(-127.0, 127.0),
        torch.zeros_like(grouped, dtype=torch.float64),
    ).to(torch.int8)

    # Verify the rigorous error premise from `src/head_screen.rs::quantize_row`.
    tol = scales_t * 0.5 * (1.0 + math.ldexp(1.0, -20))
    recon = codes_t.to(torch.float64) * scales_t
    if not bool(((grouped.to(torch.float64) - recon).abs() <= tol).all()):
        raise RuntimeError("screened head quantization premise violated")
    if not bool((grouped.to(torch.float64).abs() <= 127.5 * scales_t * (1.0 + math.ldexp(1.0, -20))).all()):
        raise RuntimeError("screened head absmax premise violated")

    kappa = expected_kappa(dim)
    if not (math.isfinite(kappa) and kappa < 0.53):
        raise RuntimeError(f"screened head kappa out of bounds: {kappa}")

    codes_bytes = codes_t.reshape(vocab, dim).contiguous().numpy().astype(np.int8, copy=False).tobytes()
    scales_bytes = s_np.reshape(vocab, groups).astype("<f4", copy=False).tobytes()
    return codes_bytes, scales_bytes, weight_abs_max, kappa


def quantize_embeddings_i8g64(emb_f32: torch.Tensor) -> tuple[bytes, bytes, float, float]:
    """Quantize `tok_embeddings.weight` to symmetric group-64 INT8 with BF16 scales.

    Uses `bf16(amax / 127.0)` before dividing so `q * bf16(scale)` matches exact
    Rust dequantization. Returns `(q_bytes, scale_bf16_bytes, mean_cos, min_cos)`.
    """
    vocab, dim = emb_f32.shape
    if dim % 64 != 0:
        raise ValueError(f"tok_embeddings dim={dim} must be divisible by 64")
    if not torch.isfinite(emb_f32).all():
        raise ValueError("tok_embeddings.weight contains non-finite values")

    groups = dim // 64
    w = emb_f32.float().reshape(vocab, groups, 64)
    amax = w.abs().amax(dim=-1, keepdim=True)
    scale_bf16 = (amax / 127.0).to(torch.bfloat16)
    scale_deq = scale_bf16.float()
    safe_scale = torch.where(scale_deq > 0.0, scale_deq, torch.ones_like(scale_deq))
    q = torch.where(
        scale_deq > 0.0,
        torch.round(w / safe_scale).clamp(-127.0, 127.0),
        torch.zeros_like(w),
    ).to(torch.int8)

    deq = (q.float() * scale_deq).reshape(vocab, dim).to(torch.float64)
    ref = emb_f32.to(torch.float64)
    denom = ref.norm(dim=-1) * deq.norm(dim=-1)
    cos = torch.where(denom > 0.0, (ref * deq).sum(dim=-1) / denom.clamp(min=1e-30), torch.ones(vocab, dtype=torch.float64))
    mean_cos = float(cos.mean().item())
    min_cos = float(cos.min().item())

    q_bytes = q.reshape(vocab, dim).contiguous().numpy().astype(np.int8, copy=False).tobytes()
    s_bytes = _tensor_u16_np(scale_bf16.squeeze(-1)).astype("<u2", copy=False).tobytes()
    return q_bytes, s_bytes, mean_cos, min_cos


def _tensor_u16_np(t: torch.Tensor) -> np.ndarray:
    """View a 16-bit tensor (e.g. BF16) as unsigned 16-bit ints across PyTorch versions."""
    return t.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)


def tensor_f32_bytes(t: torch.Tensor) -> bytes:
    arr = t.detach().float().cpu().contiguous().numpy().astype("<f4", copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("tensor contains non-finite values")
    return arr.tobytes()


def tensor_bf16_bytes(t: torch.Tensor) -> tuple[bytes, torch.Tensor]:
    bf16 = t.detach().float().cpu().to(torch.bfloat16).contiguous()
    if not torch.isfinite(bf16.float()).all():
        raise ValueError("BF16 tensor contains non-finite values")
    raw = _tensor_u16_np(bf16).astype("<u2", copy=False).tobytes()
    return raw, bf16.float()


def check_u4g32_sz(prefix: str, sc: torch.Tensor, zr: torch.Tensor) -> None:
    """Validate W4G32 BF16 `(scale, zero)` finiteness and code-15 dequantization bounds."""
    if sc.shape != zr.shape:
        raise ValueError(f"{prefix}: scales shape {tuple(sc.shape)} != zeros shape {tuple(zr.shape)}")
    sc32 = sc.detach().to(torch.bfloat16).to(torch.float32).cpu().numpy().astype(np.float32, copy=False)
    zr32 = zr.detach().to(torch.bfloat16).to(torch.float32).cpu().numpy().astype(np.float32, copy=False)
    f15 = np.float32(15.0)
    with np.errstate(over="ignore", invalid="ignore"):
        top32 = (f15 * sc32).astype(np.float32, copy=False)
        deq15 = (top32 + zr32).astype(np.float32, copy=False)
        ok = np.all(
            np.isfinite(sc32)
            & (sc32 >= np.float32(0.0))
            & np.isfinite(zr32)
            & np.isfinite(top32)
            & np.isfinite(deq15)
        )
    if not bool(ok):
        raise ValueError(
            f"{prefix}: non-finite, negative-scale, or overflowing W4G32 scale/zero (code 15 non-finite)"
        )


def write_safetensors(
    path: pathlib.Path,
    tensors: list[tuple[str, str, list[int], bytes]],
    metadata: dict[str, str],
) -> None:
    """Write a safetensors file with 8-byte aligned header padding."""
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    for name, dtype_str, shape, raw in tensors:
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.partial")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, _, raw in tensors:
            f.write(raw)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=pathlib.Path, default=pathlib.Path("artifacts/model"))
    parser.add_argument("--overlay", type=pathlib.Path, required=True, help="Path to best_w4_mixed.safetensors")
    parser.add_argument(
        "--master",
        type=pathlib.Path,
        default=None,
        help="Optional path to best_model.safetensors FP32 student master checkpoint",
    )
    parser.add_argument("--output", type=pathlib.Path, required=True, help="Output packed safetensors path")
    parser.add_argument(
        "--embed-dtype",
        choices=("i8g64", "bf16", "f32"),
        default="bf16",
        help="Storage format for tok_embeddings (default: bf16)",
    )
    parser.add_argument(
        "--head-dtype",
        choices=("bf16", "f32"),
        default="bf16",
        help="Storage format for output.weight (default: bf16)",
    )
    parser.add_argument(
        "--allow-unverified-weights",
        action="store_true",
        default=False,
        help="Allow packing stock checkpoints or overlays without verified WEIGHTS_SHA256 provenance",
    )
    parser.add_argument(
        "--omit-screen-cache",
        action="store_true",
        default=False,
        help=(
            "Omit output.__screen_codes, output.__screen_scales, screen_weight_abs_max, "
            "and screen_kappa (~53.5 MB smaller; rebuilt lazily on startup)"
        ),
    )
    parser.add_argument(
        "--kv-q8-layers",
        type=str,
        default=None,
        help="Optional comma-separated Q8 KV layer indices overriding overlay metadata",
    )
    args = parser.parse_args()

    config_path = args.model_dir / "config.json"
    stock_path = args.model_dir / "model.safetensors"
    config_obj = json.loads(config_path.read_text(encoding="utf-8"))
    n_layers = int(config_obj["n_layers"])
    vocab_size = int(config_obj["vocab_size"])
    dim = int(config_obj["dim"])

    source_sha256 = sha256_file(stock_path)
    if not args.allow_unverified_weights and source_sha256 != WEIGHTS_SHA256:
        raise ValueError(
            f"stock model.safetensors SHA-256 mismatch: expected {WEIGHTS_SHA256}, got {source_sha256} "
            "(pass --allow-unverified-weights to override)"
        )
    overlay_sha256 = sha256_file(args.overlay)

    with safe_open(str(stock_path), framework="pt") as stock_f, safe_open(str(args.overlay), framework="pt") as ov_f:
        ov_meta = ov_f.metadata() or {}
        ov_source_sha256 = ov_meta.get("source_sha256")
        if not args.allow_unverified_weights and ov_source_sha256 != source_sha256:
            raise ValueError(
                f"overlay source_sha256 mismatch: expected {source_sha256}, got {ov_source_sha256!r} "
                "(pass --allow-unverified-weights to override)"
            )
        ov_keys = set(ov_f.keys())
        master_f = safe_open(str(args.master), framework="pt") if args.master is not None else None
        try:
            master_keys = set(master_f.keys()) if master_f is not None else set()

            def pick_non_body(name: str) -> torch.Tensor:
                if master_f is not None and name in master_keys:
                    return master_f.get_tensor(name).float()
                if name in ov_keys:
                    return ov_f.get_tensor(name).float()
                return stock_f.get_tensor(name).float()

            proj_stock = stock_f.get_tensor("img_projector.weight").float()
            proj_t = pick_non_body("img_projector.weight")
            norm_t = pick_non_body("norm.weight")
            if master_f is not None:
                proj_delta = float((proj_t - proj_stock).norm().item())
                norm_stock = stock_f.get_tensor("norm.weight").float()
                norm_delta = float((norm_t - norm_stock).norm().item())
                print(
                    f"[master] loaded img_projector.weight & norm.weight & sinks from {args.master} "
                    f"(||proj_master - proj_stock||_2 = {proj_delta:.6f}, "
                    f"||norm_master - norm_stock||_2 = {norm_delta:.6f})"
                )
                extra_norms = sorted(
                    k
                    for k in master_keys
                    if (".attention." in k or ".feed_forward." in k) and "norm" in k and k in stock_f.keys()
                )
                if extra_norms:
                    print(f"[master] noted {len(extra_norms)} layer norm tensors: {extra_norms[:4]}")
            elif "img_projector.weight" in ov_keys:
                proj_delta = float((proj_t - proj_stock).norm().item())
                print(f"[overlay] loaded img_projector.weight from overlay (||proj_ov - proj_stock||_2 = {proj_delta:.6f})")

            emb_src = stock_f.get_tensor("tok_embeddings.weight").float()
            out_src = stock_f.get_tensor("output.weight").float()
            golden_src = stock_f.get_tensor("freqs_cis_golden").float()

            ordered_tensors: list[tuple[str, str, list[int], bytes]] = []

            if args.embed_dtype == "i8g64":
                q_bytes, s_bytes, mean_cos, min_cos = quantize_embeddings_i8g64(emb_src)
                print(f"[tok_embeddings] i8g64 mean_row_cos={mean_cos:.6f} min_row_cos={min_cos:.6f}")
                ordered_tensors.append(("tok_embeddings.qweight", "I8", [vocab_size, dim], q_bytes))
                ordered_tensors.append(("tok_embeddings.scales", "BF16", [vocab_size, dim // 64], s_bytes))
            elif args.embed_dtype == "bf16":
                emb_bytes, emb_bf16_f32 = tensor_bf16_bytes(emb_src)
                ref = emb_src.to(torch.float64)
                deq = emb_bf16_f32.to(torch.float64)
                denom = ref.norm(dim=-1) * deq.norm(dim=-1)
                cos = torch.where(denom > 0.0, (ref * deq).sum(dim=-1) / denom.clamp(min=1e-30), torch.ones(vocab_size, dtype=torch.float64))
                print(f"[tok_embeddings] bf16 mean_row_cos={float(cos.mean()):.6f} min_row_cos={float(cos.min()):.6f}")
                ordered_tensors.append(("tok_embeddings.weight", "BF16", [vocab_size, dim], emb_bytes))
            else:
                ordered_tensors.append(("tok_embeddings.weight", "F32", [vocab_size, dim], tensor_f32_bytes(emb_src)))
                print("[tok_embeddings] f32 mean_row_cos=1.000000 min_row_cos=1.000000")

            ordered_tensors.append(("img_projector.weight", "F32", list(proj_t.shape), tensor_f32_bytes(proj_t)))
            ordered_tensors.append(("norm.weight", "F32", list(norm_t.shape), tensor_f32_bytes(norm_t)))

            if args.head_dtype == "bf16":
                out_bytes, out_for_screen = tensor_bf16_bytes(out_src)
                ordered_tensors.append(("output.weight", "BF16", [vocab_size, dim], out_bytes))
            else:
                out_for_screen = out_src
                ordered_tensors.append(("output.weight", "F32", [vocab_size, dim], tensor_f32_bytes(out_src)))

            ordered_tensors.append(("freqs_cis_golden", "F32", list(golden_src.shape), tensor_f32_bytes(golden_src)))

            for i in range(n_layers):
                sinks_t = pick_non_body(f"layers.{i}.attention.sinks")
                ordered_tensors.append(
                    (f"layers.{i}.attention.sinks", "F32", list(sinks_t.shape), tensor_f32_bytes(sinks_t))
                )
                for suffix in BODY_MATRICES:
                    prefix = f"layers.{i}.{suffix}"
                    qw_key = f"{prefix}.qweight"
                    w8_key = f"{prefix}.w8_codes"
                    if qw_key in ov_keys:
                        qw = ov_f.get_tensor(qw_key).contiguous()
                        sc = ov_f.get_tensor(f"{prefix}.scales").contiguous()
                        zr = ov_f.get_tensor(f"{prefix}.zeros").contiguous()
                        if qw.dtype != torch.uint8:
                            raise ValueError(f"{qw_key}: expected U8, got {qw.dtype}")
                        if sc.dtype != torch.bfloat16 or zr.dtype != torch.bfloat16:
                            raise ValueError(f"{prefix}: expected BF16 scales/zeros")
                        check_u4g32_sz(prefix, sc, zr)
                        s_u32 = _tensor_u16_np(sc).astype(np.uint32)
                        z_u32 = _tensor_u16_np(zr).astype(np.uint32)
                        sz_u32 = (s_u32 | (z_u32 << np.uint32(16))).astype("<u4", copy=False)
                        ordered_tensors.append(
                            (f"{prefix}.__qweight", "U8", list(qw.shape), qw.numpy().astype(np.uint8, copy=False).tobytes())
                        )
                        ordered_tensors.append((f"{prefix}.__sz", "U32", list(sc.shape), sz_u32.tobytes()))
                    elif w8_key in ov_keys:
                        codes = ov_f.get_tensor(w8_key).contiguous()
                        scales = ov_f.get_tensor(f"{prefix}.w8_scales").contiguous()
                        if codes.dtype != torch.int8:
                            raise ValueError(f"{w8_key}: expected I8, got {codes.dtype}")
                        if scales.dtype != torch.float32:
                            raise ValueError(f"{prefix}.w8_scales: expected F32, got {scales.dtype}")
                        ordered_tensors.append(
                            (
                                f"{prefix}.__codes",
                                "I8",
                                list(codes.shape),
                                codes.numpy().astype(np.int8, copy=False).tobytes(),
                            )
                        )
                        ordered_tensors.append(
                            (f"{prefix}.__scales", "F32", list(scales.shape), tensor_f32_bytes(scales))
                        )
                    else:
                        raise KeyError(f"overlay missing body matrix {prefix}")

            weight_abs_max: float | None = None
            kappa: float | None = None
            if not args.omit_screen_cache:
                screen_codes, screen_scales, weight_abs_max, kappa = build_screened_head(out_for_screen)
                ordered_tensors.append(("output.__screen_codes", "I8", [vocab_size, dim], screen_codes))
                ordered_tensors.append(("output.__screen_scales", "F32", [vocab_size, dim // SCREEN_GROUP], screen_scales))
            else:
                if not torch.isfinite(out_for_screen).all():
                    raise ValueError("output.weight contains non-finite values")
                print("[screen] omitted output.__screen_codes / output.__screen_scales (rebuilt lazily on load)")
        finally:
            if master_f is not None:
                master_f.__exit__(None, None, None)

    recorded_source_sha256 = (
        source_sha256
        if (ov_source_sha256 == source_sha256 or source_sha256 != WEIGHTS_SHA256)
        else (ov_source_sha256 or "unverified")
    )
    metadata: dict[str, str] = {
        "format": PACKED_FORMAT_W4,
        "profile": "w4-body-kv-q4r",
        "weight_bits": "4",
        "group_size": "32",
        "source_sha256": recorded_source_sha256,
        "model_revision": MODEL_REVISION,
        "config": json.dumps(config_obj, separators=(",", ":")),
    }
    if not args.omit_screen_cache:
        assert weight_abs_max is not None and kappa is not None
        metadata["screen_weight_abs_max"] = f32_to_hex(weight_abs_max)
        metadata["screen_kappa"] = f32_to_hex(kappa)
    metadata["w4_artifact_sha256"] = overlay_sha256
    metadata["tensors_sha256"] = packed_digest((name, data) for name, _, _, data in ordered_tensors)
    kv_q8_layers = (
        args.kv_q8_layers.strip()
        if args.kv_q8_layers is not None
        else ov_meta.get("kv_q8_layers", "").strip()
    )
    if kv_q8_layers:
        metadata["kv_q8_layers"] = kv_q8_layers

    write_safetensors(args.output, ordered_tensors, metadata)
    size_bytes = args.output.stat().st_size
    out_sha256 = sha256_file(args.output)
    print(f"[packed] {args.output}: {size_bytes / 1e6:.2f} MB ({size_bytes / (1 << 20):.2f} MiB, {size_bytes} bytes)")
    print(f"[sha256] {out_sha256}")


if __name__ == "__main__":
    main()
