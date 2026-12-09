"""Prepack a text-only EAGLE draft for the native Rust loader."""
import argparse
import hashlib
from pathlib import Path
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.qat.train_qat import w4g32_asym_tensors


def check_draft_window(meta):
    """Refuse window metadata that the native loader (src/draft_head.rs) refuses.

    A missing value is 0. Sink tokens need a window, a window holds at least
    2 tokens, and at most half of it is sink tokens.
    """
    values = {}
    for key in ("draft_window", "draft_sink_tokens"):
        raw = meta.get(key, "0")
        if not (raw.isascii() and raw.isdigit()):
            raise ValueError(f"invalid {key} metadata: {raw}")
        values[key] = int(raw)
    window, sink = values["draft_window"], values["draft_sink_tokens"]
    if window == 0:
        if sink != 0:
            raise ValueError(f"draft_sink_tokens ({sink}) requires draft_window > 0")
    elif window < 2 or sink > window // 2:
        raise ValueError(f"invalid draft_window / draft_sink_tokens: {window} / {sink}")


def pack(source, out):
    if source.resolve() == out.resolve():
        raise ValueError("choose a separate destination for the packed drafter")
    tensors = {}
    with safe_open(str(source), framework="pt") as f:
        in_meta = dict(f.metadata() or {})
        fmt = in_meta.get("format")
        if fmt not in ("falcon-ocr-draft-head-v1", "falcon-ocr-draft-head-v2") or in_meta.get("image") != "false":
            raise ValueError("expected a text-only FP32 draft export")
        is_v1 = fmt == "falcon-ocr-draft-head-v1"
        if in_meta.get("num_layers") not in (None, "1") or in_meta.get("vis_mode") not in (None, "none"):
            raise ValueError("packer supports single-layer text-only draft exports")
        raw_layers = [x.strip() for x in in_meta.get("layers", "").split(",") if x.strip()]
        if len(raw_layers) < 1:
            raise ValueError("draft head needs at least one feature layer")
        layers = [int(x) for x in raw_layers]
        if any(layer < 0 for layer in layers):
            raise ValueError(f"negative draft head feature layer in {layers}")
        if len(set(layers)) != len(layers):
            raise ValueError(f"duplicate draft head feature layers: {layers}")
        if is_v1 and len(layers) != 3:
            raise ValueError(f"v1 draft head requires 3 feature layers, got {len(layers)}")
        if "n_feat_layers" in in_meta and int(in_meta["n_feat_layers"]) != len(layers):
            raise ValueError(
                f"draft head n_feat_layers ({in_meta['n_feat_layers']}) != len(layers) ({len(layers)})"
            )
        check_draft_window(in_meta)
        for name in f.keys():
            if is_v1 and name.startswith("blocks."):
                raise ValueError(f"unexpected v2 block tensor in v1 draft export: {name}")
            w = f.get_tensor(name)
            dst_name = name if is_v1 else name.removeprefix("blocks.0.")
            if dst_name.startswith("blocks."):
                raise ValueError(f"unsupported multi-layer draft tensor {name}")
            if dst_name in ("norm.weight", "vocab_ids"):
                tensors[dst_name] = w
            elif dst_name.endswith(".weight") and w.ndim == 2 and w.shape[1] % 32 == 0 and w.dtype == torch.float32:
                if not w.isfinite().all():
                    raise ValueError(f"nonfinite draft projection {name}")
                tensors.update(w4g32_asym_tensors(dst_name.removesuffix(".weight"), w))
            else:
                raise ValueError(f"unsupported draft tensor {name}")
    meta = dict(in_meta)
    with source.open("rb") as stream:
        meta["source_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    meta["n_feat_layers"] = str(len(layers))
    meta["format"] = "falcon-ocr-draft-head-w4g32-v1" if is_v1 else "falcon-ocr-draft-head-w4g32-v2"
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".partial")
    save_file(tensors, str(temp), metadata=meta)
    temp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pack(args.source, args.out)
