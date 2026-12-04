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


def pack(source, out):
    if source.resolve() == out.resolve():
        raise ValueError("choose a separate destination for the packed drafter")
    tensors = {}
    with safe_open(str(source), framework="pt") as f:
        meta = f.metadata() or {}
        fmt = meta.get("format")
        if fmt not in ("falcon-ocr-draft-head-v1", "falcon-ocr-draft-head-v2") or meta.get("image") != "false":
            raise ValueError("expected a text-only FP32 draft export")
        if meta.get("num_layers") not in (None, "1") or meta.get("vis_mode") not in (None, "none"):
            raise ValueError("packer supports single-layer text-only draft exports")
        if "draft_window" in meta:
            if int(meta["draft_window"]) < 0:
                raise ValueError(f"invalid draft_window metadata: {meta['draft_window']}")
        if "draft_sink_tokens" in meta:
            if int(meta["draft_sink_tokens"]) < 0:
                raise ValueError(f"invalid draft_sink_tokens metadata: {meta['draft_sink_tokens']}")
        for name in f.keys():
            w = f.get_tensor(name)
            dst_name = name.removeprefix("blocks.0.") if fmt == "falcon-ocr-draft-head-v2" else name
            if dst_name in ("norm.weight", "vocab_ids"):
                tensors[dst_name] = w
            elif dst_name.endswith(".weight") and w.ndim == 2 and w.shape[1] % 32 == 0 and w.dtype == torch.float32:
                if not w.isfinite().all():
                    raise ValueError(f"nonfinite draft projection {name}")
                tensors.update(w4g32_asym_tensors(dst_name.removesuffix(".weight"), w))
            else:
                raise ValueError(f"unsupported draft tensor {name}")
    with source.open("rb") as stream:
        meta["source_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    layers = [x for x in meta.get("layers", "").split(",") if x.strip()]
    meta["n_feat_layers"] = str(len(layers))
    meta["format"] = "falcon-ocr-draft-head-w4g32-v1" if len(layers) == 3 else "falcon-ocr-draft-head-w4g32-v2"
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
