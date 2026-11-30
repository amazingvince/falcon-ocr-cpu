"""Build frequency-ranked proposal heads from a training index and a trained draft head."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("head", "index", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with args.index.open(encoding="utf-8-sig") as stream:
        for line in stream:
            counts.update(json.loads(line)["token_ids"])
    if not counts:
        raise ValueError("training index contains no token IDs")
    with safe_open(str(args.head), framework="np") as source:
        tensors = {k: source.get_tensor(k) for k in source.keys()}
        meta = dict(source.metadata() or {})
    # Acceptance belongs to a particular head and verifier. Trimming changes
    # the softmax denominator as well as the tokens the head can propose.
    meta.pop("mean_accept", None)
    ids = tensors["vocab_ids"]
    output = "head.weight" if "head.weight" in tensors else "head_up.weight"
    if ids.ndim != 1 or len(set(ids.tolist())) != len(ids) or tensors[output].shape[0] != len(ids):
        raise ValueError("expected unique draft vocabulary IDs and one output row per ID")
    ranked = sorted(range(len(ids)), key=lambda i: -counts[int(ids[i])])
    total = counts.total()
    for size in args.sizes:
        if not 0 < size < len(ids):
            raise ValueError(f"invalid shortlist size {size}")
        # Preserve original tie order at inference.
        rows = np.sort(ranked[:size])
        dest = args.out / f"draft-{size}.safetensors"
        if dest.exists():
            raise FileExistsError(dest)
        save_file({**tensors, output: tensors[output][rows], "vocab_ids": ids[rows]},
                  str(dest), metadata={**meta, "draft_vocab": str(size)})
        print(size, sum(counts[int(v)] for v in ids[rows]), "/", total, flush=True)


if __name__ == "__main__":
    main()
