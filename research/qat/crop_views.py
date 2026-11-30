"""Fixed-resolution student views using the deployed Rust margin detector."""
from collections import defaultdict
import random
import sys
import math

import numpy as np


def paired_split(records, val_count, seed):
    """Hold out whole page IDs across sources, then expose both views of every training page."""
    groups = defaultdict(list)
    for row in records:
        groups[row["id"].split("/")[0]].append(row)
    if not 0 < val_count < len(records):
        raise ValueError("expected a nonempty training and validation split")
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    val = []
    while len(val) < val_count:
        for name in sorted(groups):
            if groups[name]:
                val.append(groups[name].pop())
                if len(val) == val_count:
                    break
    train = [dict(row, crop_view=crop) for name in sorted(groups)
             for row in groups[name] for crop in (False, True)]
    return train, val


def content_span(counts):
    """Half-open bounds of qualifying ink runs, matching preprocess/crop.rs."""
    edges = np.flatnonzero(np.diff(np.r_[False, counts >= 2, False]))
    runs = edges.reshape(-1, 2)
    valid = runs[runs[:, 1] - runs[:, 0] >= 4]
    return (int(valid[0, 0]), int(valid[-1, 1])) if len(valid) else None


def margin_box(image, pad=24):
    w, h = image.size
    if min(w, h) < 16 or max(w, h) > 200 * min(w, h):
        return None
    luma = image.convert("L")
    bg = int(np.searchsorted(np.cumsum(luma.histogram()), w * h * 9 // 10, side="right"))
    if bg < 160:
        return None
    ink = np.asarray(luma) <= bg - 64
    xs, ys = content_span(ink.sum(0)), content_span(ink.sum(1))
    if xs is None or ys is None:
        return None
    x, y = max(0, xs[0] - pad), max(0, ys[0] - pad)
    right, bottom = min(w, xs[1] + pad), min(h, ys[1] + pad)
    cw, ch = right - x, bottom - y
    area = 256 * round(cw / 16) * round(ch / 16)
    whole = 256 * round(w / 16) * round(h / 16)
    min_area, max_area = 56**2, 28**2 * 1280 * 10
    if whole < min_area:
        scale = math.sqrt(min_area / (w*h))
        whole = 256 * math.ceil(w*scale/16) * math.ceil(h*scale/16)
    elif whole > max_area:
        scale = math.sqrt(w*h / max_area)
        whole = 256 * math.floor(w/scale/16) * math.floor(h/scale/16)
    if ((w*h - cw*ch)*100 < 10*w*h or min(cw, ch) < 16 or max(cw, ch) > 200*min(cw, ch)
            or not min_area <= area <= max_area or area >= whole):
        return None
    return x, y, right, bottom


def student_image(mod, image, dim, crop):
    # Preserve source mode for the first Pillow resize, then operate on RGB.
    resize = sys.modules[mod.process_batch.__module__].resize_image_if_necessary
    first = resize(image, 64, dim).convert("RGB")
    box = margin_box(first) if crop else None
    return first.crop(box) if box else first
