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


def _percentile_90_rect(luma_arr, x0, y0, x1, y1):
    if x1 <= x0 or y1 <= y0:
        return None
    sub = luma_arr[y0:y1, x0:x1]
    hist = np.bincount(sub.ravel(), minlength=256)
    rank = (sub.size * 9) // 10
    return int(np.searchsorted(np.cumsum(hist), rank, side="right"))


def _classify_bezel_moat(line_1d, bg):
    span_len = int(line_1d.size)
    if span_len == 0:
        return False, False
    mean_limit = min(max(0, bg - 40), 115)
    dark_48 = min(max(0, bg - 48), 115)
    ink_64 = max(0, bg - 64)
    s = int(line_1d.sum(dtype=np.uint64))
    dark_cnt = int(np.count_nonzero(line_1d <= dark_48))
    ink_cnt = int(np.count_nonzero(line_1d <= ink_64))
    is_bezel = (s < span_len * mean_limit) or (dark_cnt * 100 >= span_len * 35)
    is_moat = ink_cnt * 100 < span_len * 2
    return is_bezel, is_moat


def _strip_has_reverse_video_text(luma_arr, x0, y0, x1, y1, core_bg):
    """Match Rust `preprocess::crop::strip_has_reverse_video_text` bit-for-bit."""
    if x1 <= x0 or y1 <= y0:
        return False
    sub = luma_arr[y0:y1, x0:x1]
    area = int(sub.size)
    bright_thresh = max(0, int(core_bg) - 25)
    bright_pixels = int(np.count_nonzero(sub >= bright_thresh))
    if bright_pixels * 1000 < area * 15:
        return False
    if sub.shape[1] >= 2:
        row_diffs = np.abs(sub[:, 1:].astype(np.int16) - sub[:, :-1].astype(np.int16)) >= 70
        if int(np.count_nonzero(row_diffs.sum(axis=1) >= 6)) >= 3:
            return True
    if sub.shape[0] >= 2:
        col_diffs = np.abs(sub[1:, :].astype(np.int16) - sub[:-1, :].astype(np.int16)) >= 70
        if int(np.count_nonzero(col_diffs.sum(axis=0) >= 6)) >= 3:
            return True
    return False


def _detect_edge_bezel(length, max_bezel, line_class_fn):
    bezel_end = 0
    while bezel_end < max_bezel and bezel_end < length:
        is_bezel, _ = line_class_fn(bezel_end)
        if not is_bezel:
            break
        bezel_end += 1
    if bezel_end == 0:
        return 0
    search_end = min(bezel_end + 2, max(0, length - 4))
    for moat_start in range(bezel_end, search_end + 1):
        if moat_start + 4 <= length and all(line_class_fn(moat_start + off)[1] for off in range(4)):
            return moat_start
    return 0


def _finalize_box(x, y, cw, ch, w, h):
    if cw <= 0 or ch <= 0:
        return None
    area = 256 * round(cw / 16) * round(ch / 16)
    whole = 256 * round(w / 16) * round(h / 16)
    min_area, max_area = 56**2, 28**2 * 1280 * 10
    if whole < min_area:
        scale = math.sqrt(min_area / (w * h))
        whole = 256 * math.ceil(w * scale / 16) * math.ceil(h * scale / 16)
    elif whole > max_area:
        scale = math.sqrt(w * h / max_area)
        whole = 256 * math.floor(w / scale / 16) * math.floor(h / scale / 16)
    if (
        (w * h - cw * ch) * 100 < 10 * w * h
        or min(cw, ch) < 16
        or max(cw, ch) > 200 * min(cw, ch)
        or not min_area <= area <= max_area
        or area >= whole
    ):
        return None
    return x, y, x + cw, y + ch


def margin_box_adaptive(image, pad=24):
    """Bezel-aware margin box matching Rust `preprocess::margin_crop_adaptive` bit-for-bit."""
    w, h = image.size
    if min(w, h) < 16 or max(w, h) > 200 * min(w, h):
        return None
    luma_arr = np.asarray(image.convert("L"), dtype=np.uint8)
    max_bx = w // 7
    max_by = h // 7
    cx0, cx1 = (max_bx, w - max_bx) if w > max_bx * 2 else (0, w)
    cy0, cy1 = (max_by, h - max_by) if h > max_by * 2 else (0, h)
    core_bg = _percentile_90_rect(luma_arr, cx0, cy0, cx1, cy1)
    if core_bg is None or core_bg < 160:
        return None

    left_peel = _detect_edge_bezel(w, max_bx, lambda s: _classify_bezel_moat(luma_arr[cy0:cy1, s], core_bg))
    if left_peel > 0 and _strip_has_reverse_video_text(luma_arr, 0, 0, left_peel, h, core_bg):
        left_peel = 0
    right_peel = _detect_edge_bezel(w, max_bx, lambda s: _classify_bezel_moat(luma_arr[cy0:cy1, w - 1 - s], core_bg))
    if right_peel > 0 and _strip_has_reverse_video_text(luma_arr, w - right_peel, 0, w, h, core_bg):
        right_peel = 0
    top_peel = _detect_edge_bezel(h, max_by, lambda s: _classify_bezel_moat(luma_arr[s, cx0:cx1], core_bg))
    if top_peel > 0 and _strip_has_reverse_video_text(luma_arr, 0, 0, w, top_peel, core_bg):
        top_peel = 0
    bottom_peel = _detect_edge_bezel(h, max_by, lambda s: _classify_bezel_moat(luma_arr[h - 1 - s, cx0:cx1], core_bg))
    if bottom_peel > 0 and _strip_has_reverse_video_text(luma_arr, 0, h - bottom_peel, w, h, core_bg):
        bottom_peel = 0

    x0, x1 = left_peel, max(0, w - right_peel)
    y0, y1 = top_peel, max(0, h - bottom_peel)

    direct = margin_box(image, pad=pad)
    if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
        return direct
    if direct is not None and direct[0] >= x0 and direct[1] >= y0 and direct[2] <= x1 and direct[3] <= y1:
        return direct
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None

    bg = _percentile_90_rect(luma_arr, x0, y0, x1, y1)
    if bg is None or bg < 160:
        return None
    ink = luma_arr[y0:y1, x0:x1] <= bg - 64
    xs, ys = content_span(ink.sum(0)), content_span(ink.sum(1))
    if xs is None or ys is None:
        return None
    left, right_c = x0 + xs[0], x0 + xs[1]
    top, bottom_c = y0 + ys[0], y0 + ys[1]
    x = max(x0, left - pad)
    y = max(y0, top - pad)
    right = min(x1, right_c + pad)
    bottom = min(y1, bottom_c + pad)
    return _finalize_box(x, y, right - x, bottom - y, w, h)

