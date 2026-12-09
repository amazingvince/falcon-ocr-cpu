"""Human-reference OCR metrics shared by Rust CPU benchmarks."""
from pathlib import Path
from collections import Counter
from statistics import mean, median
import unicodedata


def edit_distance(a: str | list[str], b: str | list[str]) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        pass
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def score(records, pages):
    if [Path(r["path"]) for r in records] != pages:
        raise ValueError("page order or count differs from the requested manifest")
    edits = chars = 0
    page_cer = []
    for page, row in zip(pages, records):
        truth = normalized(page.with_name("ground-truth.txt").read_text(encoding="utf-8-sig"))
        errors = edit_distance(truth, normalized(row["text"]))
        edits += errors
        chars += len(truth)
        if truth:
            page_cer.append(errors / len(truth))
    return dict(edits=edits, reference_chars=chars, cer=edits / chars,
                mean_page_cer=mean(page_cer), median_page_cer=median(page_cer),
                tokens=sum(r["output_tokens"] for r in records),
                finishes=dict(Counter(r["finish_reason"] for r in records)))
