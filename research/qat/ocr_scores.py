"""Human-reference OCR metrics shared by Rust CPU benchmarks."""
from pathlib import Path
from collections import Counter
from statistics import mean, median
import unicodedata
from rapidfuzz.distance import Levenshtein


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def score(records, pages):
    if [Path(r["path"]) for r in records] != pages:
        raise ValueError("page order or count differs from the requested manifest")
    edits = chars = 0
    page_cer = []
    for page, row in zip(pages, records):
        truth = normalized(page.with_name("ground-truth.txt").read_text(encoding="utf-8-sig"))
        errors = Levenshtein.distance(truth, normalized(row["text"]))
        edits += errors
        chars += len(truth)
        if truth:
            page_cer.append(errors / len(truth))
    return dict(edits=edits, reference_chars=chars, cer=edits / chars,
                mean_page_cer=mean(page_cer), median_page_cer=median(page_cer),
                tokens=sum(r["output_tokens"] for r in records),
                finishes=dict(Counter(r["finish_reason"] for r in records)))
