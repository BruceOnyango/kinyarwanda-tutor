"""Build a localised Kinyarwanda dataset from REB curriculum PDFs.

GROUND-G  raw PDFs in data/raw/reb/ are read-only; we only emit processed pairs.
GROUND-U  REB passages -> prompt/continuation pairs via a documented rule.
Licensing: REB content is property of the Government of Rwanda; used here for
           research WITH attribution. Keep PDFs local; do not redistribute.

Each ~120-word passage -> one pair: the opening is the prompt, the remainder is
the target continuation. Fine-tuning on REB should move continuations closer to
localised Kinyarwanda than the base model (that's the metric that demonstrates it).
"""
from __future__ import annotations
import re
from pathlib import Path

INSTRUCTION = "Komeza umwandiko ukurikira:"  # "Continue the following text:"

_BOILERPLATE = re.compile(
    r"(Rwanda Basic Education Board|P\.?\s?O\.?\s?BOX|Toll Free|info@reb\.rw|"
    r"www\.reb\.rw|Kigali|©|All rights reserved|umutungo wa Leta|Uburenganzira|ISBN)",
    re.IGNORECASE,
)

def _extract_text(pdf_path: Path) -> str:
    from pypdf import PdfReader  # lazy import
    reader = PdfReader(str(pdf_path))
    return "\n".join((p.extract_text() or "") for p in reader.pages)

def _clean(text: str) -> str:
    keep = []
    for ln in text.splitlines():
        s = " ".join(ln.split())
        if not s or _BOILERPLATE.search(s):
            continue
        if re.fullmatch(r"[\divxlcdmIVXLCDM.\-–—|•()]+", s):  # page nums / symbols
            continue
        keep.append(s)
    return " ".join(keep)

def _meta(name: str):
    low = name.lower()
    grade = next((g for g in ("p1", "p2", "p3", "p4", "p5", "p6") if g in low), None)
    return "kinyarwanda", grade

def load_reb(folder: str = "data/raw/reb", max_examples: int = 1500,
             chunk_words: int = 120):
    recs = []
    paths = sorted(Path(folder).glob("*.pdf"))
    if not paths:
        print(f"[reb] no PDFs in {folder}")
        return recs
    for path in paths:
        subject, grade = _meta(path.name)
        try:
            text = _clean(_extract_text(path))
        except Exception as e:
            print(f"[reb] skip {path.name}: {e}")
            continue
        words = text.split()
        for i in range(0, len(words), chunk_words):
            chunk = words[i:i + chunk_words]
            if len(chunk) < 30:
                continue
            k = max(8, len(chunk) // 4)
            recs.append({
                "conversation_id": f"reb_{path.stem}_{i}",
                "source": "reb_localised",
                "subject": subject, "grade": grade, "topic": None,
                "messages": [
                    {"role": "user", "content": f"{INSTRUCTION}\n\n{' '.join(chunk[:k])}"},
                    {"role": "assistant", "content": " ".join(chunk[k:])},
                ],
            })
            if len(recs) >= max_examples:
                return recs
    return recs