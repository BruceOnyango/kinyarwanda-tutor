"""Build a localised Kinyarwanda dataset from REB files (PDF or TXT).

GROUND-G  raw files in data/raw/reb/ are read-only; we only emit processed pairs.
GROUND-U  REB passages -> prompt/continuation pairs via a documented rule.
Licensing: REB content is property of the Government of Rwanda; used for research
           WITH attribution. Keep files local; do not redistribute.
"""

from __future__ import annotations
import re
from pathlib import Path

INSTRUCTION = "Komeza umwandiko ukurikira:"  # "Continue the following text:"

_BOILERPLATE = re.compile(
    r"(Rwanda Basic Education Board|P\.?\s?O\.?\s?BOX|Toll Free|info@reb\.rw|"
    r"www\.reb\.rw|Kigali|©|All rights reserved|umutungo wa Leta|Uburenganzira|ISBN|"
    r"Skip to main content|Section outline|Admin Dashboard|guest access|"
    r"Activities\s*:|Collapse|Dismiss this notification|Uploaded )",
    re.IGNORECASE,
)
_JUNK_LINE = {
    "good",
    "image",
    "log in",
    "home",
    "calendar",
    "library",
    "reb",
    "general",
    "label",
    "ibibazo",
    "activities",
    "collapse",
}


def _read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # lazy import

        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _clean(text: str) -> str:
    keep = []
    for ln in text.splitlines():
        s = " ".join(ln.split())
        if not s or _BOILERPLATE.search(s):
            continue
        if s.lower() in _JUNK_LINE:
            continue
        if re.fullmatch(r"[\divxlcdmIVXLCDM.\-–—|•()/]+", s):
            continue
        keep.append(s)
    return " ".join(keep)


def _meta(name: str):
    low = name.lower()
    grade = next((g for g in ("p1", "p2", "p3", "p4", "p5", "p6") if g in low), None)
    return "kinyarwanda", grade


def load_reb(
    folder: str = "data/raw/reb", max_examples: int = 1500, chunk_words: int = 120
):
    recs = []
    paths = sorted(list(Path(folder).glob("*.pdf")) + list(Path(folder).glob("*.txt")))
    if not paths:
        print(f"[reb] no PDF/TXT in {folder}")
        return recs
    for path in paths:
        subject, grade = _meta(path.name)
        try:
            text = _clean(_read_file(path))
        except Exception as e:
            print(f"[reb] skip {path.name}: {e}")
            continue
        words = text.split()
        for i in range(0, len(words), chunk_words):
            chunk = words[i : i + chunk_words]
            if len(chunk) < 30:
                continue
            k = max(8, len(chunk) // 4)
            recs.append(
                {
                    "conversation_id": f"reb_{path.stem}_{i}",
                    "source": "reb_localised",
                    "subject": subject,
                    "grade": grade,
                    "topic": None,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"{INSTRUCTION}\n\n{' '.join(chunk[:k])}",
                        },
                        {"role": "assistant", "content": " ".join(chunk[k:])},
                    ],
                }
            )
            if len(recs) >= max_examples:
                return recs
    return recs
