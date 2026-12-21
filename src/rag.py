"""Retrieval-augmented generation over the REB corpus.

GROUND: answers are grounded in retrieved REB passages, not model memory.
Retriever: BM25 (lexical) — robust for low-resource Kinyarwanda, no embedder needed.
"""

from __future__ import annotations
import re, pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from src.reb_corpus import _read_file, _clean  # reuse the same cleaning as training


def _tok(text):
    return re.findall(r"\w+", text.lower())


def build_index(
    reb_folder="data/raw/reb", chunk_words=120, out="data/processed/rag_index.pkl"
):
    chunks = []
    for f in sorted(Path(reb_folder).glob("*.txt")) + sorted(
        Path(reb_folder).glob("*.pdf")
    ):
        words = _clean(_read_file(f)).split()
        for i in range(0, len(words), chunk_words):
            c = " ".join(words[i : i + chunk_words])
            if len(c.split()) >= 30:
                chunks.append({"source": f.name, "text": c})
    corpus = [_tok(c["text"]) for c in chunks]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump({"chunks": chunks, "corpus": corpus}, fh)
    print(f"[rag] indexed {len(chunks)} chunks -> {out}")
    return out


def load_index(path="data/processed/rag_index.pkl"):
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    return BM25Okapi(d["corpus"]), d["chunks"]


def retrieve(query, bm25, chunks, k=3):
    scores = bm25.get_scores(_tok(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [chunks[i] for i in top]


def grounded_answer(model, tokenizer, question, bm25, chunks, cfg, k=3):
    """Put retrieved REB passages in the prompt; model answers from them."""
    from src.model import generate

    ctx = retrieve(question, bm25, chunks, k)
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in ctx)
    grounded_q = (
        "Koresha gusa amakuru akurikira yo mu gitabo cya REB kugira ngo usubize ikibazo:\n"
        f"{context}\n\n"
        f"Ikibazo: {question}\n"
        "Subiza mu Kinyarwanda ushingiye ku makuru yatanzwe gusa."
    )
    return generate(model, tokenizer, grounded_q, cfg), ctx
