"""Baselines you must beat (FORGE-R).

Fine-tuning only earns its place if it beats these:
  1. constant  - a fixed reply for every input: the trivial floor for chrF++/localisation
  2. zero_shot - the base model with no fine-tuning: the meaningful bar

Principles:
  FORGE-R  baselines established BEFORE fine-tuning
  HONEST-H run these on the VAL split in development; the TEST split is used once,
           in Layer 5 (evaluate), for the final side-by-side
  FORGE-E  split name + which baseline come from CLI/config, nothing hardcoded
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
from src.config import load_config
from src.seeding import set_seed

CONSTANT_REPLY = (
    "Mwiriwe! Reka tubyige. Mbwira aho ugeze ndagufashe."  # fixed floor reply
)


def _read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _first_user(msgs):
    return next((m["content"] for m in msgs if m["role"] == "user"), "")


def _reference(msgs):
    return next((m["content"] for m in msgs if m["role"] == "assistant"), "")


def constant_baseline(records):
    return [
        {
            "question": _first_user(r["messages"]),
            "reference": _reference(r["messages"]),
            "prediction": CONSTANT_REPLY,
        }
        for r in records
    ]


def zero_shot_baseline(records, cfg):
    from src.model import load_base_model, load_tokenizer, generate  # GPU/cloud only

    tok, model = load_tokenizer(cfg), load_base_model(cfg)
    out = []
    for r in records:
        q = _first_user(r["messages"])
        out.append(
            {
                "question": q,
                "reference": _reference(r["messages"]),
                "prediction": generate(model, tok, q, cfg),
            }
        )
    return out


def main(cfg, split="val", which="zero_shot"):
    set_seed(cfg["seed"])
    proc = Path(cfg["paths"]["processed_dir"])
    records = _read(proc / f"{split}.jsonl")
    if not records:
        print(f"[warn] {split}.jsonl is empty - run on Colab after full data prep.")
        return
    preds = (
        constant_baseline(records)
        if which == "constant"
        else zero_shot_baseline(records, cfg)
    )
    out = proc / f"preds_{which}_{split}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[done] {which} baseline on {split}: {len(preds)} preds -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--which", choices=["constant", "zero_shot"], default="zero_shot")
    a = ap.parse_args()
    main(load_config(), a.split, a.which)
