"""Curate the CBC-tagged dataset from raw sources.

Principles:
  GROUND-G  raw is read-only; we only ever write to data/processed
  GROUND-N  deterministic & re-runnable: raw -> this script -> dataset.jsonl
  GROUND-R  prints a distribution summary (sources, subjects, turn lengths)
  GROUND-U  CBC tagging is an explicit, documented rule table

Run on Colab (downloads african-ultrachat):   python -m src.data_prep
Run locally (WhatsApp only, no heavy deps):    python -m src.data_prep --no-ultrachat
"""

from __future__ import annotations
import argparse, json, re
from pathlib import Path
from collections import Counter
from src.config import load_config
from src.seeding import set_seed

ROLE_MAP = {
    "student": "user",
    "umunyeshuri": "user",
    "s": "user",
    "teacher": "assistant",
    "mwarimu": "assistant",
    "t": "assistant",
}


def _parse_meta(line: str) -> dict:
    meta = {}
    for part in line.lstrip("#").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            meta[k.strip().lower()] = v.strip()
    return meta


def parse_whatsapp(path: Path):
    meta = {"subject": None, "grade": None, "topic": None}
    messages = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            meta.update(_parse_meta(line))
            continue
        m = re.match(r"^([A-Za-z]+)\s*[:\-]\s*(.*)$", line)
        if not m:
            continue
        role, text = ROLE_MAP.get(m.group(1).lower()), m.group(2).strip()
        if role and text:
            messages.append({"role": role, "content": text})
    if messages and messages[0]["role"] == "assistant":
        messages = messages[1:]  # a training chat starts on a user turn
    if len(messages) < 2:
        return None
    return {
        "conversation_id": path.stem,
        "source": "whatsapp_primary",
        "subject": meta["subject"],
        "grade": meta["grade"],
        "topic": meta["topic"],
        "messages": messages,
    }


def load_whatsapp(folder: str):
    return [
        r
        for p in sorted(Path(folder).glob("*.txt"))
        if (r := parse_whatsapp(p)) is not None
    ]


def load_ultrachat(repo: str, split: str = "train"):
    from datasets import load_dataset  # lazy import: only needed on Colab

    ds = load_dataset(repo, data_files=f"{split}/Kinyarwanda.jsonl", split="train")
    return [
        {
            "conversation_id": r.get("prompt_id", f"auc_{split}_{i}"),
            "source": "african_ultrachat",
            "subject": None,
            "grade": None,
            "topic": None,
            "messages": r["messages"],
        }
        for i, r in enumerate(ds)
    ]


def load_aya(max_examples: int = 2000):
    """GROUND: general Kinyarwanda instruction pairs (Aya Collection, kinyarwanda split).
    Secondary FLUENCY data -> improves coherence, NOT localisation.
    Enters the train pool only (source != whatsapp_primary).
    """
    from datasets import load_dataset  # lazy import: only on Colab/Kaggle

    ds = load_dataset(
        "CohereForAI/aya_collection_language_split", "kinyarwanda", split="train"
    )
    out = []
    for i, r in enumerate(ds):
        inp = (r.get("inputs") or "").strip()
        tgt = (r.get("targets") or "").strip()
        if not inp or not tgt:
            continue
        out.append(
            {
                "conversation_id": f"aya_{i}",
                "source": "aya_secondary",
                "subject": None,
                "grade": None,
                "topic": None,
                "messages": [
                    {"role": "user", "content": inp},
                    {"role": "assistant", "content": tgt},
                ],
            }
        )
        if len(out) >= max_examples:
            break
    return out


# GROUND-U: documented, rule-based CBC tagging (extend from the REB syllabi)
TOPIC_KEYWORDS = {
    "imigabane": ("math", "fractions"),
    "fraction": ("math", "fractions"),
    "guteranya": ("math", "addition"),
    "gukuba": ("math", "multiplication"),
    "ibimera": ("set", "plants"),
    "amazi": ("set", "water"),
    "umubiri": ("set", "human body"),
}


def cbc_tag(rec: dict) -> dict:
    if rec["subject"]:
        return rec
    text = " ".join(m["content"] for m in rec["messages"]).lower()
    for kw, (subj, topic) in TOPIC_KEYWORDS.items():
        if kw in text:
            rec["subject"], rec["topic"] = subj, topic
            break
    return rec


def summarize(records):  # GROUND-R
    print(f"  conversations: {len(records)}")
    print("  by source   :", dict(Counter(r["source"] for r in records)))
    print("  by subject  :", dict(Counter(r["subject"] or "untagged" for r in records)))
    turns = [len(r["messages"]) for r in records]
    if turns:
        print(
            f"  turns/conv  : min {min(turns)}, mean {sum(turns)/len(turns):.1f}, max {max(turns)}"
        )


def main(cfg: dict, use_ultrachat: bool = True) -> None:
    set_seed(cfg["seed"])
    records = load_whatsapp(cfg["paths"]["raw_whatsapp"])
    print(f"[whatsapp] {len(records)} conversations")
    if use_ultrachat:
        auc = load_ultrachat(cfg["data"]["ultrachat_repo"])
        print(f"[african-ultrachat] {len(auc)} conversations")
        records += auc
    if cfg["data"].get("use_aya"):
        aya = load_aya(cfg["data"].get("aya_max", 2000))
        print(f"[aya] {len(aya)} conversations")
        records += aya
    if cfg["data"].get("use_reb"):
        from src.reb_corpus import load_reb

        reb = load_reb(
            cfg["paths"].get("raw_reb", "data/raw/reb"),
            cfg["data"].get("reb_max", 1500),
        )
        print(f"[reb] {len(reb)} pairs")
        records += reb
    records = [cbc_tag(r) for r in records]
    print("[summary]")
    summarize(records)
    out = Path(cfg["paths"]["processed_dir"]) / "dataset.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] wrote {len(records)} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--no-ultrachat", action="store_true", help="WhatsApp only; skip HF download"
    )
    main(load_config(), use_ultrachat=not ap.parse_args().no_ultrachat)
