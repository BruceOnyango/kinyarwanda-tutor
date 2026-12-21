"""Split the curated dataset into orthogonal train/val/test.

Principles:
  GROUND-O  splits are DISJOINT at the conversation level; we dedup and ASSERT that
            no conversation_id and no near-duplicate first-turn crosses two splits
  FORGE-F   deterministic (seeded shuffle)
  HONEST-H  the test split is carved once here and never touched for tuning

Run: python -m src.dataset
"""

from __future__ import annotations
import json, random, hashlib
from pathlib import Path
from src.config import load_config
from src.seeding import set_seed


def _read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _first_turn_key(rec) -> str:  # near-duplicate guard
    first = next((m["content"] for m in rec["messages"] if m["role"] == "user"), "")
    return hashlib.sha1(" ".join(first.lower().split()).encode("utf-8")).hexdigest()


def dedup(records):
    seen, out = set(), []
    for r in records:
        k = _first_turn_key(r)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def assert_orthogonal(splits: dict):  # GROUND-O: fail loudly on leakage
    keys = {n: {_first_turn_key(r) for r in rs} for n, rs in splits.items()}
    ids = {n: {r["conversation_id"] for r in rs} for n, rs in splits.items()}
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert not (ids[a] & ids[b]), f"LEAKAGE: shared conversation_id: {a} vs {b}"
            assert not (
                keys[a] & keys[b]
            ), f"LEAKAGE: near-duplicate first turn: {a} vs {b}"
    print("  [ok] splits orthogonal — no shared ids or near-duplicate first turns")


def main(cfg: dict) -> None:
    set_seed(cfg["seed"])
    proc = Path(cfg["paths"]["processed_dir"])
    records = dedup(_read(proc / "dataset.jsonl"))

    primary = [r for r in records if r["source"] == "whatsapp_primary"]
    reb = [r for r in records if r["source"] == "reb_localised"]
    secondary = [
        r for r in records if r["source"] not in ("whatsapp_primary", "reb_localised")
    ]
    random.shuffle(primary)
    random.shuffle(reb)
    random.shuffle(secondary)

    # held-out localised test = a slice of REB + the tiny primary probe
    n_reb_test = int(cfg["data"].get("reb_test_frac", 0.15) * len(reb))
    reb_test, reb_train = reb[:n_reb_test], reb[n_reb_test:]
    n_ptrain = int(cfg["data"]["primary_train_frac"] * len(primary))
    reb_os = cfg["data"].get("reb_oversample", 1)

    test = reb_test + primary[n_ptrain:]
    train = secondary + reb_train + primary[:n_ptrain]
    random.shuffle(train)

    # carve val BEFORE oversampling so a REB copy can't straddle train/val
    val, train = train[: cfg["data"]["val_size"]], train[cfg["data"]["val_size"] :]

    # oversample REB inside train only — duplicates stay within train, no leakage
    if reb_os > 1:
        reb_in_train = [r for r in train if r["source"] == "reb_localised"]
        train += reb_in_train * (reb_os - 1)
        random.shuffle(train)

    splits = {"train": train, "val": val, "test": test}
    print(
        f"  train={len(train)}  val={len(val)}  test={len(test)} "
        f"(reb_test={len(reb_test)}, primary_probe={len(primary[n_ptrain:])})"
    )
    assert_orthogonal(splits)
    for name, recs in splits.items():
        with (proc / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote train/val/test -> {proc}")


if __name__ == "__main__":
    main(load_config())
