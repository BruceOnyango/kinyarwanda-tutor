"""End-to-end pipeline: data -> split -> train -> evaluate, from one command.

Principle: reproducibility - "if I can't re-run it from the README, it's not done."
Heavy steps (train/evaluate) need the Colab [cloud] profile + GPU.
Colab (full):        python scripts/run_pipeline.py
Laptop (data only):  python scripts/run_pipeline.py --data-only --no-ultrachat
"""

from __future__ import annotations
import argparse
from src.config import load_config
from src import data_prep, dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--no-ultrachat", action="store_true")
    args = ap.parse_args()
    cfg = load_config()

    print("== 1/4 data_prep ==")
    data_prep.main(cfg, use_ultrachat=not args.no_ultrachat)
    print("== 2/4 split ==")
    dataset.main(cfg)
    if args.data_only:
        print("data-only: stopping before train/evaluate.")
        return
    print("== 3/4 train ==")
    __import__("src.train", fromlist=["main"]).main(cfg)
    print("== 4/4 evaluate ==")
    __import__("src.evaluate", fromlist=["main"]).main(cfg)


if __name__ == "__main__":
    main()
