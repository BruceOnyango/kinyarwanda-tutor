"""HONEST evaluation: base vs fine-tuned on the held-out test set (used ONCE).

Principles:
  HONEST-H test split loaded here only, for final reporting (never for tuning)
  HONEST-S side-by-side: constant -> zero-shot base -> fine-tuned
  HONEST-E chrF++ (right for agglutinative Kinyarwanda) + the localisation metric
  HONEST-O overall + per-subject slice + qualitative error analysis (worst cases)
  HONEST-N bootstrap confidence intervals, not a single cherry-picked number
  HONEST-T writes the numbers the model card cites
  FORGE-O  logs the run (git commit + metrics)
Run on Colab (after training):  python -m src.evaluate
"""

from __future__ import annotations
import json, random, csv
from pathlib import Path
import sacrebleu
from src.config import load_config
from src.seeding import set_seed
from src.localization import corpus_localization
from src.baselines import CONSTANT_REPLY, _read, _first_user, _reference
from src.tracking import log_run


def chrf(hyps, refs):
    return sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score  # chrF++


def s_chrf(h, r):
    return sacrebleu.sentence_chrf(h, [r], word_order=2).score


def bootstrap_ci(hyps, refs, n=1000, alpha=0.05):  # HONEST-N
    idx = list(range(len(hyps)))
    xs = []
    for _ in range(n):
        s = [random.choice(idx) for _ in idx]
        xs.append(chrf([hyps[i] for i in s], [refs[i] for i in s]))
    xs.sort()
    return sum(xs) / len(xs), xs[int(alpha / 2 * n)], xs[int((1 - alpha / 2) * n)]


def score_system(name, preds, refs):
    loc = corpus_localization(preds)
    _, lo, hi = bootstrap_ci(preds, refs)
    return {
        "system": name,
        "chrf++": round(chrf(preds, refs), 2),
        "chrf++_ci95": [round(lo, 2), round(hi, 2)],
        "localization": None if loc is None else round(loc, 3),
    }


def main(cfg):
    set_seed(cfg["seed"])
    proc = Path(cfg["paths"]["processed_dir"])
    test = _read(proc / "test.jsonl")
    if not test:
        print("[warn] test.jsonl empty - run full data prep on Colab first.")
        return
    refs = [_reference(r["messages"]) for r in test]
    qs = [_first_user(r["messages"]) for r in test]
    subj = [r.get("subject") or "untagged" for r in test]

    # One model load: adapters ON = fine-tuned, adapters OFF = zero-shot base.
    from src.model import load_finetuned_model, load_tokenizer, generate

    tok, ft = load_tokenizer(cfg), load_finetuned_model(cfg)
    ft_preds, base_preds = [], []
    for q in qs:
        ft_preds.append(generate(ft, tok, q, cfg))
        with ft.disable_adapter():
            base_preds.append(generate(ft, tok, q, cfg))
    systems = {
        "constant": [CONSTANT_REPLY] * len(test),
        "zero_shot_base": base_preds,
        "fine_tuned": ft_preds,
    }

    rows = [score_system(n, p, refs) for n, p in systems.items()]  # HONEST-S/E/N
    print(f"\n== Overall (test, n={len(test)}) ==")
    for r in rows:
        print(
            f"  {r['system']:>14}  chrF++ {r['chrf++']:>5}  CI95 {r['chrf++_ci95']}  loc {r['localization']}"
        )

    by_subject = {
        s: {
            n: round(
                chrf(
                    [systems[n][i] for i in range(len(test)) if subj[i] == s],
                    [refs[i] for i in range(len(test)) if subj[i] == s],
                ),
                2,
            )
            for n in systems
        }
        for s in sorted(set(subj))
    }  # HONEST-O slice
    print("\n== chrF++ by subject ==")
    [print(f"  {s:>10}: {d}") for s, d in by_subject.items()]

    worst = sorted(range(len(test)), key=lambda i: s_chrf(ft_preds[i], refs[i]))[:10]
    errors = [
        {
            "question": qs[i],
            "reference": refs[i],
            "fine_tuned": ft_preds[i],
            "chrf++": round(s_chrf(ft_preds[i], refs[i]), 1),
        }
        for i in worst
    ]  # HONEST-O qualitative

    with (proc / "human_eval.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:  # blind human eval
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "question",
                "answer_A",
                "answer_B",
                "A_is",
                "correctness_1_5",
                "fluency_1_5",
                "pedagogy_1_5",
                "cultural_fit_1_5",
            ]
        )
        for i in range(len(test)):
            flip = random.random() < 0.5
            a, b = (
                (ft_preds[i], base_preds[i]) if flip else (base_preds[i], ft_preds[i])
            )
            w.writerow(
                [
                    i,
                    qs[i],
                    a,
                    b,
                    "fine_tuned" if flip else "zero_shot_base",
                    "",
                    "",
                    "",
                    "",
                ]
            )

    results = {
        "n_test": len(test),
        "overall": rows,
        "by_subject": by_subject,
        "worst_cases": errors,
    }
    (proc / "eval_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    try:
        import matplotlib.pyplot as plt, numpy as np

        names = list(systems)
        c = [next(r["chrf++"] for r in rows if r["system"] == n) for n in names]
        l = [
            (next(r["localization"] for r in rows if r["system"] == n) or 0) * 100
            for n in names
        ]
        x = np.arange(len(names))
        plt.bar(x - 0.17, c, 0.34, label="chrF++")
        plt.bar(x + 0.17, l, 0.34, label="localization x100")
        plt.xticks(x, names, rotation=10)
        plt.legend()
        plt.title("Base vs fine-tuned (test)")
        plt.tight_layout()
        plt.savefig(proc / "eval_chart.png", dpi=150)
        print(f"[chart] -> {proc/'eval_chart.png'}")
    except Exception as e:
        print("[chart skipped]", e)

    log_run(cfg, {"overall": rows, "by_subject": by_subject}, note="final test eval")
    print(f"[done] -> eval_results.json, human_eval.csv")


if __name__ == "__main__":
    main(load_config())
