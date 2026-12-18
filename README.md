# Kinyarwanda Curriculum-Aligned Tutoring Assistant

Fine-tunes Qwen2.5 into a **Kinyarwanda tutor** whose explanations are **localised to Rwanda**
and **aligned to the REB Competence-Based Curriculum** - a content/curriculum-fit gap identified
with the Rwanda Education Board. Built against four principle sets: **GROUND** (data), **FORGE**
(training), **HONEST** (evaluation), **SAFE** (security), with SOLID structure and low-latency inference.

## Structure
- `config/config.yaml` - all hyperparameters/paths (FORGE-E)
- `src/config.py`, `src/seeding.py` - config + reproducible seeds (FORGE-E/F, SAFE-S)
- `src/data_prep.py`, `src/dataset.py` - curate + orthogonal splits + leakage check (GROUND)
- `src/model.py` - safe model load + generation (SAFE-E, SPEED)
- `src/baselines.py` - constant + zero-shot baselines to beat (FORGE-R)
- `src/train.py`, `src/tracking.py` - QLoRA + run accountability (FORGE)
- `src/evaluate.py`, `src/localization.py` - chrF++, localisation, CIs, slices, errors (HONEST)
- `app/app.py` - streaming base-vs-fine-tuned demo (SPEED)
- `docs/DATASHEET.md`, `docs/MODEL_CARD.md` - GROUND-D, HONEST-T
- `runs/` - per-run logs (git commit + config + metrics) (FORGE-O)

## Setup
Laptop (edit + data): `pip install -e ".[dev]"`
Colab (train/eval/demo): `pip install -e ".[cloud,app]"`
Reproducible pins: `requirements.lock.txt` (local), capture Colab's with `pip freeze`.

## Reproduce
| Step | Command | Where | Principle |
| --- | --- | --- | --- |
| Data prep | `python -m src.data_prep` | Colab | GROUND-G/N/R/U |
| Split | `python -m src.dataset` | either | GROUND-O |
| Baseline | `python -m src.baselines --split val` | Colab | FORGE-R |
| Train | `python -m src.train` | Colab | FORGE-F/G/E/O |
| Evaluate | `python -m src.evaluate` | Colab | HONEST (all) |
| Demo | `python app/app.py` | Colab | SPEED |
| All | `python scripts/run_pipeline.py` | Colab | reproducibility |

## Notes
- Secrets via `.env` (gitignored); never committed (SAFE-S).
- Test set used once, in evaluate (HONEST-H). Dev uses val.
- Library APIs (trl/peft) pinned in the lockfile; a kwarg error on Colab is usually a version rename.