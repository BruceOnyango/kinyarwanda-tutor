# Kinyarwanda Curriculum-Aligned Tutoring Assistant

Fine-tunes Qwen2.5 into a **Kinyarwanda tutor** whose explanations are **localised to Rwanda**
and **aligned to the REB Competence-Based Curriculum** - a content/curriculum-fit gap identified
with the Rwanda Education Board. Built against four principle sets: **GROUND** (data), **FORGE**
(training), **HONEST** (evaluation), **SAFE** (security), with SOLID structure and low-latency inference.

> **Full write-up:** [`CONCEPT_PAPER.md`](CONCEPT_PAPER.md) · **Results & limitations:** [`RESULTS.md`](RESULTS.md)

## Result (headline)
Fine-tuning improves **chrF++ from 15.7 (base) to 24.7 (fine-tuned)** on a held-out REB test
(non-overlapping 95% CIs; gain consistent across subjects). The model reliably localises the
curriculum's **language, register and structure**; faithful, context-grounded tutoring remains
the open problem (see `RESULTS.md` §3-5 for the honest findings, including why surface metrics
overstate quality).

## Structure
- `config/config.yaml` - all hyperparameters/paths (FORGE-E)
- `src/config.py`, `src/seeding.py` - config + reproducible seeds (FORGE-E/F, SAFE-S)
- `src/data_prep.py`, `src/dataset.py` - curate + orthogonal splits + leakage check (GROUND)
- `src/reb_corpus.py` - clean REB text; prompt->continuation transform for localisation (GROUND)
- `src/model.py` - safe model load + generation (SAFE-E, SPEED)
- `src/baselines.py` - constant + zero-shot baselines to beat (FORGE-R)
- `src/train.py`, `src/tracking.py` - QLoRA + run accountability (FORGE)
- `src/evaluate.py`, `src/localization.py` - chrF++, localisation, CIs, slices, errors (HONEST)
- `src/rag.py` - BM25 retrieval + grounded generation (HONEST; context-grounding extension)
- `app/app.py` - streaming base-vs-fine-tuned demo (SPEED)
- `docs/DATASHEET.md`, `docs/MODEL_CARD.md` - GROUND-D, HONEST-T
- `CONCEPT_PAPER.md`, `RESULTS.md` - concept paper + results/limitations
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

## Load the trained model (no retraining)
The fine-tuned QLoRA adapter is published as the Kaggle Dataset
`brucejob/kinyarwanda-tutor-model` (adapter + tokenizer). Point `paths.model_out` at it (or copy
it into the working dir), then:
```python
from src.config import load_config
from src.model import load_tokenizer, load_finetuned_model, generate
cfg = load_config()
tok = load_tokenizer(cfg)
model = load_finetuned_model(cfg)
print(generate(model, tok, "Komeza umwandiko ukurikira: ...", cfg))
```

## Data sources
| Source | Role | Count | Origin |
| --- | --- | --- | --- |
| WhatsApp tutoring conversation | Primary (in-domain) | 1 | Collected directly |
| African-UltraChat (Kinyarwanda) | Secondary (fluency) | 4,900 | `masakhane/african-ultrachat` |
| Aya Collection (Kinyarwanda) | Secondary (instruction) | 2,000 | `CohereForAI/aya_collection_language_split` |
| REB P5 Kinyarwanda textbook | Localisation | 264 passages | elearning.reb.rw |

## Licensing & data provenance
- **REB curriculum content** (pupil's book / teacher's guides) is the **property of the Government
  of Rwanda (Rwanda Basic Education Board)**. It is used as cited research material, credited to REB,
  and **not redistributed** - `data/raw/reb/` is gitignored. Obtain it directly from REB.
- Secondary datasets are used under their respective Hugging Face Hub licences.
- Project code:  MIT.

## Notes
- Secrets via `.env` (gitignored); never committed (SAFE-S).
- Test set used once, in evaluate (HONEST-H). Dev uses val.
- Library APIs (trl/peft) pinned in the lockfile; a kwarg error on Colab is usually a version rename.

