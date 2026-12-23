# Kinyarwanda Curriculum-Aligned Tutoring Assistant

Fine-tunes Qwen2.5 into a **Kinyarwanda tutor** whose explanations are **localised to Rwanda**
and **aligned to the REB Competence-Based Curriculum** - a content/curriculum-fit gap identified
with the Rwanda Education Board. Built against four principle sets: **GROUND** (data), **FORGE**
(training), **HONEST** (evaluation), **SAFE** (security), with SOLID structure and low-latency inference.

> **Docs:** model card [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · datasheet [`docs/DATASHEET.md`](docs/DATASHEET.md).
> Results and the honest findings are in [Evaluation](#evaluation) and [Limitations](#limitations-honest-findings) below.

## Result (summary)
Fine-tuning improves surface fidelity (**chrF++**) over the base model, and the model reliably
localises the curriculum's **language, register and structure**. **Faithful, context-grounded
tutoring remains the open problem** - surface metrics reward localised phrasing even when the
answer is wrong (see [Limitations](#limitations-honest-findings)).

### Evaluation
On the held-out REB test set (**n = 40**: 39 REB continuations + 1 WhatsApp probe), with nucleus
decoding, fine-tuning improves chrF++ with **non-overlapping 95% CIs**:

| System | chrF++ | 95% CI |
| --- | --- | --- |
| constant baseline | 2.84 | [2.74, 2.97] |
| zero-shot base (Qwen2.5-1.5B) | 14.87 | [13.35, 16.32] |
| fine-tuned (QLoRA) | 24.65 | [23.79, 25.52] |

The gain (~10 chrF++ points) is statistically meaningful: the base upper CI (16.32) sits well below
the fine-tuned lower CI (23.79). **These figures are reproducible from this repo** - `python -m
src.evaluate` (after data prep + split) regenerates both [`results/eval_results.json`](results/eval_results.json)
and [`results/eval_chart.png`](results/eval_chart.png) from the committed adapter and the seeded
test split. Evaluation uses a single seed (42) with bootstrap 95% CIs over the 40 items; because
decoding is nucleus sampling, the base number varies by about a point run to run. See
[Limitations](#limitations-honest-findings) for why these surface gains overstate real tutoring quality.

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
- `results/` - per-run logs (git commit + config + metrics) and the eval artifact (FORGE-O)
- `model/` - trained QLoRA adapter + tokenizer (also mirrored on Kaggle; see note below)

## Setup
Laptop (edit + data): `pip install -e ".[dev]"`
Colab/Kaggle (train/eval/demo): `pip install -e ".[cloud,app]"`
Reproducible pins: `requirements.lock.txt` (local), capture the cloud env's with `pip freeze`.

## Reproduce
| Step | Command | Where | Principle |
| --- | --- | --- | --- |
| Data prep | `python -m src.data_prep` | cloud | GROUND-G/N/R/U |
| Split | `python -m src.dataset` | either | GROUND-O |
| Baseline | `python -m src.baselines --split val` | cloud | FORGE-R |
| Train | `python -m src.train` | cloud | FORGE-F/G/E/O |
| Evaluate | `python -m src.evaluate` | cloud | HONEST (all) |
| Demo | `python app/app.py` | cloud | SPEED |
| All | `python scripts/run_pipeline.py` | cloud | reproducibility |

## Load the trained model (no retraining)
The fine-tuned QLoRA adapter is published as the Kaggle Dataset
`brucejob/kinyarwanda-tutor-model` (adapter + tokenizer) and is also committed under `model/`.
Point `paths.model_out` at it (or copy it into the working dir), then:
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
| WhatsApp tutoring conversation | Primary (in-domain) | 1 conversation (~12 lines) | Collected directly |
| African-UltraChat (Kinyarwanda) | Secondary (fluency) | 4,900 | `masakhane/african-ultrachat` |
| Aya Collection (Kinyarwanda) | Secondary (instruction) | 2,000 | `CohereForAI/aya_collection_language_split` |
| REB P5 Kinyarwanda textbook | Localisation | 264 passages | elearning.reb.rw |

**On the committed splits:** the in-domain supervision is genuinely small - a single real tutoring
dialogue - so the localisation signal rests mainly on the 264 REB passages. The processed splits
checked into `data/processed/` (`train.jsonl`, `val.jsonl`) are **empty placeholders**; the full
splits are produced by the pipeline at run time, and REB-derived text is gitignored (see Licensing).

## Limitations (honest findings)
- **Evaluation is single-seed with sampling variance.** The committed run (n=40) uses one seed
  (42) and nucleus decoding, so the base chrF++ moves ~1 point run to run; CIs are bootstrapped
  over the 40 test items, not averaged over multiple decoding seeds.
- **Surface metrics overstate quality.** chrF++ rewards localised register and phrasing; on hard
  items the model produces *fluent but unfaithful* Kinyarwanda. The worst-case example in
  `results/eval_results.json` is incoherent despite a non-trivial chrF++ score.
- **In-domain data is one conversation.** With a single 12-line tutoring dialogue, the project is
  best read as a well-engineered *scaffold* that localises language and register - not as a
  working tutor.
- **Grounded tutoring is the open problem.** Follow-up experiments (BM25 retrieval + grounded
  generation in `src/rag.py`, and scaling the base model from 1.5B upward) produced only
  *partial* extraction: the model answers correctly when the exact answer span is in the retrieved
  passage, but not otherwise. Scaling the base model and adding more paraphrase-style examples did
  **not** fix this. The binding constraints are **task/data design** - extractive-aligned
  supervised data (answers as spans copied from the passage, guaranteed present), better
  retrieval/chunking, and **Kinyarwanda-specific continued pretraining** - rather than model size
  within the range tested. This is the concrete future work.

## Licensing & data provenance
- **REB curriculum content** (pupil's book / teacher's guides) is the **property of the Government
  of Rwanda (Rwanda Basic Education Board)**. It is used as cited research material, credited to REB,
  and **not redistributed** - `data/raw/reb/` is gitignored. Obtain it directly from REB.
- Secondary datasets are used under their respective Hugging Face Hub licences.
- Project code: MIT.

## Notes
- Secrets via `.env` (gitignored); never committed (SAFE-S).
- Test set used once, in evaluate (HONEST-H). Dev uses val.
- Library APIs (trl/peft) pinned in the lockfile; a kwarg error on the cloud env is usually a version rename.
- **Repo hygiene:** the adapter (~71 MB) and tokenizer (~11 MB) are committed directly to git for
  convenience and are mirrored on Kaggle; Git LFS or a GitHub Release would be a cleaner home for
  the weights.