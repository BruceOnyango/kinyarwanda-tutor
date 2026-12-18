# Model Card - Kinyarwanda CBC Tutoring Assistant

## Model
Qwen2.5-3B-Instruct fine-tuned with QLoRA on Kinyarwanda tutoring/instruction data.
Intended use: explaining lower-primary (CBC) concepts in localised Kinyarwanda.

## Training data
african-ultrachat (Kinyarwanda) + collected WhatsApp tutoring dialogues. See `docs/DATASHEET.md`.

## Evaluation (fill from eval_results.json)
Held-out test, used once. Side-by-side chrF++ (with 95% bootstrap CI) and localisation:
| System | chrF++ | CI95 | localisation |
| --- | --- | --- | --- |
| constant | … | … | … |
| zero-shot base | … | … | … |
| fine-tuned | … | … | … |

Per-subject chrF++ and worst-case error analysis: see `eval_results.json`. Human eval (Likert + Cohen's kappa): `human_eval.csv`.

## Limitations & where NOT to use
- Not a certified teaching tool; may state incorrect facts - needs teacher oversight.
- Small primary/eval set; general-domain training data; keyword-based CBC tagging.
- Localisation metric is a lexicon proxy, not a full measure of cultural appropriateness.
- Not for high-stakes assessment, grading, or unsupervised use with children.

## Ethics
Public/consented data, PII scrubbed, REB materials attributed. See SAFE principles in README.