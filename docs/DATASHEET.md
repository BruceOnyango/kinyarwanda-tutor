# Datasheet — Kinyarwanda CBC Tutoring Dataset

## Sources
| Source | Type | Role | License / basis |
| --- | --- | --- | --- |
| masakhane/african-ultrachat (Kinyarwanda) | Secondary | Main training signal | See HF dataset card |
| Collected WhatsApp tutoring dialogues | Primary | In-domain test + demo (+ small train slice) | Consent-based; no PII retained |
| REB CBC syllabi (elearning.reb.rw) | Reference | Subjects/grades/topics for tagging | © REB, used with attribution |

## Schema
`{conversation_id, source, subject, grade, topic, messages:[{role, content}]}` — role `user`=learner, `assistant`=tutor.

## Collection (primary)
Role-play from a scenario prompt (subject+grade+topic) over WhatsApp text; names/numbers scrubbed.

## Preparation (reproducible)
`data/raw/*` → `python -m src.data_prep` → `data/processed/dataset.jsonl` → `python -m src.dataset` → train/val/test.
Deterministic (seed in config). Raw is never modified.

## Splits & leakage
Disjoint at conversation level; dedup + cross-split assertion in `src/dataset.py` (GROUND-O). Test carved once (HONEST-H).

## Known limitations / bias
Primary set small (eval-focused); african-ultrachat is general-domain; tagging is keyword-based (recall-limited). Expand lexicon + collect more primary data.