# Datasheet — Kinyarwanda Tutor Training Corpus

Following the "Datasheets for Datasets" framework (Gebru et al., 2021).

## Motivation

- **Purpose:** to fine-tune a small instruct model to generate Kinyarwanda text aligned to
  Rwanda's REB Competence-Based Curriculum, for the NLP Mini Project 2026.
- **Created by:** Lucy Njoroge, Emmanuel Anasi, Bruce Onyango. Supervisor: Dr. Joseph Orero.

## Composition

The corpus mixes one primary in-domain source, two secondary general-fluency sources, and one
localisation source.

| Source | Role | Count | Type |
|---|---|---|---|
| WhatsApp tutoring conversation | Primary (in-domain) | 1 conversation | Real tutoring dialogue |
| `masakhane/african-ultrachat` (Kinyarwanda) | Secondary | 4,900 conversations | General instruction |
| `CohereForAI/aya_collection_language_split` (Kinyarwanda) | Secondary | 2,000 conversations | General instruction |
| REB P5 Kinyarwanda textbook | Localisation | 264 passages | Curriculum text (prompt→continuation) |

- **Instances:** chat-formatted records (system/user/assistant).
- **Splits:** train 7,577 · val 200 · test 40 (39 REB continuations + 1 primary probe);
  REB records oversampled ×4 in training only.
- **Labels:** target continuations (for REB) / assistant turns (for instruction data).
- **Known gaps:** primary in-domain data is extremely scarce (one conversation); localised
  data is a single P5 book.

## Collection process

- **REB:** obtained as rendered text from the REB e-learning platform (elearning.reb.rw);
  direct PDF download is blocked by platform login, so page text was used.
- **Secondary datasets:** downloaded from the Hugging Face Hub.
- **Primary:** a single real WhatsApp tutoring conversation, collected directly with consent.
- **Timeframe:** 2026.

## Preprocessing / cleaning / labelling

- REB text cleaned of platform boilerplate and junk lines (`src/reb_corpus.py`).
- Passages chunked (~120 words training / ~70 words retrieval) and transformed
  prompt→continuation (opening quarter → remainder).
- Records normalised to a chat schema with a Kinyarwanda tutor system prompt.
- Near-duplicate removal via first-turn hashing; deterministic seeded splits with an
  explicit no-leakage assertion.
- **No fabricated/synthetic Kinyarwanda gold answers were created** (academic-integrity
  decision).

## Uses

- **Current use:** fine-tuning and evaluation for this project.
- **Out-of-scope / discouraged uses:** redistribution of raw REB content; training a deployed
  tutor without human validation; treating model outputs as verified curriculum answers.

## Distribution

- **Code and processed pipeline:** public GitHub repository.
- **Raw REB text:** **not redistributed.** REB curriculum content is the property of the
  Government of Rwanda (Rwanda Basic Education Board); it is used as cited research material,
  credited to REB, and `data/raw/reb/` is gitignored. Obtain it directly from REB.
- **Secondary datasets:** available from the Hugging Face Hub under their own licences.

## Maintenance

- Maintained by the project authors for the duration of the course. Issues/contributions via
  the GitHub repository.

## Ethical and legal considerations

- **Content ownership:** REB materials belong to the Government of Rwanda; attribution is
  given and raw content is kept local.
- **Consent:** the single primary conversation was collected with consent and contains no
  additional personal identifiers in the processed data.
- **Risk:** outputs are not verified for correctness; misuse as a real tutor could propagate
  incorrect content.
