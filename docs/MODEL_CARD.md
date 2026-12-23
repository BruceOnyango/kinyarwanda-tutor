# Model Card — Kinyarwanda Curriculum-Aligned Tutor (QLoRA adapter)

## Model details

- **Developed by:** Lucy Njoroge, Emmanuel Anasi, Bruce Onyango. Supervisor: Dr. Joseph Orero. NLP Mini
  Project 2026.
- **Model type:** Causal language model (decoder-only) with a LoRA adapter.
- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct`, loaded in 4-bit (QLoRA / NF4).
- **Adapter:** LoRA, rank 16, α 32, dropout 0.05; ~18.5 M trainable parameters (1.18 % of the
  model).
- **Language:** Kinyarwanda (`kin`).
- **Artifact:** Kaggle Dataset `brucejob/kinyarwanda-tutor-model` (adapter + tokenizer).
- **Repository:** https://github.com/BruceOnyango/kinyarwanda-tutor
- **Licence:** adapter released for academic use; base model under its own licence; REB-derived
  behaviour subject to REB content ownership (see Datasheet).

## Intended use

- **Primary intended use:** research demonstration of localising a small instruct model to the
  REB Competence-Based Curriculum; generation of Kinyarwanda text in curriculum register.
- **Intended users:** NLP researchers/students; not an end-user product.
- **Out of scope:** deployment as a live tutor; factual question-answering; any
  safety-critical or assessment use. The model localises *form*, not verified *content*
  (see Limitations).

## Training

- **Method:** QLoRA fine-tuning with Hugging Face `transformers` + `peft` + `bitsandbytes`.
- **Objective:** prompt→continuation on a mixed corpus (general Kinyarwanda instruction data +
  localised REB P5 passages, the latter oversampled ×4 after the held-out split).
- **Hyperparameters:** 3 epochs, effective batch 8, lr 2e-4, max seq len 512, 564 steps
  (~58 min, Kaggle T4). Final train_loss 1.72, eval_loss 1.40.
- **Decoder (reported):** nucleus sampling, temperature 0.7, top-p 0.9, repetition_penalty 1.1,
  no n-gram ban.

## Evaluation

Held-out REB test (n = 40), nucleus decoder, single seed (42):

| System | chrF++ | 95 % CI |
|---|---|---|
| constant | 2.84 | [2.74, 2.97] |
| zero-shot base | 14.87 | [13.35, 16.32] |
| **fine-tuned** | **24.65** | **[23.79, 25.52]** |

Per subject: Kinyarwanda 14.84 → 24.71; math 17.22 → 20.05. Base vs fine-tuned CIs do not
overlap. A lexicon localisation score saturated at 1.0 for both systems and is reported as
uninformative.

## Limitations and ethical considerations

- **Form over meaning.** The model reproduces curriculum register, vocabulary and structure
  but produces generic, frequently off-topic content and occasional repetition loops; it is
  **not** a reliable source of correct answers.
- **Metric caveats.** chrF++ measures surface overlap, not correctness; decoder choice
  materially affects outputs; human evaluation is pending.
- **Small/single-source data.** One P5 book; limited generalisation.
- **Not for deployment.** Using this model to tutor real pupils could propagate incoherent or
  incorrect content. Human oversight is required.
- **Data ownership.** REB curriculum content is the property of the Government of Rwanda; see
  the Datasheet.

## How to cite / contact

See `CONCEPT_PAPER.md`. Issues via the GitHub repository.
