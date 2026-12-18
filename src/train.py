"""Fine-tune the base model into the Kinyarwanda tutor with QLoRA.

Principles:
  FORGE-F  seeded (reproducible)                FORGE-G  eval each epoch + early stopping
  FORGE-E  all hyperparameters from config      FORGE-O  logs the run via src.tracking
  SAFE-E   safetensors + no remote code         SPEED    4-bit + gradient checkpointing
Run on Colab:  pip install -e ".[cloud]"  then  python -m src.train
"""

from __future__ import annotations
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from src.config import load_config
from src.seeding import set_seed
from src.model import SYSTEM_PROMPT
from src.tracking import log_run


def _format(tok, ex):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + ex["messages"]
    return {"text": tok.apply_chat_template(msgs, tokenize=False)}


def main(cfg: dict) -> None:
    set_seed(cfg["seed"])
    t, p, m = cfg["train"], cfg["paths"], cfg["model"]

    tok = AutoTokenizer.from_pretrained(m["base"], token=cfg.get("hf_token"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    data = load_dataset(
        "json",
        data_files={
            "train": f"{p['processed_dir']}/train.jsonl",
            "validation": f"{p['processed_dir']}/val.jsonl",
        },
    )
    data = data.map(lambda ex: _format(tok, ex))

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        m["base"],
        quantization_config=bnb,
        device_map="auto",
        use_safetensors=True,
        trust_remote_code=False,
        token=cfg.get("hf_token"),
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_cfg = LoraConfig(
        r=t["lora_r"],
        lora_alpha=t["lora_alpha"],
        lora_dropout=t["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    args = SFTConfig(
        output_dir=p["model_out"],
        seed=cfg["seed"],
        num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        learning_rate=t["lr"],
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        max_seq_length=t["max_seq_len"],
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        peft_config=peft_cfg,
        train_dataset=data["train"],
        eval_dataset=data["validation"],  # FORGE-G: never test
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=t["early_stopping_patience"])
        ],
    )

    trainer.train()
    trainer.save_model(p["model_out"])
    tok.save_pretrained(p["model_out"])

    best = trainer.state.best_metric
    last = trainer.state.log_history[-1] if trainer.state.log_history else {}
    log_run(
        cfg, {"best_eval_loss": best, "last_log": last}, note="qlora finetune"
    )  # FORGE-O
    print(f"[done] saved LoRA adapters + tokenizer -> {p['model_out']}")


if __name__ == "__main__":
    main(load_config())
