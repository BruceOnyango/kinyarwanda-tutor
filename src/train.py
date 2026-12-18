"""Fine-tune the base model into the Kinyarwanda tutor with QLoRA (plain Trainer + peft).

Uses transformers.Trainer + peft directly (NOT trl): trl jumped to a 1.x API, but the
Trainer/peft API is stable. TrainingArguments kwargs are filtered to those the installed
transformers version supports (transformers 5.x dropped some, e.g. warmup_ratio).
bitsandbytes 4-bit works on this runtime.

Principles: FORGE-F (seed), FORGE-G (eval + early stop, never test), FORGE-E (config),
            FORGE-O (run log), SAFE-E (safe load), SPEED (4-bit + grad checkpointing).
Note: T4 uses fp16 (no bf16). Run on Colab:  python -m src.train
"""

from __future__ import annotations
import inspect
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from src.config import load_config
from src.seeding import set_seed
from src.model import SYSTEM_PROMPT
from src.tracking import log_run


def main(cfg: dict) -> None:
    set_seed(cfg["seed"])
    t, p, m = cfg["train"], cfg["paths"], cfg["model"]

    # --- tokenizer ---
    tok = AutoTokenizer.from_pretrained(m["base"], token=cfg.get("hf_token"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # --- data: apply chat template -> tokenise ---
    data = load_dataset(
        "json",
        data_files={
            "train": f"{p['processed_dir']}/train.jsonl",
            "validation": f"{p['processed_dir']}/val.jsonl",
        },
    )

    def tokenize(ex):
        text = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}] + ex["messages"],
            tokenize=False,
        )
        return tok(text, truncation=True, max_length=t["max_seq_len"])

    data = data.map(tokenize, remove_columns=data["train"].column_names)

    # --- model: 4-bit QLoRA where a GPU is present (SPEED), fp16 for T4 ---
    use_4bit = m.get("load_in_4bit", True) and torch.cuda.is_available()
    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        if use_4bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        m["base"],
        quantization_config=quant,
        torch_dtype=torch.float16,
        device_map="auto",
        use_safetensors=True,
        trust_remote_code=False,
        token=cfg.get("hf_token"),
    )
    model.config.use_cache = False  # required with gradient checkpointing
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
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
        ),
    )
    model.print_trainable_parameters()

    # --- training args, filtered to what this transformers version accepts ---
    desired = dict(
        output_dir=p["model_out"],
        seed=cfg["seed"],
        num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        learning_rate=t["lr"],
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        report_to="none",
    )

    supported = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = [k for k in desired if k not in supported]
    if dropped:
        print(
            f"[train] TrainingArguments not supporting {dropped} on this version - skipping them"
        )
    args = TrainingArguments(**{k: v for k, v in desired.items() if k in supported})

    # --- train (FORGE-G: eval each epoch + early stop; eval_dataset is val, never test) ---
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tok, mlm=False),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=t["early_stopping_patience"])
        ],
    )

    trainer.train()
    trainer.save_model(p["model_out"])  # saves LoRA adapters
    tok.save_pretrained(p["model_out"])

    log_run(
        cfg,
        {
            "best_eval_loss": trainer.state.best_metric,
            "last_log": (
                trainer.state.log_history[-1] if trainer.state.log_history else {}
            ),
        },
        note="lora finetune (plain Trainer)",
    )  # FORGE-O
    print(f"[done] saved adapters + tokenizer -> {p['model_out']}")


if __name__ == "__main__":
    main(load_config())
