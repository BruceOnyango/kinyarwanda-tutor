"""Load and run the base / fine-tuned model.

Principles:
  SAFE-E  safe loading: safetensors only, no remote code, HF token from env
  SPEED   4-bit quantisation + KV-cache + bounded max_new_tokens = low latency
  FORGE-E model name and flags come from config, never hardcoded
  SOLID   one module owns model I/O; baselines/train/evaluate/app import it
"""

from __future__ import annotations
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# The tutor's behaviour contract: Kinyarwanda, Rwandan examples, CBC, guide step-by-step.
SYSTEM_PROMPT = (
    "Uri umwarimu wita ku banyeshuri bo mu mashuri abanza mu Rwanda. "
    "Sobanura mu Kinyarwanda ukoresheje ingero zo mu Rwanda (amazina, ibiribwa, "
    "ahantu, n'amafaranga y'u Rwanda), uyobora umunyeshuri intambwe ku yindi "
    "ukurikije integanyanyigisho ya REB (CBC). Banza urebe icyo umunyeshuri "
    "asanzwe azi, utange ingero, kandi ntutange igisubizo cyose icyarimwe."
)


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(cfg: dict):
    return AutoTokenizer.from_pretrained(
        cfg["model"]["base"], token=cfg.get("hf_token"), trust_remote_code=False
    )


def _quant_config(cfg: dict):
    # SPEED + memory: 4-bit only makes sense on a GPU.
    if cfg["model"].get("load_in_4bit") and _device() == "cuda":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    return None


def load_base_model(cfg: dict):
    """SAFE-E: safetensors only, no remote code execution, token from env."""
    on_gpu = _device() == "cuda"
    return AutoModelForCausalLM.from_pretrained(
        cfg["model"]["base"],
        quantization_config=_quant_config(cfg),
        torch_dtype=torch.float16 if on_gpu else torch.float32,
        device_map="auto" if on_gpu else None,
        use_safetensors=True,  # never load pickled .bin from an unknown source
        trust_remote_code=False,  # don't execute arbitrary repo code
        token=cfg.get("hf_token"),
    )


def load_finetuned_model(cfg: dict):
    """Base weights + your saved LoRA adapters (produced in Layer 4)."""
    from peft import PeftModel

    return PeftModel.from_pretrained(load_base_model(cfg), cfg["paths"]["model_out"])


def _sanitize(text: str, max_chars: int = 2000) -> str:
    """SAFE-E: validate & sanitise inference input."""
    if not isinstance(text, str):
        raise TypeError("question must be a string")
    return text.replace("\x00", "").strip()[:max_chars]


def generate(model, tokenizer, question: str, cfg: dict) -> str:
    """All decoder knobs come from cfg['inference'] (FORGE-E). Sampling params
    are only passed when do_sample is true; beams only when num_beams > 1."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _sanitize(question)},
    ]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    ic = cfg["inference"]
    gen_kwargs = dict(
        max_new_tokens=ic["max_new_tokens"],
        do_sample=ic.get("do_sample", False),
        use_cache=ic.get("use_cache", True),
        repetition_penalty=ic.get("repetition_penalty", 1.0),
        no_repeat_ngram_size=ic.get("no_repeat_ngram_size", 0),
        pad_token_id=tokenizer.eos_token_id,
    )
    if gen_kwargs["do_sample"]:
        for k in ("temperature", "top_p", "top_k"):
            if k in ic:
                gen_kwargs[k] = ic[k]
    num_beams = ic.get("num_beams", 1)
    if num_beams and num_beams > 1:
        gen_kwargs["num_beams"] = num_beams
        gen_kwargs["early_stopping"] = True

    out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.decode(
        out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()
