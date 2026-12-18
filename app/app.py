"""Gradio demo: base vs fine-tuned Kinyarwanda tutor, side by side (fine-tuned streams).

Principles:
  SPEED  token streaming -> the learner sees the answer form immediately
  SAFE-E input sanitised (src.model._sanitize); no secrets in the app
  SOLID  reuses src.model (the single model-IO owner)
Run on Colab after training:  python app/app.py
"""

from __future__ import annotations
import threading
import gradio as gr
from transformers import TextIteratorStreamer
from src.config import load_config
from src.model import (
    load_finetuned_model,
    load_tokenizer,
    generate,
    SYSTEM_PROMPT,
    _sanitize,
)

cfg = load_config()
tok = load_tokenizer(cfg)
ft = load_finetuned_model(cfg)  # adapters ON = fine-tuned; disable_adapter() = base


def _base_answer(question: str) -> str:
    with ft.disable_adapter():
        return generate(ft, tok, question, cfg)


def _stream_finetuned(question: str):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _sanitize(question)},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(ft.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    threading.Thread(
        target=ft.generate,
        kwargs=dict(
            **inputs,
            max_new_tokens=cfg["inference"]["max_new_tokens"],
            do_sample=cfg["inference"]["do_sample"],
            use_cache=True,
            pad_token_id=tok.eos_token_id,
            streamer=streamer,
        ),
    ).start()
    for piece in streamer:
        yield piece


def compare(question):
    base = _base_answer(question)  # base shown first, fine-tuned streams in beside it
    acc = ""
    for piece in _stream_finetuned(question):
        acc += piece
        yield base, acc


with gr.Blocks(title="Kinyarwanda CBC Tutor") as demo:
    gr.Markdown(
        "# Umwarimu wa Kinyarwanda (CBC)\nAsk a lower-primary concept in Kinyarwanda. "
        "Left = base model, right = fine-tuned (localised + CBC)."
    )
    q = gr.Textbox(
        label="Ikibazo",
        value="Nsobanurira uko bateranya imigabane ifite imibare yo hasi itandukanye.",
    )
    btn = gr.Button("Saba ubufasha / Ask")
    with gr.Row():
        base_out = gr.Textbox(label="Base (generic)")
        ft_out = gr.Textbox(label="Fine-tuned (localised, CBC)")
    btn.click(compare, inputs=q, outputs=[base_out, ft_out])

if __name__ == "__main__":
    demo.launch(share=True)
