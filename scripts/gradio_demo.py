#!/usr/bin/env python3
"""
gradio_demo.py
--------------
Interactive Gradio chat interface for the SmolLM3-3B Wolof SFT model.

Can run locally (loading weights from disk) or as a Hugging Face Space
(loading from HF Hub).

Usage (local):
    python3 scripts/gradio_demo.py \
        --model-dir /mnt/.../runs_sft/smollm3-wolof-sft-v1/model

Usage (from HF Hub):
    python3 scripts/gradio_demo.py \
        --repo-id mbaye930/smollm3-wolof-sft-v1

Usage (Hugging Face Space — set HF_MODEL_ID env var):
    HF_MODEL_ID=mbaye930/smollm3-wolof-sft-v1 python3 gradio_demo.py
"""

import argparse
import os
import logging
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────────────
# Model Loading
# ────────────────────────────────────────────────────────────────────────────

def load_model(source: str):
    """Load model and tokenizer from a local directory or HF Hub repo ID."""
    log.info(f"Loading model from: {source}")

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    log.info(f"  Parameters : {model.num_parameters():,}")
    log.info(f"  Vocabulary : {len(tokenizer):,}")
    log.info(f"  Device     : {model.device}")
    return model, tokenizer


# ────────────────────────────────────────────────────────────────────────────
# Chat Logic (streaming)
# ────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Yaa tudd GalsenSML, benn jëfandikukaay bu am xam-xam bu bari ci àdduna, te mana wax wolof bu wer ak yaneeni làkk niki Français ak English."
    "Tontul ci làkk bi jëfandikukat bi wax."
)

WOLOF_EXAMPLES = [
    ["Jox ma benn xibaar ci lu am ci Senegal tey."],
    ["Bind ma benn tànk ci mbind Python bu def 'Hello, World!'."],
    ["Naka la ëttub Teranga di sénye Senegal ?"],
    ["Defal ma benn résumé ci kàttan googigul ci biir jullit."],
]


def clean_content(val):
    """Ensure content is a clean string (handles str, dict with 'text', list of blocks)."""
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get("text", str(val))
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text", str(item)))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(val) if val is not None else ""


def build_chat_fn(model, tokenizer):
    """Return a Gradio-compatible streaming chat function."""

    def chat_fn(message, history, system_prompt, max_tokens, temperature, top_p):
        """Generate a streaming response from the model."""
        messages = []

        # System prompt
        sys_text = clean_content(system_prompt).strip() if system_prompt else SYSTEM_PROMPT
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

        # Process history (supports both dict and tuple formats)
        for entry in history:
            if isinstance(entry, dict):
                role = entry.get("role", "user")
                c = clean_content(entry.get("content", ""))
                if c:
                    messages.append({"role": role, "content": c})
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                u, b = entry
                u_str = clean_content(u)
                b_str = clean_content(b)
                if u_str:
                    messages.append({"role": "user", "content": u_str})
                if b_str:
                    messages.append({"role": "assistant", "content": b_str})

        # Current user message
        user_msg = clean_content(message)
        if user_msg:
            messages.append({"role": "user", "content": user_msg})

        # tokenize=False then tokenizer(): robust across transformers versions,
        # and provides attention_mask that generate() expects.
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(text, return_tensors="pt").to(model.device)

        # Streaming via TextIteratorStreamer
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        generation_kwargs = dict(
            **enc,
            max_new_tokens=int(max_tokens),
            do_sample=temperature > 0,
            temperature=float(temperature) if temperature > 0 else 1.0,
            top_p=float(top_p),
            streamer=streamer,
            repetition_penalty=1.1,
            # The model was trained to terminate with <|im_end|>
            eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            pad_token_id=tokenizer.pad_token_id,
        )

        Thread(target=model.generate, kwargs=generation_kwargs).start()

        # Yield tokens one by one for streaming effect
        partial = ""
        for new_text in streamer:
            partial += new_text
            yield partial

    return chat_fn


# ────────────────────────────────────────────────────────────────────────────
# Gradio Interface
# ────────────────────────────────────────────────────────────────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif !important; }

.gradio-container {
    max-width: 850px !important;
    margin: 0 auto !important;
}

footer { display: none !important; }

.title-text {
    text-align: center;
    background: linear-gradient(135deg, #00A86B 0%, #0D7377 50%, #14274E 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 700;
    font-size: 2rem;
    margin-bottom: 0.25rem;
}

.subtitle-text {
    text-align: center;
    color: #6b7280;
    font-size: 0.95rem;
    margin-bottom: 1rem;
}
"""

HEADER_HTML = """
<div>
    <p class="title-text">GalsenSMOL - Chat</p>
    <p class="subtitle-text">
        SmolLM3-3B fine-tuned for Wolof instruction following &nbsp;·&nbsp;
        <em>Wolof · Français · English</em>
    </p>
</div>
"""


def build_interface(model, tokenizer, model_source: str):
    """Build and return the Gradio Blocks interface."""
    chat_fn = build_chat_fn(model, tokenizer)

    with gr.Blocks(title="Galsen AI — Wolof Chat", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.HTML(HEADER_HTML)

        with gr.Accordion("Settings", open=False):
            system_prompt = gr.Textbox(
                value=SYSTEM_PROMPT,
                label="System prompt",
                lines=2,
                placeholder="Custom system instruction...",
            )
            with gr.Row():
                max_tokens = gr.Slider(
                    minimum=32, maximum=1024, value=256, step=32,
                    label="Max tokens",
                )
                temperature = gr.Slider(
                    minimum=0.0, maximum=1.5, value=0.7, step=0.05,
                    label="Temperature",
                )
                top_p = gr.Slider(
                    minimum=0.1, maximum=1.0, value=0.9, step=0.05,
                    label="Top-p",
                )

        gr.ChatInterface(
            fn=chat_fn,
            additional_inputs=[system_prompt, max_tokens, temperature, top_p],
            examples=WOLOF_EXAMPLES,
            cache_examples=False,
        )

        gr.Markdown(
            f"<center style='color:#9ca3af; font-size:0.8rem;'>"
            f"Model: <code>{model_source}</code> · "
            f"Params: {model.num_parameters()/1e9:.2f}B · "
            f"Vocab: {len(tokenizer):,}"
            f"</center>"
        )

    return demo


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Launch Gradio chat demo for SmolLM3-3B Wolof SFT."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--model-dir",
        default=None,
        help="Local path to the model directory.",
    )
    group.add_argument(
        "--repo-id",
        default=None,
        help="Hugging Face Hub repo ID (e.g. mbaye930/smollm3-wolof-sft-v1).",
    )
    parser.add_argument(
        "--port", type=int, default=7860,
        help="Port to serve the Gradio app on.",
    )
    parser.add_argument(
        "--share", action="store_true",
        help="Create a public Gradio link.",
    )
    args = parser.parse_args()

    # Resolve model source (CLI > env var > error)
    model_source = args.model_dir or args.repo_id or os.environ.get("HF_MODEL_ID")
    if not model_source:
        parser.error(
            "Provide --model-dir, --repo-id, or set HF_MODEL_ID env variable."
        )

    model, tokenizer = load_model(model_source)
    demo = build_interface(model, tokenizer, model_source)

    log.info(f"\nLaunching Gradio on port {args.port}...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
