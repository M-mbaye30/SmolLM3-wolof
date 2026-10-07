#!/usr/bin/env python3
"""
push_to_hub.py
--------------
Push the fine-tuned SmolLM3-3B Wolof SFT model and tokenizer to
Hugging Face Hub, with an auto-generated model card.

Usage:
    # Full push (model weights + tokenizer + model card):
    python3 scripts/push_to_hub.py \
        --model-dir /mnt/.../runs_sft/smollm3-wolof-sft-v1/model \
        --repo-id mbaye930/smollm3-wolof-sft-v1

    # Full push with training metrics in the model card:
    python3 scripts/push_to_hub.py \
        --model-dir /mnt/.../runs_sft/smollm3-wolof-sft-v1/model \
        --repo-id mbaye930/smollm3-wolof-sft-v1 \
        --journal /mnt/.../runs_sft/smollm3-wolof-sft-v1/journal.json

    # Update ONLY the model card on an existing repo (no weight re-upload):
    python3 scripts/push_to_hub.py \
        --repo-id mbaye930/smollm3-wolof-sft-v1 \
        --update-card-only

    # Update model card with journal metrics:
    python3 scripts/push_to_hub.py \
        --repo-id mbaye930/smollm3-wolof-sft-v1 \
        --journal /mnt/.../runs_sft/smollm3-wolof-sft-v1/journal.json \
        --update-card-only
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from textwrap import dedent

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Model Card Generation
# ────────────────────────────────────────────────────────────────────────────

MODEL_CARD_TEMPLATE = dedent("""\
---
language:
- wo
- fr
- en
license: apache-2.0
base_model: HuggingFaceTB/SmolLM3-3B
tags:
- wolof
- sft
- instruction-tuning
- african-languages
- low-resource
- chatml
datasets:
- galsenai/wolof_sft
pipeline_tag: text-generation
library_name: transformers
---

# {model_name}

**SmolLM3-3B** fine-tuned on a curated Wolof instruction dataset via
**Supervised Fine-Tuning (SFT)** with completion-only loss masking.

## Model Description

| Property | Value |
|---|---|
| **Base model** | `HuggingFaceTB/SmolLM3-3B` (CLM pre-trained, then extended with 4,000 new Wolof tokens) |
| **Fine-tuning method** | Full-parameter SFT (no LoRA/adapter) |
| **Language(s)** | Wolof (wo), French (fr), English (en) |
| **Chat template** | ChatML (`<\|im_start\|>` / `<\|im_end\|>`) |
| **Parameters** | ~3.08 B |
| **Vocabulary** | 132,256 tokens |

## Training Data

The model was fine-tuned on a **cleaned and rebalanced** version of
[`galsenai/wolof_sft`](https://huggingface.co/datasets/galsenai/wolof_sft):

- **395,402 examples** (~121.4 MB / ~30.4M tokens)
- Byte-level cleaning: deduplication, length filtering, source exclusion
- Task rebalancing via byte quotas (not example counts)

| Task | Examples | Signal % |
|---|---|---|
| `tool_use` | 20,779 | 40.5% |
| `translation` | 187,608 | 20.8% |
| `instruction` | 41,014 | 20.7% |
| `classification` | 120,701 | 8.8% |
| `qa` | 2,783 | 6.3% |
| `intent` | 15,012 | 1.5% |
| `ner` | 7,505 | 1.3% |

{metrics_section}

## Training Configuration

{hyperparams_section}

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto",
)

messages = [
    {{"role": "system", "content": "Yaa tudd Galsen AI. Ndaje Wolof laa."}},
    {{"role": "user", "content": "Jox ma benn xibaar ci lu am ci Senegal tey."}},
]

inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
).to(model.device)

outputs = model.generate(inputs, max_new_tokens=256, temperature=0.7, do_sample=True)
print(tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True))
```

## Limitations

- Performance may degrade for domains not well covered in training data
  (e.g., medical, legal Wolof).
- The model inherits biases from its base model and training data.
- This is a research model and should not be used in production without
  thorough evaluation.

## Citation

```bibtex
@misc{{galsenai-wolof-sft-2026,
  title   = {{SmolLM3-3B Wolof SFT}},
  author  = {{GalsenAI Community}},
  year    = {{2026}},
  url     = {{https://huggingface.co/{repo_id}}},
}}
```
""")


def _build_metrics_section(journal: dict | None) -> str:
    """Build the metrics section from the training journal."""
    if journal is None:
        return "## Training Metrics\n\n_Metrics will be added after training completes._"

    loss = journal.get("loss", {})
    budget = journal.get("budget", {})
    lines = [
        "## Training Metrics\n",
        "| Metric | Value |",
        "|---|---|",
    ]
    if loss.get("train_initial") is not None:
        lines.append(f"| Train loss (initial) | {loss['train_initial']:.4f} |")
    if loss.get("train_final") is not None:
        lines.append(f"| Train loss (final) | {loss['train_final']:.4f} |")
    if loss.get("val_best") is not None:
        lines.append(f"| Val loss (best) | {loss['val_best']:.4f} |")
    if loss.get("val_final") is not None:
        lines.append(f"| Val loss (final) | {loss['val_final']:.4f} |")
    if budget.get("steps_completed") is not None:
        lines.append(f"| Total steps | {budget['steps_completed']:,} |")

    return "\n".join(lines)


def _build_hyperparams_section(journal: dict | None) -> str:
    """Build the hyperparameters section from the training journal."""
    if journal is None:
        return (
            "| Parameter | Value |\n"
            "|---|---|\n"
            "| Epochs | 3 |\n"
            "| Learning rate | 1e-5 |\n"
            "| Batch size | 32 |\n"
            "| Max sequence length | 2048 |\n"
            "| Scheduler | cosine |\n"
            "| Completion-only loss | Yes |\n"
            "| Packing | No |\n"
            "| Optimizer | AdamW |\n"
            "| GPU | NVIDIA H200 |"
        )

    hp = journal.get("hyperparameters", {})
    gpu = journal.get("gpu", "NVIDIA H200")
    return (
        "| Parameter | Value |\n"
        "|---|---|\n"
        f"| Epochs | {hp.get('epochs', 3)} |\n"
        f"| Learning rate | {hp.get('learning_rate', 1e-5)} |\n"
        f"| Batch size | {hp.get('micro_batch_size', 32)} × {hp.get('gradient_accumulation_steps', 1)} |\n"
        f"| Max sequence length | {hp.get('max_seq_length', 2048)} |\n"
        f"| Scheduler | {hp.get('scheduler', 'cosine')} |\n"
        f"| Completion-only loss | {'Yes' if hp.get('assistant_only_loss', True) else 'No'} |\n"
        f"| Packing | {'Yes' if hp.get('packing', False) else 'No'} |\n"
        f"| Optimizer | adamw_torch |\n"
        f"| GPU | {gpu} |"
    )


def generate_model_card(repo_id: str, journal: dict | None = None) -> str:
    """Generate a Hugging Face model card from training journal."""
    model_name = repo_id.split("/")[-1]
    return MODEL_CARD_TEMPLATE.format(
        model_name=model_name,
        repo_id=repo_id,
        metrics_section=_build_metrics_section(journal),
        hyperparams_section=_build_hyperparams_section(journal),
    )


# ────────────────────────────────────────────────────────────────────────────
# Push Logic
# ────────────────────────────────────────────────────────────────────────────

def _load_journal(journal_path: str | None) -> dict | None:
    """Load training journal from disk if available."""
    if not journal_path:
        return None
    jp = Path(journal_path)
    if jp.exists():
        with open(jp, encoding="utf-8") as f:
            journal = json.load(f)
        log.info(f"Loaded training journal: {jp}")
        return journal
    log.warning(f"Journal file not found: {jp} — proceeding without metrics.")
    return None


def update_card_only(repo_id: str, journal_path: str | None = None):
    """Update only the model card (and journal) on an existing HF repo.

    This does NOT re-upload model weights — useful when the model is already
    on the Hub and you just want to enrich the README with training metrics.
    """
    journal = _load_journal(journal_path)

    model_card_content = generate_model_card(repo_id, journal)

    api = HfApi()

    # Upload model card
    log.info(f"Uploading model card to: https://huggingface.co/{repo_id}")
    api.upload_file(
        path_or_fileobj=model_card_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    log.info("  Uploaded README.md")

    # Upload journal if available
    if journal:
        api.upload_file(
            path_or_fileobj=json.dumps(journal, ensure_ascii=False, indent=2).encode("utf-8"),
            path_in_repo="journal.json",
            repo_id=repo_id,
            repo_type="model",
        )
        log.info("  Uploaded journal.json")

    log.info(f"\n[ok] Model card updated: https://huggingface.co/{repo_id}")


def push_model(model_dir: str, repo_id: str, journal_path: str | None = None):
    """Load model + tokenizer from disk and push to Hugging Face Hub."""
    model_path = Path(model_dir)
    if not model_path.exists():
        log.error(f"Model directory does not exist: {model_path}")
        sys.exit(1)

    journal = _load_journal(journal_path)

    log.info(f"Loading model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    log.info(f"  Parameters: {model.num_parameters():,}")
    log.info(f"  Vocabulary: {len(tokenizer):,}")

    # Generate and write model card
    model_card_content = generate_model_card(repo_id, journal)
    readme_path = model_path / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(model_card_content)
    log.info(f"  Generated model card: {readme_path}")

    # Push to Hub
    log.info(f"\nPushing to: https://huggingface.co/{repo_id}")
    model.push_to_hub(repo_id, safe_serialization=True)
    tokenizer.push_to_hub(repo_id)

    # Upload the model card explicitly (in case push_to_hub overwrites it)
    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(readme_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )

    # Upload journal if available
    if journal:
        journal_dest = model_path / "journal.json"
        if journal_path and Path(journal_path) != journal_dest:
            import shutil
            shutil.copy2(journal_path, journal_dest)
        api.upload_file(
            path_or_fileobj=str(journal_dest),
            path_in_repo="journal.json",
            repo_id=repo_id,
            repo_type="model",
        )
        log.info("  Uploaded journal.json")

    log.info(f"\n[ok] Model published: https://huggingface.co/{repo_id}")
    log.info("     To transfer to Galsenaicommunity, go to Settings → Transfer.")


def main():
    parser = argparse.ArgumentParser(
        description="Push fine-tuned SmolLM3-3B Wolof model to Hugging Face Hub."
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Path to the final model directory (e.g. runs_sft/.../model). "
             "Not required when using --update-card-only.",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face repo (e.g. mbaye930/smollm3-wolof-sft-v1).",
    )
    parser.add_argument(
        "--journal",
        default=None,
        help="Path to journal.json produced by train_sft.py (optional, enriches model card).",
    )
    parser.add_argument(
        "--update-card-only",
        action="store_true",
        help="Only update the model card (README.md) on the existing repo. "
             "Does NOT re-upload model weights.",
    )
    args = parser.parse_args()

    if args.update_card_only:
        update_card_only(args.repo_id, args.journal)
    else:
        if not args.model_dir:
            parser.error("--model-dir is required when not using --update-card-only.")
        push_model(args.model_dir, args.repo_id, args.journal)


if __name__ == "__main__":
    main()
