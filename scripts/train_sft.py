#!/usr/bin/env python3
"""
train_sft.py
------------
Supervised Fine-Tuning (SFT) script for SmolLM3-3B using HuggingFace TRL (SFTTrainer).
Executes SFT runs driven by a YAML configuration file with prompt loss masking,
stratified validation splitting and per-task evaluation.

Usage:
    python3 scripts/train_sft.py --config configs/wolof_sft_v1.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          EarlyStoppingCallback, TrainerCallback)
from trl import SFTConfig, SFTTrainer

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Chat template
# ────────────────────────────────────────────────────────────────────────────

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ '<|im_start|>system\n' + ((message['content'] or '') | string) + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'user' %}"
    "{{ '<|im_start|>user\n' + ((message['content'] or '') | string) + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% generation %}"
    "{% if message['content'] %}{{ message['content'] | string }}{% endif %}"
    "{% if message['tool_calls'] %}"
    "{% for call in message['tool_calls'] %}"
    "{{ '<tool_call>' + (call | tojson) + '</tool_call>' }}"
    "{% endfor %}"
    "{% endif %}"
    "{{ '<|im_end|>' }}"
    "{% endgeneration %}"
    "{{ '\n' }}"
    "{% elif message['role'] == 'tool' %}"
    "{{ '<|im_start|>tool\n' + ((message['content'] or '') | string) + '<|im_end|>\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)


# ────────────────────────────────────────────────────────────────────────────
# Model & Tokenizer Loading
# ────────────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(cfg):
    """Load model checkpoint and tokenizer, then apply the ChatML chat template."""
    checkpoint_path = cfg["model"]["checkpoint"]
    log.info(f"Loading checkpoint: {checkpoint_path}")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation=cfg["model"].get("attention", "sdpa"),
    )
    model.config.use_cache = False  # Incompatible with gradient checkpointing

    assert model.config.vocab_size == len(tokenizer), (
        f"INCONSISTENCY: Model has {model.config.vocab_size} tokens, "
        f"tokenizer has {len(tokenizer)}. Tokenizer does not match checkpoint."
    )

    log.info(f"  Vocabulary size : {len(tokenizer):,}")
    log.info(f"  Total parameters: {model.num_parameters():,}")
    log.info(f"  Attention impl  : {cfg['model'].get('attention', 'sdpa')}")

    tokenizer.chat_template = CHAT_TEMPLATE
    for tok_str in ("<|im_start|>", "<|im_end|>"):
        assert len(tokenizer.tokenize(tok_str)) == 1, (
            f"{tok_str} n'est pas un token unique du vocabulaire : "
            f"les frontieres de tours seraient fragmentees.")
    log.info("  Chat template   : ChatML (tool_calls + tool role + loss masking)")
    return model, tokenizer


def verify_loss_masking(tokenizer, example):
    """Verify whether the tokenizer chat_template supports assistant response masking."""
    template_str = tokenizer.chat_template or ""
    if "{% generation %}" in template_str or "{%- generation %}" in template_str:
        log.info("  Loss masking: Jinja {% generation %} tags detected in template.")
        return True

    try:
        output = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=True,
            return_assistant_tokens_mask=True,
            return_dict=True,
        )
        if "assistant_masks" in output and any(output["assistant_masks"]):
            num_tokens = sum(output["assistant_masks"])
            log.info(f"  Loss masking: OK ({num_tokens} assistant tokens masked)")
            return True
    except Exception as err:
        log.warning(f"  Loss masking verification warning: {type(err).__name__}")

    log.warning(
        "  WARNING: Chat template does not mark assistant responses.\n"
        "  `assistant_only_loss` will have no effect: the model will also\n"
        "  be trained to predict user messages."
    )
    return False


def verify_tool_calls_rendered(tokenizer, dataset, max_scan=5000):
    """Verifie, AVANT l'entrainement, que les appels d'outils sont bien ecrits.

    Cherche un exemple contenant des tool_calls, le formate avec le template,
    et s'arrete si <tool_call> n'apparait pas. Ce controle aurait detecte le
    probleme de l'ancien template en quelques secondes plutot qu'apres un run.
    """
    n = min(max_scan, len(dataset))
    for i in range(n):
        messages = dataset[i]["messages"]
        if any(m.get("tool_calls") for m in messages):
            texte = tokenizer.apply_chat_template(messages, tokenize=False)
            if "<tool_call>" not in texte:
                raise SystemExit(
                    "ERREUR : un exemple contient des tool_calls mais le template "
                    "ne les ecrit pas. Le tool use ne serait pas appris.")
            debut = texte.index("<tool_call>")
            log.info("  Tool calls      : rendered OK")
            log.info(f"    extrait : {texte[debut:debut + 160]!r}")
            return True
    log.warning(f"  Tool calls      : aucun exemple avec tool_calls dans les "
                f"{n} premiers — verification impossible")
    return False


# ────────────────────────────────────────────────────────────────────────────
# Dataset Preparation
# ────────────────────────────────────────────────────────────────────────────

def load_data(cfg):
    """Load JSONL dataset and prepare stratified validation split."""
    data_cfg = cfg["data"]
    file_path = data_cfg["file"]
    log.info(f"Reading dataset file: {file_path}")

    dataset = load_dataset("json", data_files=file_path, split="train")

    val_ratio = float(data_cfg.get("validation_ratio", 0.01))
    seed = int(cfg.get("seed", 42))

    if data_cfg.get("stratify_by_task", True) and "task" in dataset.column_names:
        from datasets import concatenate_datasets

        train_splits, val_splits = [], []
        tasks = sorted(set(dataset["task"]))
        for t in tasks:
            sub_ds = dataset.filter(lambda x, t=t: x["task"] == t)
            if len(sub_ds) < 2:
                train_splits.append(sub_ds)
                continue
            num_val = max(1, int(len(sub_ds) * val_ratio))
            split = sub_ds.train_test_split(test_size=num_val, seed=seed)
            train_splits.append(split["train"])
            val_splits.append(split["test"])

        train_ds = concatenate_datasets(train_splits).shuffle(seed=seed)
        val_ds = concatenate_datasets(val_splits).shuffle(seed=seed)
        log.info(f"  Validation split: Stratified across {len(tasks)} tasks")
    else:
        split = dataset.train_test_split(test_size=val_ratio, seed=seed)
        train_ds, val_ds = split["train"], split["test"]

    max_val_size = int(data_cfg.get("max_validation", 2000))
    if len(val_ds) > max_val_size:
        val_ds = val_ds.select(range(max_val_size))


    eval_sets = None
    if data_cfg.get("eval_per_task", True) and "task" in val_ds.column_names:
        eval_sets = {"all": val_ds}
        mini = int(data_cfg.get("min_eval_per_task", 8))
        for t in sorted(set(val_ds["task"])):
            sub = val_ds.filter(lambda x, t=t: x["task"] == t)
            if len(sub) >= mini:
                eval_sets[t] = sub
            else:
                log.info(f"  (task '{t}' skipped in eval: {len(sub)} examples "
                         f"< {mini}, loss too noisy)")
        log.info(f"  Per-task evaluation: {len(eval_sets)-1} tasks tracked")

    # TRL n'a besoin que de `messages`. On retire le reste APRES avoir
    # construit les sous-ensembles par tache.
    def keep_messages(d):
        extra = [c for c in d.column_names if c != "messages"]
        return d.remove_columns(extra) if extra else d

    train_ds = keep_messages(train_ds)
    val_ds = keep_messages(val_ds)
    if eval_sets:
        eval_sets = {k: keep_messages(v) for k, v in eval_sets.items()}

    log.info(f"  Training examples  : {len(train_ds):,}")
    log.info(f"  Validation examples: {len(val_ds):,}")
    return train_ds, val_ds, eval_sets


# ────────────────────────────────────────────────────────────────────────────
# Suivi par tache
# ────────────────────────────────────────────────────────────────────────────

class PerTaskLogger(TrainerCallback):
    """Affiche la loss de chaque tache et signale celles qui progressent encore.

    Sans cela, les metriques eval_<tache>_loss se noient dans le flot de logs
    de TRL. Or c'est precisement l'information qui manquait au premier run :
    savoir SI une tache minoritaire apprend encore au moment ou l'arret
    anticipe se declenche sur la metrique agregee.
    """

    def __init__(self):
        self.historique = {}

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        pertes = {k[len("eval_"):-len("_loss")]: v
                  for k, v in metrics.items()
                  if k.startswith("eval_") and k.endswith("_loss")}
        if len(pertes) <= 1:
            return

        log.info(f"\n  ── loss par tache (pas {state.global_step}) ──")
        for nom in sorted(pertes, key=lambda x: (x != "all", x)):
            v = pertes[nom]
            prec = self.historique.get(nom)
            if prec is None:
                tendance = ""
            else:
                d = v - prec
         
                tendance = (f"  {d:+.4f} baisse encore" if d < -0.001
                            else f"  {d:+.4f} STAGNE" if abs(d) <= 0.001
                            else f"  {d:+.4f} REMONTE")
            marque = " (reference)" if nom == "all" else ""
            log.info(f"    {nom:16} {v:.4f}{tendance}{marque}")
            self.historique[nom] = v
        return control


# ────────────────────────────────────────────────────────────────────────────
# Training Configuration
# ────────────────────────────────────────────────────────────────────────────

def build_sft_config(cfg, output_dir, num_train_examples,
                     metric_ref="eval_loss"):
    """Build TRL SFTConfig from YAML settings."""
    train_cfg = cfg["training"]

    eval_steps = int(train_cfg.get("eval_steps", 100))
    save_steps = int(train_cfg.get("save_steps", eval_steps))
    if save_steps % eval_steps != 0:
        save_steps = eval_steps * max(1, round(save_steps / eval_steps))
        log.info(f"  Adjusted save_steps to {save_steps} (must be multiple of eval_steps)")

    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    batch_size = int(train_cfg["micro_bs"]) * int(train_cfg["grad_acc"])
    steps_per_epoch = max(1, num_train_examples // batch_size)
    total_steps = steps_per_epoch * float(train_cfg.get("epochs", 3))
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    log.info(f"  Warmup steps: {warmup_steps} ({warmup_ratio:.0%} of ~{total_steps:.0f} total steps)")

    kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=float(train_cfg.get("epochs", 3)),
        per_device_train_batch_size=int(train_cfg["micro_bs"]),
        per_device_eval_batch_size=int(train_cfg.get("micro_bs_eval", train_cfg["micro_bs"])),
        gradient_accumulation_steps=int(train_cfg["grad_acc"]),

        learning_rate=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        lr_scheduler_type=train_cfg.get("scheduler", "cosine"),

        warmup_steps=warmup_steps,
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        optim=train_cfg.get("optim", "adamw_torch"),

        bf16=True,
        fp16=False,
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),

        logging_steps=int(train_cfg.get("logging_steps", 25)),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=int(train_cfg.get("save_total_limit", 3)),
        load_best_model_at_end=True,
        metric_for_best_model=metric_ref,
        greater_is_better=False,

        report_to=train_cfg.get("report_to", "none"),
        seed=int(cfg.get("seed", 42)),

        dataloader_num_workers=int(train_cfg.get("dataloader_workers", 4)),
        dataloader_pin_memory=bool(train_cfg.get("dataloader_pin_memory", True)),
        dataset_num_proc=int(train_cfg.get("preprocessing_workers", 4)),

        # SFT Specific Options
        max_length=int(train_cfg.get("seq_len", 2048)),
        assistant_only_loss=bool(train_cfg.get("mask_prompt", True)),
        packing=bool(train_cfg.get("packing", False)),
    )

    return SFTConfig(**kwargs)


# ────────────────────────────────────────────────────────────────────────────
# Main Execution
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Execute Supervised Fine-Tuning (SFT) for SmolLM3-3B."
    )
    parser.add_argument("--config", required=True, help="Path to SFT YAML config")
    parser.add_argument("--resume", nargs="?", const=True, default=None,
                        help="Reprendre depuis le dernier checkpoint du dossier "
                             "de sortie, ou depuis le chemin indique")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_name = cfg["run"]
    output_dir = Path(cfg["output_root"]) / "runs_sft" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 74)
    log.info(f"  Run: {run_name}")
    log.info("=" * 74)

    if torch.cuda.is_available():
        free_mem, total_mem = torch.cuda.mem_get_info()
        log.info(
            f"GPU: {torch.cuda.get_device_name(0)} "
            f"({free_mem/1e9:.0f}/{total_mem/1e9:.0f} GB free)"
        )
        mem_fraction = cfg.get("memory_fraction")
        if mem_fraction:
            torch.cuda.set_per_process_memory_fraction(float(mem_fraction), 0)
            log.info(f"  Memory fraction limit: {float(mem_fraction):.0%}")

    model, tokenizer = load_model_and_tokenizer(cfg)
    train_ds, val_ds, eval_sets = load_data(cfg)
    # "all" est la validation complete ; les autres cles sont les taches.
    metric_ref = "eval_all_loss" if eval_sets else "eval_loss"
    verify_loss_masking(tokenizer, train_ds[0])
    verify_tool_calls_rendered(tokenizer, train_ds)

    sft_config = build_sft_config(cfg, output_dir, len(train_ds), metric_ref)

    train_cfg = cfg["training"]
    tokens_per_step = (
        int(train_cfg["micro_bs"])
        * int(train_cfg["grad_acc"])
        * int(train_cfg.get("seq_len", 2048))
    )
    log.info(
        f"\n  {tokens_per_step:,} tokens/step | LR: {sft_config.learning_rate} "
        f"| {sft_config.num_train_epochs:g} epochs"
    )
    log.info(
        f"  Assistant-only loss: {sft_config.assistant_only_loss} | "
        f"Packing: {sft_config.packing}"
    )

    callbacks = []
    if eval_sets:
        callbacks.append(PerTaskLogger())
    patience = int(train_cfg.get("patience", 0))
    if patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=patience,
                early_stopping_threshold=float(train_cfg.get("min_delta", 0.001)),
            )
        )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_sets if eval_sets else val_ds,
        processing_class=tokenizer,
        callbacks=callbacks or None,
    )

    if args.resume:
        log.info(f"  Reprise depuis : {args.resume}")
    train_result = trainer.train(resume_from_checkpoint=args.resume)

 
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    end_of_text_id = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
    tokenizer.eos_token = "<|im_end|>"
    trainer.model.config.eos_token_id = im_end_id
    trainer.model.generation_config.eos_token_id = im_end_id
  
    trainer.model.generation_config.pad_token_id = end_of_text_id
    log.info(f"\n  eos_token_id fixe a {im_end_id} (<|im_end|>)")

    final_model_dir = output_dir / "model"
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    history = trainer.state.log_history
    train_loss_curve = [(h["step"], h["loss"]) for h in history if "loss" in h]
    cle_eval = "eval_all_loss" if eval_sets else "eval_loss"
    eval_loss_curve = [(h["step"], h[cle_eval]) for h in history if cle_eval in h]


    per_task_curves = {}
    if eval_sets:
        for h in history:
            for k, v in h.items():
                if k.startswith("eval_") and k.endswith("_loss"):
                    nom = k[len("eval_"):-len("_loss")]
                    per_task_curves.setdefault(nom, []).append((h["step"], v))

    journal = {
        "run": run_name,
        "checkpoint": cfg["model"]["checkpoint"],
        "data_file": cfg["data"]["file"],
        "vocab_size": len(tokenizer),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "chat_template": "ChatML (tool_calls + tool role + loss masking)",
        "eos_token_id": im_end_id,
        "hyperparameters": {
            "learning_rate": sft_config.learning_rate,
            "epochs": sft_config.num_train_epochs,
            "micro_batch_size": sft_config.per_device_train_batch_size,
            "gradient_accumulation_steps": sft_config.gradient_accumulation_steps,
            "max_seq_length": sft_config.max_length,
            "assistant_only_loss": sft_config.assistant_only_loss,
            "packing": sft_config.packing,
            "scheduler": sft_config.lr_scheduler_type,
            "seed": sft_config.seed,
        },
        "per_task_eval": {
            nom: {"first": c[0][1], "last": c[-1][1],
                  "best": min(v for _, v in c), "curve": c}
            for nom, c in per_task_curves.items()
        } if per_task_curves else None,
        "budget": {
            "steps_completed": int(trainer.state.global_step),
            "tokens_per_step": tokens_per_step,
            "train_examples": len(train_ds),
        },
        "loss": {
            "train_initial": train_loss_curve[0][1] if train_loss_curve else None,
            "train_final": train_loss_curve[-1][1] if train_loss_curve else None,
            "val_best": min((v for _, v in eval_loss_curve), default=None),
            "val_final": eval_loss_curve[-1][1] if eval_loss_curve else None,
            "train_curve": train_loss_curve,
            "val_curve": eval_loss_curve,
        },
        "metrics": train_result.metrics,
    }

    journal_path = output_dir / "journal.json"
    with open(journal_path, "w", encoding="utf-8") as f:
        json.dump(journal, f, ensure_ascii=False, indent=2)

    log.info(
        f"\n  Train loss: {journal['loss']['train_initial']} -> "
        f"{journal['loss']['train_final']}"
    )
    log.info(
        f"  Val loss  : {journal['loss']['val_final']} "
        f"(Best: {journal['loss']['val_best']})"
    )
    if per_task_curves:
        log.info("\n  ── bilan par tache ──")
        log.info(f"    {'tache':16} {'debut':>9} {'fin':>9} {'gain':>9}")
        for nom, c in sorted(per_task_curves.items(),
                             key=lambda x: (x[0] != "all", x[0])):
            debut, fin = c[0][1], c[-1][1]
            log.info(f"    {nom:16} {debut:>9.4f} {fin:>9.4f} {debut-fin:>+9.4f}")
        log.info("\n    Une tache dont le gain est faible ET dont la courbe")
        log.info("    descendait encore a la fin a ete coupee trop tot :")
        log.info("    augmenter `patience`, ou relancer plus longtemps.")

    log.info(f"\n[ok] Saved model to: {final_model_dir}")
    log.info(f"[ok] Saved journal to: {journal_path}")


if __name__ == "__main__":
    main()