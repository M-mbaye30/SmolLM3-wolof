#!/usr/bin/env python3
"""
prepare_sft.py
--------------
Prepares the Wolof instruction dataset for Supervised Fine-Tuning (SFT):
Lightweight cleaning followed by byte-based rebalancing across task categories.

Usage:
    python3 prepare_sft.py --config prepare_sft.yaml

RATIONALE & METHODOLOGY

1. Problem Statement:
   The raw dataset contains ~990,320 examples (~974 MB / ~217M tokens).
   SFT datasets typically target between 5M and 50M tokens. Random sampling
   by example count distorts task representation because message lengths vary
   significantly (e.g. median translation example is 95 chars, whereas tool_use
   is 1,833 chars — nearly 20x longer).

   Task distribution comparison:
     Task               % Examples    % Training Signal (Bytes)
     tool_use             15.8 %              83.9 %
     translation          61.7 %               8.9 %
     ner + intent + class 15.4 %               1.6 %

   Without rebalancing, extraction tasks (NER, Intent, Classification) represent
   only 1.6% of the learned signal.

2. Rebalancing Strategy:
   - Full retention for rare tasks (NER, Intent, Classification, QA).
   - Byte-based quotas for dominant tasks (tool_use, translation, instruction).
   - Source-level floor allocation (`min_source_mb`) to preserve prompt format
     diversity across dataset providers (e.g., When2Call, ToolACE, Hermes).
"""

import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml


REFUSAL_PATTERN = re.compile(
    r"(as an ai( language)? model|as a language model"
    r"|en tant que (modèle de langage|intelligence artificielle))",
    re.I,
)


def get_byte_size(example):
    """Calculate the total UTF-8 byte size of all message contents in an example."""
    return sum(
        len(str(m.get("content") or "").encode("utf-8"))
        for m in (example.get("messages") or [])
    )


def normalize_nfc(example):
    """Apply Unicode NFC normalization to all string message contents."""
    for m in example.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str) and c:
            n = unicodedata.normalize("NFC", c)
            if n != c:
                m["content"] = n
    return example


def get_dedup_key(example):
    """Extract a deduplication key using the first User and Assistant turns."""
    messages = example.get("messages") or []
    user_msg = next((x for x in messages if x.get("role") == "user"), None)
    assistant_msg = next((x for x in messages if x.get("role") == "assistant"), None)
    if not user_msg or not assistant_msg:
        return None

    content_user = str(user_msg.get("content") or "")[:400]
    content_assistant = str(assistant_msg.get("content") or "")[:400]
    return (content_user, content_assistant)


def is_refusal(example):
    """Check if the assistant message contains standard LLM refusal templates."""
    for m in example.get("messages") or []:
        if m.get("role") == "assistant":
            content = m.get("content")
            if isinstance(content, str) and REFUSAL_PATTERN.search(content):
                return True
    return False


def is_response_too_short(example, min_chars):
    """Check if any assistant turn is below the minimum character threshold."""
    for m in example.get("messages") or []:
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            content = str(m.get("content") or "").strip()
            if len(content) < min_chars:
                return True
    return False


# --------------------------------------------------------------------------- #
# Pass 1: Cleaning and Indexing
# --------------------------------------------------------------------------- #

def load_examples(cfg):
    """Yield examples from Hugging Face Hub (streaming or local) or JSONL file."""
    dataset_hf = cfg.get("dataset_hf")
    if dataset_hf:
        from datasets import load_dataset
        split = cfg.get("split_hf", "train")
        streaming = bool(cfg.get("streaming", False))
        print(f"Reading dataset: {dataset_hf} (split: {split}, streaming: {streaming})")
        ds = load_dataset(dataset_hf, split=split, streaming=streaming)
        for ex in ds:
            yield dict(ex)
        return

    input_file = cfg.get("input_file") or cfg.get("fichier_entree")
    path = Path(input_file)
    print(f"Reading local file: {path}")
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def clean_and_index(cfg):
    """Filter raw examples and index them by (task, source)."""
    excluded_sources = set(cfg.get("excluded_sources") or cfg.get("sources_exclues") or [])
    excluded_tasks = set(cfg.get("excluded_tasks") or cfg.get("taches_exclues") or [])
    max_messages = int(cfg.get("max_messages", 20))
    min_chars = int(cfg.get("min_response_chars") or cfg.get("min_caracteres_reponse") or 2)
    filter_refusals = bool(cfg.get("filter_refusals") or cfg.get("retirer_refus") or False)

    grouped_examples = defaultdict(list)  # (task, source) -> list of examples
    rejection_counter = Counter()
    seen_keys = set()
    total_read = 0

    for example in load_examples(cfg):
        total_read += 1

        if example.get("source") in excluded_sources:
            rejection_counter["Excluded source"] += 1
            continue
        if example.get("task") in excluded_tasks:
            rejection_counter["Excluded task"] += 1
            continue

        messages = example.get("messages") or []
        if not messages:
            rejection_counter["Empty messages"] += 1
            continue
        if len(messages) > max_messages:
            rejection_counter["Conversation too long"] += 1
            continue
        if is_response_too_short(example, min_chars):
            rejection_counter["Response too short"] += 1
            continue
        if filter_refusals and is_refusal(example):
            rejection_counter["Refusal pattern"] += 1
            continue

        example = normalize_nfc(example)

        dedup_key = get_dedup_key(example)
        if dedup_key is not None:
            if dedup_key in seen_keys:
                rejection_counter["Duplicate"] += 1
                continue
            seen_keys.add(dedup_key)

        task = example.get("task")
        source = example.get("source")
        grouped_examples[(task, source)].append(example)

    return grouped_examples, rejection_counter, total_read


# --------------------------------------------------------------------------- #
# Pass 2: Rebalancing
# --------------------------------------------------------------------------- #

def allocate_by_source(sources, quota_bytes, floor_bytes, rng):
    """Allocate a task byte quota across sources proportionally with a floor limit."""
    available = {s: sum(get_byte_size(e) for e in ex) for s, ex in sources.items()}
    total_bytes = sum(available.values())
    if total_bytes <= quota_bytes:
        return {s: None for s in sources}  # None = take all

    allocated = {}
    remaining_quota = quota_bytes

    # Step 1: Assign floor allocation to small sources
    for s in sorted(available, key=lambda x: available[x]):
        share = min(floor_bytes, available[s])
        allocated[s] = share
        remaining_quota -= share

    # Step 2: Distribute remaining quota proportionally
    unallocated_available = {s: available[s] - allocated[s] for s in available}
    total_unallocated = sum(unallocated_available.values())
    if total_unallocated > 0 and remaining_quota > 0:
        for s in available:
            allocated[s] += int(remaining_quota * unallocated_available[s] / total_unallocated)

    return allocated


def sample_by_bytes(examples, quota_bytes, rng):
    """Randomly sample examples until reaching the specified byte quota."""
    if quota_bytes is None:
        return list(examples)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    selected, current_bytes = [], 0
    for e in shuffled:
        size = get_byte_size(e)
        if current_bytes + size > quota_bytes and selected:
            break
        selected.append(e)
        current_bytes += size
    return selected


def rebalance_dataset(grouped_examples, cfg, rng):
    """Rebalance dataset tasks according to YAML byte quotas."""
    budget_mb = float(cfg.get("total_budget_mb") or cfg.get("budget_total_mo") or 120)
    quotas_pct = cfg.get("task_quotas_pct") or cfg.get("quotas_pct") or {}
    floor_mb = float(cfg.get("min_source_mb") or cfg.get("plancher_par_source_mo") or 1)
    floor_bytes = int(floor_mb * 1e6)

    by_task = defaultdict(dict)
    for (task, source), examples in grouped_examples.items():
        by_task[task][source] = examples

    total_budget_bytes = budget_mb * 1e6
    selected_by_task = {}

    for task, sources in by_task.items():
        pct = quotas_pct.get(task)
        available_bytes = sum(get_byte_size(e) for ex in sources.values() for e in ex)

        if pct is None or pct == "all" or pct == "tout":
            alloc = {s: None for s in sources}
        else:
            quota = total_budget_bytes * float(pct) / 100.0
            if available_bytes <= quota:
                alloc = {s: None for s in sources}
            else:
                alloc = allocate_by_source(sources, quota, floor_bytes, rng)

        retained = []
        for s, q in alloc.items():
            retained.extend(sample_by_bytes(sources[s], q, rng))
        selected_by_task[task] = retained

    return selected_by_task


# --------------------------------------------------------------------------- #
# Main Execution
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Prepare Wolof SFT dataset with cleaning and byte-level rebalancing."
    )
    parser.add_argument("--config", required=True, help="Path to YAML configuration file")
    parser.add_argument("--output", help="Optional output path (overrides YAML output_file)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)

    output_path_str = args.output or cfg.get("output_file") or cfg.get("fichier_sortie")
    output_path = Path(output_path_str)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    grouped_examples, rejections, total_read = clean_and_index(cfg)
    total_cleaned = sum(len(v) for v in grouped_examples.values())

    print("\n=== CLEANING SUMMARY ===")
    print(f"  Total read      : {total_read:,}")
    for reason, count in rejections.most_common():
        print(f"  Rejected ({reason:<22}): {count:>8,}")
    print(f"  Retained        : {total_cleaned:,} ({100 * total_cleaned / total_read:.1f}%)")

    budget_mb = float(cfg.get("total_budget_mb") or cfg.get("budget_total_mo") or 120)
    print(f"\n=== REBALANCING (Budget: {budget_mb:.1f} MB) ===")
    selected_by_task = rebalance_dataset(grouped_examples, cfg, rng)

    total_bytes = sum(get_byte_size(e) for ex in selected_by_task.values() for e in ex)
    total_examples = sum(len(ex) for ex in selected_by_task.values())

    available_by_task = defaultdict(int)
    for (t, _), ex in grouped_examples.items():
        available_by_task[t] += sum(get_byte_size(e) for e in ex)

    print(f"\n  {'Task':<16} {'Examples':>10} {'MB':>8} {'% Signal':>9} {'Available MB':>14} {'Retention':>10}")
    sorted_tasks = sorted(selected_by_task.items(), key=lambda x: -sum(get_byte_size(e) for e in x[1]))
    for task, ex in sorted_tasks:
        b = sum(get_byte_size(e) for e in ex)
        avail = available_by_task[task]
        retention = (100 * b / avail) if avail else 0
        print(
            f"  {str(task):<16} {len(ex):>10,} {b / 1e6:>8.1f} {100 * b / total_bytes:>8.1f}% "
            f"{avail / 1e6:>14.1f} {retention:>9.1f}%"
        )

    extraction_bytes = sum(
        sum(get_byte_size(e) for e in selected_by_task.get(t, []))
        for t in ("ner", "intent", "classification")
    )
    tools_bytes = sum(get_byte_size(e) for e in selected_by_task.get("tool_use", []))

    print("\n  Protocol Targets:")
    print(f"    Tool Use          : {100 * tools_bytes / total_bytes:>6.1f}% of signal")
    print(
        f"    Information Extr. : {100 * extraction_bytes / total_bytes:>6.1f}% of signal "
        f"(up from 1.6% in raw dataset)"
    )

    tokens_per_step = int(cfg.get("tokens_per_step") or cfg.get("tokens_par_pas") or 65536)
    estimated_tokens_m = total_bytes / 4 / 1e6
    estimated_steps = total_bytes / 4 / tokens_per_step

    print(
        f"\n  Total Dataset     : {total_examples:,} examples | {total_bytes / 1e6:.1f} MB "
        f"| ~{estimated_tokens_m:.1f}M estimated tokens"
    )
    print(f"  Estimated Steps   : ~{estimated_steps:,.0f} steps for 1 epoch at {tokens_per_step:,} tokens/step")

    # Shuffle dataset to avoid grouping by task
    all_selected = [e for ex in selected_by_task.values() for e in ex]
    rng.shuffle(all_selected)

    with open(output_path, "w", encoding="utf-8") as f:
        for e in all_selected:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    metadata = {
        "data_source": cfg.get("dataset_hf") or cfg.get("input_file") or cfg.get("fichier_entree"),
        "examples_read": total_read,
        "rejections": dict(rejections),
        "examples_retained": total_examples,
        "bytes_retained": total_bytes,
        "estimated_tokens_M": round(estimated_tokens_m, 1),
        "total_budget_mb": budget_mb,
        "task_quotas_pct": cfg.get("task_quotas_pct") or cfg.get("quotas_pct"),
        "excluded_sources": cfg.get("excluded_sources") or cfg.get("sources_exclues") or [],
        "seed": seed,
        "task_composition": {
            t: {"examples": len(ex), "bytes": sum(get_byte_size(e) for e in ex)}
            for t, ex in selected_by_task.items()
        },
    }

    meta_path = output_path.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n[ok] Output dataset written to: {output_path}")
    print(f"[ok] Metadata report written to: {meta_path}")


if __name__ == "__main__":
    main()
