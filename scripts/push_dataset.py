#!/usr/bin/env python3
"""
push_dataset.py
---------------
Push the cleaned & rebalanced Wolof SFT dataset (v1) to Hugging Face Datasets Hub
with an automatic Dataset Card documenting task distributions and quotas.

Usage:
    # Push to galsenai organization:
    python3 scripts/push_dataset.py \
        --file ../smolLM3Wolof/data/train_equilibre.jsonl \
        --repo-id galsenai/wolof_sft_cleaned_v1
"""

import argparse
import logging
import sys
from pathlib import Path
from textwrap import dedent

from datasets import load_dataset
from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

DATASET_CARD_TEMPLATE = dedent("""\
---
language:
- wo
- fr
- en
license: apache-2.0
tags:
- wolof
- sft
- instruction
- clean-dataset
- african-languages
- v1
pretty_name: Wolof SFT Cleaned & Rebalanced v1
task_categories:
- text-generation
- translation
- question-answering
---

# Wolof SFT Cleaned & Rebalanced Dataset (v1)

This is the **v1 cleaned, deduplicated, and task-rebalanced** version of `galsenai/wolof_sft`,
optimized for Supervised Fine-Tuning (SFT) of Large Language Models in Wolof.

## Dataset Summary

- **Version:** v1
- **Total examples:** {total_examples:,}
- **Total volume:** ~{total_size_mb:.1f} MB (~30.4M tokens)
- **Languages:** Wolof (wo), French (fr), English (en)

## Task Rebalancing Breakdown

The raw dataset was rebalanced using byte-level quotas (rather than raw example counts)
to prevent short-text tasks (e.g., translation) from starving long-text tasks (e.g., tool use).

| Task | Examples | Volume (MB) | Signal % |
|---|---|---|---|
| `tool_use` | 20,779 | 49.2 MB | 40.5% |
| `translation` | 187,608 | 25.2 MB | 20.8% |
| `instruction` | 41,014 | 25.2 MB | 20.7% |
| `classification` | 120,701 | 10.7 MB | 8.8% |
| `qa` | 2,783 | 7.7 MB | 6.3% |
| `intent` | 15,012 | 1.8 MB | 1.5% |
| `ner` | 7,505 | 1.6 MB | 1.3% |
| **Total** | **395,402** | **121.4 MB** | **100.0%** |

## Data Structure

Each row is a conversation formatted for conversational SFT (`messages` format):

```json
{{
  "messages": [
    {{"role": "user", "content": "..."}},
    {{"role": "assistant", "content": "..."}}
  ]
}}
```

## Cleaning Protocol

1. **Deduplication:** Removed 23,706 duplicate conversations.
2. **Length filtering:** Excluded conversations exceeding 20 messages.
3. **Response quality:** Dropped responses shorter than 2 characters.
4. **Source exclusion:** Excluded `michsethowusu/Code-170k-wolof` to prioritize natural language instruction over code.

## How to Load in Python

```python
from datasets import load_dataset

dataset = load_dataset("{repo_id}")
print(dataset)
```
""")


def push_dataset(file_path: str, repo_id: str, private: bool = False):
    """Load JSONL dataset and push to Hugging Face Hub."""
    p = Path(file_path)
    if not p.exists():
        log.error(f"Dataset file not found: {p}")
        sys.exit(1)

    log.info(f"Loading JSONL dataset from: {p}")
    dataset = load_dataset("json", data_files=str(p), split="train")
    log.info(f"  Loaded {len(dataset):,} examples")

    total_size_mb = p.stat().st_size / (1024 * 1024)
    log.info(f"  File size: {total_size_mb:.1f} MB")

    # Push dataset to HF Hub
    log.info(f"\nPushing dataset to: https://huggingface.co/datasets/{repo_id}")
    dataset.push_to_hub(repo_id, private=private)

    # Generate and upload Dataset Card (README.md)
    card_content = DATASET_CARD_TEMPLATE.format(
        total_examples=len(dataset),
        total_size_mb=total_size_mb,
        repo_id=repo_id,
    )

    api = HfApi()
    api.upload_file(
        path_or_fileobj=card_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )

    log.info(f"\n[ok] Dataset v1 successfully published to: https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(
        description="Push cleaned Wolof SFT dataset (v1) to Hugging Face Datasets Hub."
    )
    parser.add_argument(
        "--file",
        required=True,
        help="Path to the cleaned JSONL file (e.g. ../smolLM3Wolof/data/train_equilibre.jsonl).",
    )
    parser.add_argument(
        "--repo-id",
        default="galsenai/wolof_sft_cleaned_v1",
        help="Target HF dataset repo ID (default: galsenai/wolof_sft_cleaned_v1).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make the dataset repository private.",
    )
    args = parser.parse_args()

    push_dataset(args.file, args.repo_id, args.private)


if __name__ == "__main__":
    main()
