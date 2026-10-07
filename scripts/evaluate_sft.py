#!/usr/bin/env python3
"""
evaluate_sft.py
---------------
Evaluate a single Hugging Face chat model on the test split of the Wolof SFT
dataset (galsenai/sft) and write per-task results to a JSON file.

The test split is downloaded beforehand by download_sft.py. Every model is
scored on the same examples: the prompt is the conversation up to the target
assistant turn, rendered with the model's own chat template, and the model's
greedy continuation is compared against the reference assistant turn.

Tasks and metrics (each task can be switched on/off in the config)
------------------------------------------------------------------
* translation     BLEU, chrF++ (corpus-level), overall and per direction
* classification  accuracy, macro-F1, invalid-output rate, per source
                  (each source has its own label set; the overall macro-F1 is
                  the mean over sources, so label spaces are never mixed)
* intent          intent accuracy; slot precision / recall / F1 (micro, over
                  (slot, value) pairs); JSON validity rate
* ner             entity precision / recall / F1 (micro, over (text, type)
                  pairs), per-type F1, JSON validity rate
* qa              exact match and token F1 (SQuAD-style), chrF++
* instruction     chrF++, BLEU; per group also exact match and CER, which are
                  the meaningful figures for diacritics restoration
* tool_use        call/answer decision accuracy, tool-name accuracy, exact
                  call match, argument F1; chrF++ on direct-answer examples

Every task can also be broken down by any example field (source, prompt_lang
or meta.<key>) through `group_by` in the config.

Differences with evaluate_clm.py
--------------------------------
* No verbalization. The model must reproduce the reference as written (digits
  included), and the Wolof verbalizer would corrupt French/English targets.
* Generation is batched (left padding, prompts sorted by length) because every
  example costs one generate() call. A batch that runs out of GPU memory is
  split in two and retried.
* Model outputs are post-processed only minimally: reasoning blocks
  (<think>...</think>) are removed, and JSON / tool calls are parsed out of the
  surrounding text. The raw outputs are saved to predictions_jsonl so that
  every score can be traced back to what the model actually produced.

All parameters are loaded from a YAML config file instead of CLI flags.

Requirements
------------
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install transformers pyyaml sacrebleu tqdm accelerate
pip install rapidfuzz   # optional, faster CER

Example Usage
-------------
python evaluate_sft.py --config ../configs/sft/qwen.yaml
"""

import argparse
import copy
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import torch
import yaml
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


TASKS = ("translation", "classification", "intent", "ner", "qa", "instruction", "tool_use")

# Used only when the tokenizer ships no chat template (e.g. a base checkpoint).
# The dataset is in ChatML, so this is the format an SFT run on it would use.
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + (message['content'] or '') + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

# End-of-turn markers of common chat formats, added to the stop tokens when
# they exist in the vocabulary, so generation stops at the end of the turn.
END_OF_TURN_TOKENS = ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|endoftext|>")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

def load_config(config_path):
    """Load all run parameters from a YAML config file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def load_test_set(test_jsonl):
    """Read the JSONL file written by download_sft.py."""
    rows = []
    with open(test_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _loads_maybe(value):
    """meta and tool_calls[].arguments are JSON strings in the dataset."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def parse_meta(row):
    meta = _loads_maybe(row.get("meta"))
    return meta if isinstance(meta, dict) else {}


def _dataset_calls(tool_calls):
    """Dataset tool calls -> [{"name", "arguments" (decoded)}]."""
    calls = []
    for call in tool_calls or []:
        calls.append({
            "name": call.get("name"),
            "arguments": _loads_maybe(call.get("arguments")),
        })
    return calls


def to_hf_message(msg):
    """
    Dataset turn -> the message format expected by apply_chat_template.
    Tool calls are converted to the {"type": "function", "function": ...}
    shape; "tool_calls": null is dropped because some templates test for the
    key's presence rather than its value.
    """
    out = {"role": msg["role"], "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = [
            {"type": "function", "function": call}
            for call in _dataset_calls(msg["tool_calls"])
        ]
    return out


def build_example(row, index, target_turn="first"):
    """
    Split a conversation into a prompt (every turn before the target assistant
    turn) and a reference (the target assistant turn).

    target_turn "first" scores the first assistant reply, which for tool_use is
    the decision to call a tool or answer directly; "last" scores the final
    reply. The two are identical for single-turn (user -> assistant) examples.
    """
    msgs = row.get("messages") or []
    assistant_turns = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    if not assistant_turns:
        return None
    t = assistant_turns[0] if target_turn == "first" else assistant_turns[-1]
    if t == 0:
        return None

    target = msgs[t]
    return {
        "id": index,
        "task": row.get("task"),
        "source": row.get("source"),
        "prompt_lang": row.get("prompt_lang"),
        "meta": parse_meta(row),
        "context": [to_hf_message(m) for m in msgs[:t]],
        "reference": target.get("content") or "",
        "reference_tool_calls": _dataset_calls(target.get("tool_calls")),
    }


def select_examples(examples, max_examples, seed):
    """Fixed-seed random subset, kept in dataset order. None/"all" -> everything."""
    if max_examples is None or str(max_examples).lower() == "all":
        return examples
    n = int(max_examples)
    if n <= 0 or n >= len(examples):
        return examples
    keep = sorted(random.Random(seed).sample(range(len(examples)), n))
    return [examples[i] for i in keep]


def group_value(example, field):
    """Value of `source`, `prompt_lang`, `task` or `meta.<key>` for grouping."""
    if field.startswith("meta."):
        value = example["meta"].get(field[len("meta."):])
    else:
        value = example.get(field)
    return "unknown" if value is None else str(value)


def group_key(example, fields):
    return " | ".join(group_value(example, f) for f in fields)


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def load_model(base_model_id, allow_cpu=False, subfolder=None, tokenizer_subfolder=None,
               chat_template_fallback="chatml"):
    """
    Load a model and tokenizer directly from the Hugging Face Hub.

    subfolder selects a directory inside the repo (e.g. "v2/sft-lora") when
    several checkpoints live in the same repository. Leave it unset to load from
    the repo root.

    tokenizer_subfolder defaults to subfolder, but can be set separately: a
    checkpoint directory often ships only model weights, with the tokenizer
    files kept at the repo root. Set it to "" to force the root explicitly.
    """
    if tokenizer_subfolder is None:
        tokenizer_subfolder = subfolder

    # from_pretrained expects "" (not None) to mean "repo root".
    subfolder = subfolder or ""
    tokenizer_subfolder = tokenizer_subfolder or ""

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_id,
        subfolder=tokenizer_subfolder,
        clean_up_tokenization_spaces=False,
    )
    # Batched generation with a decoder-only model needs left padding; prompts
    # that are too long are cut from the left, keeping the end of the prompt
    # (the question and the assistant header).
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    chat_template_origin = "tokenizer"
    if not getattr(tokenizer, "chat_template", None):
        if chat_template_fallback == "chatml":
            tokenizer.chat_template = CHATML_TEMPLATE
            chat_template_origin = "chatml_fallback"
        else:
            raise ValueError(
                f"{base_model_id} has no chat template. Set chat_template_fallback: "
                "chatml in the config to use the dataset's ChatML format."
            )

    if torch.cuda.is_available():
        device_map = {"": 0}
        device_name = torch.cuda.get_device_name(0)
    elif allow_cpu:
        device_map = "cpu"
        device_name = "cpu"
    else:
        raise RuntimeError(
            "CUDA is not available. A multi-billion-parameter model in bfloat16 "
            "on CPU is slow enough to look like a hang. Fix the driver/torch "
            "mismatch, or set allow_cpu: true in the config to run anyway."
        )

    print(f"Device: {device_name}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        subfolder=subfolder,
        dtype=torch.bfloat16,
        device_map=device_map,
    ).eval()

    # "run" is the identifier that ends up in the results JSON, so it has to
    # distinguish two checkpoints coming from the same repo.
    run_name = f"{base_model_id}/{subfolder}" if subfolder else base_model_id

    metadata = {
        "run": run_name,
        "base_model_id": base_model_id,
        "subfolder": subfolder or None,
        "vocab_size": len(tokenizer),
        "device": device_name,
        "chat_template": chat_template_origin,
    }

    return model, tokenizer, metadata


def resolve_stop_ids(model, tokenizer):
    """EOS ids from the generation config and tokenizer, plus end-of-turn tokens."""
    ids = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        ids.update(i for i in gen_eos if isinstance(i, int))
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    vocab = tokenizer.get_vocab()
    for token in END_OF_TURN_TOKENS:
        if token in vocab:
            ids.add(vocab[token])
    return sorted(ids)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #

def tools_from_meta(example, key):
    """Tool definitions stored in meta[key], if the dataset keeps them there."""
    if not key:
        return None
    tools = _loads_maybe(example["meta"].get(key))
    if isinstance(tools, dict):
        tools = [tools]
    return tools if isinstance(tools, list) and tools else None


def render_prompt(tokenizer, example, system_prompt=None, tools=None, template_kwargs=None):
    messages = list(example["context"])
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages = [{"role": "system", "content": system_prompt}] + messages
    kwargs = dict(tokenize=False, add_generation_prompt=True, **(template_kwargs or {}))
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


_STRAY_THINK_RE = re.compile(r"</?think>")


def clean_output(text):
    """Drop reasoning blocks; keep the final answer.

    A well-formed block <think>...</think> is removed and what follows is the
    answer. Without a closing tag the previous version returned everything
    BEFORE the opening tag, i.e. an empty string when the output started with
    <think> — discarding the answer along with the wrapper.

    That is not a hypothetical case: a model whose base checkpoint was trained
    with reasoning tags can wrap a perfectly valid answer in them, closing with
    <think> instead of </think>. Observed on SmolLM3, which emitted
    '<think>{"name": "getRoute", "arguments": {...}}<think>' — a correct tool
    call, scored as empty.

    Stray tags are therefore stripped and the content is kept. A model that
    never uses these tags is unaffected.
    """
    if "</think>" in text:
        text = text.split("</think>")[-1]
        # A stray opening tag may remain in the tail.
        text = _STRAY_THINK_RE.sub("", text)
    elif "<think>" in text:
        text = _STRAY_THINK_RE.sub("", text)
    return text.strip()


def _make_generation_config(model, max_new_tokens, stop_ids, pad_id):
    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    # Unset sampling parameters so greedy decoding does not warn on every call.
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    gen_cfg.max_new_tokens = max_new_tokens
    gen_cfg.eos_token_id = stop_ids
    gen_cfg.pad_token_id = pad_id
    return gen_cfg


@torch.no_grad()
def _generate_batch(model, tokenizer, prompts, gen_cfg, max_prompt_len):
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_len,
        add_special_tokens=False,  # the chat template already adds them
    ).to(model.device)
    out = model.generate(**enc, generation_config=gen_cfg)
    new_tokens = out[:, enc["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def _generate_safe(model, tokenizer, prompts, gen_cfg, max_prompt_len):
    """Generate; on CUDA OOM, split the batch in two and retry each half."""
    try:
        return _generate_batch(model, tokenizer, prompts, gen_cfg, max_prompt_len)
    except torch.cuda.OutOfMemoryError:
        if len(prompts) == 1:
            raise
        torch.cuda.empty_cache()
        mid = len(prompts) // 2
        return (_generate_safe(model, tokenizer, prompts[:mid], gen_cfg, max_prompt_len)
                + _generate_safe(model, tokenizer, prompts[mid:], gen_cfg, max_prompt_len))


def generate_all(model, tokenizer, prompts, max_new_tokens, batch_size, max_prompt_len,
                 stop_ids, desc):
    """
    Greedy generation for a list of prompts, returned in input order.
    Prompts are processed longest first: batches then hold prompts of similar
    length (less padding), and an out-of-memory error shows up immediately.
    """
    lengths = [len(ids) for ids in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    n_truncated = sum(1 for n in lengths if n > max_prompt_len)
    order = sorted(range(len(prompts)), key=lambda i: -lengths[i])
    gen_cfg = _make_generation_config(model, max_new_tokens, stop_ids, tokenizer.pad_token_id)

    raw_outputs = [None] * len(prompts)
    progress = tqdm(total=len(prompts), desc=desc, unit="ex", dynamic_ncols=True)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        texts = _generate_safe(model, tokenizer, [prompts[i] for i in idx], gen_cfg, max_prompt_len)
        for i, text in zip(idx, texts):
            raw_outputs[i] = text
        progress.update(len(idx))
    progress.close()

    return raw_outputs, n_truncated


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def iter_json_values(text):
    """Every top-level JSON object/array that can be decoded from text."""
    decoder = json.JSONDecoder()
    i = 0
    while i < len(text):
        if text[i] in "[{":
            try:
                value, end = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            yield value
            i = end
        else:
            i += 1


def extract_json(text, kinds=(dict, list)):
    """First JSON value of the wanted type, looking inside ``` fences first."""
    text = text or ""
    for candidate in [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]:
        for value in iter_json_values(candidate):
            if isinstance(value, kinds):
                return value
    return None


def normalize_text(text):
    """Lowercase, punctuation -> space, collapse whitespace. Diacritics are kept."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def normalize_strict(text):
    """NFC + collapsed whitespace only: case, punctuation and diacritics count."""
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _pct(x):
    return None if x is None else round(100 * x, 2)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


# --------------------------------------------------------------------------- #
# Text-overlap metrics
# --------------------------------------------------------------------------- #

def corpus_text_scores(hypotheses, references):
    """Corpus-level BLEU and chrF++ (sacrebleu defaults, chrF word order 2)."""
    from sacrebleu.metrics import BLEU, CHRF

    if not hypotheses:
        return {"BLEU": None, "chrF++": None}
    refs = [references]
    return {
        "BLEU": round(BLEU().corpus_score(hypotheses, refs).score, 2),
        "chrF++": round(CHRF(word_order=2).corpus_score(hypotheses, refs).score, 2),
    }


def _levenshtein(a, b):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        pass
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def corpus_cer(hypotheses, references):
    """Character error rate: total edit distance / total reference characters."""
    edits = sum(_levenshtein(normalize_strict(h), normalize_strict(r))
                for h, r in zip(hypotheses, references))
    chars = sum(len(normalize_strict(r)) for r in references)
    return edits / chars if chars else None


def token_f1(prediction, reference):
    pred = normalize_text(prediction).split()
    gold = normalize_text(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    common = sum((Counter(pred) & Counter(gold)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pred), common / len(gold)
    return 2 * p * r / (p + r)


# --------------------------------------------------------------------------- #
# Task scorers
#
# Each scorer takes (examples, predictions, ctx) and returns a flat dict of
# metrics. It is applied to the whole task and to every group, so it must only
# depend on the examples it is given (plus ctx, for task-wide information such
# as label sets).
# --------------------------------------------------------------------------- #

def score_translation(examples, preds, ctx):
    refs = [ex["reference"] for ex in examples]
    return {"n": len(examples), **corpus_text_scores(preds, refs)}


def _match_label(prediction, labels):
    """Map a free-form answer onto one label of the set, or None."""
    norm = {normalize_text(label): label for label in labels}
    text = normalize_text(prediction)
    if text in norm:
        return norm[text]
    lines = [line for line in prediction.strip().splitlines() if line.strip()]
    first = normalize_text(lines[0]) if lines else ""
    if first in norm:
        return norm[first]
    hits = [label for n, label in norm.items()
            if n and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text)]
    return hits[0] if len(hits) == 1 else None


def _macro_f1(golds, preds, labels):
    scores = []
    for label in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds) if g == label and p != label)
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(scores) / len(scores) if scores else None


def score_classification(examples, preds, ctx):
    """
    Labels are matched per source: a prediction is mapped onto the label set of
    its source (exact match, then first line, then a unique label mention).
    Answers that match no label count as wrong and are reported as invalid.
    """
    by_source = defaultdict(list)
    for ex, pred in zip(examples, preds):
        by_source[ex["source"]].append((ex, pred))

    n_correct = n_invalid = 0
    f1_per_source = []
    for source, items in by_source.items():
        labels = ctx["label_sets"][source]
        golds = [ex["reference"].strip() for ex, _ in items]
        mapped = [_match_label(pred, labels) for _, pred in items]
        n_correct += sum(1 for g, p in zip(golds, mapped) if g == p)
        n_invalid += sum(1 for p in mapped if p is None)
        f1_per_source.append(_macro_f1(golds, mapped, sorted(set(golds))))

    n = len(examples)
    return {
        "n": n,
        "accuracy": _pct(n_correct / n) if n else None,
        "macro_f1": _pct(_mean(f1_per_source)),
        "invalid_rate": _pct(n_invalid / n) if n else None,
    }


_INTENT_KEYS = ("intent", "intention", "label")
_SLOT_KEYS = ("slots", "slot", "entities")
_SLOT_NAME_KEYS = ("slot", "type", "name", "label", "entity")
_SLOT_VALUE_KEYS = ("value", "text", "span")


def _slot_pairs(slots):
    """Slots as a multiset of (name, value), from a dict or a list of dicts."""
    pairs = Counter()
    if isinstance(slots, dict):
        for name, value in slots.items():
            for v in value if isinstance(value, list) else [value]:
                if v not in (None, ""):
                    pairs[(normalize_text(name), normalize_text(v))] += 1
    elif isinstance(slots, list):
        for item in slots:
            if not isinstance(item, dict):
                continue
            name = next((item[k] for k in _SLOT_NAME_KEYS if k in item), None)
            value = next((item[k] for k in _SLOT_VALUE_KEYS if k in item), None)
            if name is not None and value not in (None, ""):
                pairs[(normalize_text(name), normalize_text(value))] += 1
    return pairs


def _parse_intent(obj):
    """(intent or None, slot pairs or None) from a parsed JSON answer."""
    if isinstance(obj, dict):
        intent = next((obj[k] for k in _INTENT_KEYS if k in obj), None)
        slots = next((obj[k] for k in _SLOT_KEYS if k in obj), None)
        if intent is None and slots is None:
            slots = obj  # the whole object is a slot dictionary
        return (None if intent is None else str(intent)), (
            None if slots is None else _slot_pairs(slots))
    if isinstance(obj, list):
        return None, _slot_pairs(obj)
    return None, None


def score_intent(examples, preds, ctx):
    """
    References are either a bare intent label or a JSON answer carrying an
    intent and/or slots. Intent accuracy is computed on examples with a
    reference intent, slot scores on examples with reference slots.
    """
    n_intent = n_intent_ok = 0
    n_json = n_json_valid = 0
    n_slot_ex = n_slot_exact = 0
    tp = n_pred = n_gold = 0

    for ex, pred in zip(examples, preds):
        ref_obj = extract_json(ex["reference"])
        if ref_obj is None:
            ref_intent, ref_slots = ex["reference"].strip(), None
        else:
            ref_intent, ref_slots = _parse_intent(ref_obj)

        pred_obj = extract_json(pred)
        if pred_obj is not None:
            pred_intent, pred_slots = _parse_intent(pred_obj)
        else:
            lines = [line for line in pred.strip().splitlines() if line.strip()]
            pred_intent, pred_slots = (lines[0] if lines else ""), None

        if ref_obj is not None:
            n_json += 1
            n_json_valid += pred_obj is not None

        if ref_intent is not None:
            n_intent += 1
            n_intent_ok += (pred_intent is not None
                            and normalize_text(pred_intent) == normalize_text(ref_intent))

        if ref_slots is not None:
            pred_slots = pred_slots or Counter()
            n_slot_ex += 1
            n_slot_exact += pred_slots == ref_slots
            tp += sum((pred_slots & ref_slots).values())
            n_pred += sum(pred_slots.values())
            n_gold += sum(ref_slots.values())

    p, r, f = _prf(tp, n_pred, n_gold)
    return {
        "n": len(examples),
        "n_intent": n_intent,
        "intent_accuracy": _pct(n_intent_ok / n_intent) if n_intent else None,
        "n_slot_examples": n_slot_ex,
        "slot_precision": _pct(p) if n_slot_ex else None,
        "slot_recall": _pct(r) if n_slot_ex else None,
        "slot_f1": _pct(f) if n_slot_ex else None,
        "slot_exact_match": _pct(n_slot_exact / n_slot_ex) if n_slot_ex else None,
        "json_valid_rate": _pct(n_json_valid / n_json) if n_json else None,
    }


def _entities(obj):
    """[{"text", "type"}] -> multiset of (normalized text, TYPE)."""
    if isinstance(obj, dict):
        obj = obj.get("entities", [obj])
    ents = Counter()
    for item in obj if isinstance(obj, list) else []:
        if isinstance(item, dict) and item.get("text") not in (None, ""):
            ents[(normalize_text(item["text"]), str(item.get("type") or "").strip().upper())] += 1
    return ents


def score_ner(examples, preds, ctx):
    tp = n_pred = n_gold = 0
    n_valid = n_exact = n_scored = 0
    per_type = defaultdict(lambda: [0, 0, 0])  # tp, n_pred, n_gold

    for ex, pred in zip(examples, preds):
        ref_obj = extract_json(ex["reference"])
        if ref_obj is None:
            continue  # unparsable reference: not scorable
        n_scored += 1
        gold = _entities(ref_obj)
        pred_obj = extract_json(pred)
        n_valid += pred_obj is not None
        guess = _entities(pred_obj) if pred_obj is not None else Counter()

        common = guess & gold
        tp += sum(common.values())
        n_pred += sum(guess.values())
        n_gold += sum(gold.values())
        n_exact += guess == gold
        for (_, typ), c in common.items():
            per_type[typ][0] += c
        for (_, typ), c in guess.items():
            per_type[typ][1] += c
        for (_, typ), c in gold.items():
            per_type[typ][2] += c

    p, r, f = _prf(tp, n_pred, n_gold)
    return {
        "n": len(examples),
        "n_scored": n_scored,
        "precision": _pct(p),
        "recall": _pct(r),
        "f1": _pct(f),
        "sentence_exact_match": _pct(n_exact / n_scored) if n_scored else None,
        "json_valid_rate": _pct(n_valid / n_scored) if n_scored else None,
        "f1_per_type": {
            typ: _pct(_prf(*counts)[2])
            for typ, counts in sorted(per_type.items()) if counts[2] > 0
        },
    }


def score_qa(examples, preds, ctx):
    refs = [ex["reference"] for ex in examples]
    n = len(examples)
    em = sum(normalize_text(p) == normalize_text(r) for p, r in zip(preds, refs))
    f1 = sum(token_f1(p, r) for p, r in zip(preds, refs))
    return {
        "n": n,
        "exact_match": _pct(em / n) if n else None,
        "f1": _pct(f1 / n) if n else None,
        "chrF++": corpus_text_scores(preds, refs)["chrF++"],
    }


def score_instruction(examples, preds, ctx):
    refs = [ex["reference"] for ex in examples]
    n = len(examples)
    em = sum(normalize_strict(p) == normalize_strict(r) for p, r in zip(preds, refs))
    cer = corpus_cer(preds, refs)
    return {
        "n": n,
        **corpus_text_scores(preds, refs),
        "exact_match": _pct(em / n) if n else None,
        "CER": _pct(cer),
    }


def _normalize_call(obj, require_arguments):
    """A decoded JSON value -> {"name", "arguments"} if it looks like a call."""
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    has_args = "arguments" in obj or "parameters" in obj
    if require_arguments and not has_args:
        return None
    args = _loads_maybe(obj.get("arguments", obj.get("parameters", {})))
    return {"name": name, "arguments": {} if args is None else args}


def parse_tool_calls(text):
    """
    Tool calls in a model output. <tool_call>...</tool_call> blocks (Qwen,
    Hermes and others) are read first. Without them, any JSON object with a
    "name" and "arguments"/"parameters" counts as a call; requiring the
    arguments key keeps JSON that merely appears in an answer (e.g. code) from
    being mistaken for a call.
    """
    calls = []
    blocks = _TOOL_CALL_RE.findall(text)
    for chunk in blocks or [text]:
        for value in iter_json_values(chunk):
            for item in value if isinstance(value, list) else [value]:
                call = _normalize_call(item, require_arguments=not blocks)
                if call:
                    calls.append(call)
    return calls


def _canon(value):
    """Canonical form for argument comparison: strings stripped and lowercased."""
    if isinstance(value, str):
        return normalize_strict(value).lower()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return [_canon(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in value.items()}
    return str(value)


def _call_key(call):
    return (call["name"], json.dumps(_canon(call["arguments"]), sort_keys=True, ensure_ascii=False))


def _arg_pairs(calls):
    pairs = Counter()
    for call in calls:
        args = call["arguments"]
        if isinstance(args, dict):
            for k, v in args.items():
                pairs[(call["name"], str(k), json.dumps(_canon(v), sort_keys=True, ensure_ascii=False))] += 1
    return pairs


def score_tool_use(examples, preds, ctx):
    """
    Two kinds of references: a tool call (possibly several) or a direct answer
    (including code Q&A). Decision accuracy checks call-vs-answer; on call
    references, names and arguments are compared as multisets; on answer
    references, the text is scored with chrF++.
    """
    n = len(examples)
    n_decision_ok = 0
    n_call_refs = n_name_ok = n_exact = 0
    tp = n_pred = n_gold = 0
    answer_hyps, answer_refs = [], []

    for ex, pred in zip(examples, preds):
        gold_calls = ex["reference_tool_calls"]
        pred_calls = parse_tool_calls(pred)
        n_decision_ok += bool(gold_calls) == bool(pred_calls)

        if gold_calls:
            n_call_refs += 1
            n_name_ok += Counter(c["name"] for c in pred_calls) == Counter(c["name"] for c in gold_calls)
            n_exact += Counter(map(_call_key, pred_calls)) == Counter(map(_call_key, gold_calls))
            gp, pp = _arg_pairs(gold_calls), _arg_pairs(pred_calls)
            tp += sum((gp & pp).values())
            n_pred += sum(pp.values())
            n_gold += sum(gp.values())
        else:
            answer_hyps.append(pred)
            answer_refs.append(ex["reference"])

    _, _, arg_f1 = _prf(tp, n_pred, n_gold)
    return {
        "n": n,
        "n_call_refs": n_call_refs,
        "n_answer_refs": n - n_call_refs,
        "decision_accuracy": _pct(n_decision_ok / n) if n else None,
        "tool_name_accuracy": _pct(n_name_ok / n_call_refs) if n_call_refs else None,
        "call_exact_match": _pct(n_exact / n_call_refs) if n_call_refs else None,
        "argument_f1": _pct(arg_f1) if n_gold else None,
        "answer_chrF++": corpus_text_scores(answer_hyps, answer_refs)["chrF++"],
    }


SCORERS = {
    "translation": score_translation,
    "classification": score_classification,
    "intent": score_intent,
    "ner": score_ner,
    "qa": score_qa,
    "instruction": score_instruction,
    "tool_use": score_tool_use,
}

# One number per task for comparison tables.
HEADLINE = {
    "translation": "chrF++",
    "classification": "macro_f1",
    "intent": "intent_accuracy",
    "ner": "f1",
    "qa": "f1",
    "instruction": "chrF++",
    "tool_use": "call_exact_match",
}


def score_task(task, examples, preds, group_by):
    ctx = {}
    if task == "classification":
        label_sets = defaultdict(set)
        for ex in examples:
            label_sets[ex["source"]].add(ex["reference"].strip())
        ctx["label_sets"] = label_sets

    scorer = SCORERS[task]
    result = scorer(examples, preds, ctx)

    if group_by:
        groups = defaultdict(list)
        for i, ex in enumerate(examples):
            groups[group_key(ex, group_by)].append(i)
        result["group_by"] = list(group_by)
        result["by_group"] = {
            key: scorer([examples[i] for i in idx], [preds[i] for i in idx], ctx)
            for key, idx in sorted(groups.items())
        }
    return result


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def write_results(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a Hugging Face chat model on the Wolof SFT test set and write results to JSON."
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to the YAML config file (default: %(default)s)"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    test_jsonl = Path(config["test_jsonl"])
    base_model_id = config["base_model_id"]
    subfolder = config.get("subfolder")  # None/empty -> load from the repo root
    tokenizer_subfolder = config.get("tokenizer_subfolder")  # defaults to subfolder
    chat_template_fallback = config.get("chat_template_fallback", "chatml")
    template_kwargs = config.get("chat_template_kwargs") or {}
    system_prompt = config.get("system_prompt")
    target_turn = config.get("target_turn", "first")
    batch_size = int(config.get("batch_size", 16))
    max_prompt_len = int(config.get("max_prompt_len", 2048))
    seed = int(config.get("seed", 0))
    task_configs = config.get("tasks") or {}
    output_json = Path(config["output_json"])
    predictions_jsonl = config.get("predictions_jsonl")
    predictions_jsonl = Path(predictions_jsonl) if predictions_jsonl else None

    if target_turn not in ("first", "last"):
        raise ValueError(f"target_turn must be 'first' or 'last', got {target_turn!r}")

    print(f"test_jsonl = {test_jsonl}")
    rows = load_test_set(test_jsonl)
    examples = [ex for i, row in enumerate(rows)
                if (ex := build_example(row, i, target_turn)) is not None]
    by_task = defaultdict(list)
    for ex in examples:
        by_task[ex["task"]].append(ex)
    print(f"Loaded {len(rows)} rows, {len(examples)} scorable examples: "
          + ", ".join(f"{t}={len(v)}" for t, v in sorted(by_task.items())))
    unknown = sorted(set(by_task) - set(TASKS))
    if unknown:
        print(f"[warn] tasks without a scorer, skipped: {unknown}")

    enabled = [t for t in TASKS if (task_configs.get(t) or {}).get("enabled", False)]
    if not enabled:
        raise ValueError("No task enabled in the config (tasks.<name>.enabled).")

    model, tokenizer, metadata = load_model(
        base_model_id,
        allow_cpu=config.get("allow_cpu", False),
        subfolder=subfolder,
        tokenizer_subfolder=tokenizer_subfolder,
        chat_template_fallback=chat_template_fallback,
    )
    stop_ids = resolve_stop_ids(model, tokenizer)
    print(f"Loaded model: {metadata['run']} (chat template: {metadata['chat_template']}, "
          f"stop ids: {stop_ids})")

    results = {
        **metadata,
        "test_jsonl": str(test_jsonl),
        "n_test_rows": len(rows),
        "summary": {},
        "tasks": {},
        "settings": {
            "target_turn": target_turn,
            "batch_size": batch_size,
            "max_prompt_len": max_prompt_len,
            "system_prompt": system_prompt,
            "chat_template_kwargs": template_kwargs,
            "seed": seed,
            "decoding": "greedy",
        },
    }

    if predictions_jsonl:
        predictions_jsonl.parent.mkdir(parents=True, exist_ok=True)
        predictions_jsonl.write_text("", encoding="utf-8")

    for task in enabled:
        tcfg = task_configs[task]
        task_examples = select_examples(by_task.get(task, []), tcfg.get("max_examples"), seed)
        if not task_examples:
            print(f"[warn] {task}: no examples in the test set, skipped")
            continue

        max_new_tokens = int(tcfg.get("max_new_tokens", 256))
        tools_key = tcfg.get("tools_meta_key") if task == "tool_use" else None
        prompts = [
            render_prompt(tokenizer, ex, system_prompt,
                          tools=tools_from_meta(ex, tools_key),
                          template_kwargs=template_kwargs)
            for ex in task_examples
        ]

        raw_outputs, n_truncated = generate_all(
            model, tokenizer, prompts, max_new_tokens, batch_size, max_prompt_len,
            stop_ids, desc=task,
        )
        preds = [clean_output(text) for text in raw_outputs]

        task_result = score_task(task, task_examples, preds, tcfg.get("group_by") or [])
        task_result["max_new_tokens"] = max_new_tokens
        task_result["n_prompts_truncated"] = n_truncated
        results["tasks"][task] = task_result
        results["summary"][task] = {HEADLINE[task]: task_result.get(HEADLINE[task])}
        print(f"{task}: " + json.dumps(
            {k: v for k, v in task_result.items() if not isinstance(v, (dict, list))},
            ensure_ascii=False))

        if predictions_jsonl:
            with open(predictions_jsonl, "a", encoding="utf-8") as f:
                for ex, raw, pred in zip(task_examples, raw_outputs, preds):
                    f.write(json.dumps({
                        "id": ex["id"],
                        "task": task,
                        "source": ex["source"],
                        "prompt_lang": ex["prompt_lang"],
                        "meta": ex["meta"],
                        "input": ex["context"][-1]["content"],
                        "reference": ex["reference"],
                        "reference_tool_calls": ex["reference_tool_calls"] or None,
                        "prediction": pred,
                        "raw_output": raw,
                    }, ensure_ascii=False) + "\n")

        # Written after every task so that a crash late in the run keeps the
        # results of the tasks already scored.
        write_results(output_json, results)

    write_results(output_json, results)
    print("\n" + json.dumps(results["summary"], ensure_ascii=False, indent=2))
    print(f"\n[ok] results written to: {output_json}")
    if predictions_jsonl:
        print(f"[ok] predictions written to: {predictions_jsonl}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()