#!/usr/bin/env python3
"""
evaluate_irokobench.py
----------------------
Evaluate a single Hugging Face model on IrokoBench (AfriMMLU, AfriXNLI,
AfriMGSM) with EleutherAI's lm-evaluation-harness, and write the results to a
JSON file.

The harness is used rather than a re-implementation because it ships the
official IrokoBench / AfroBench task definitions (maintained with Masakhane):
same prompts, same splits, same answer extraction. Numbers produced here are
therefore comparable with the published ones, which a home-made prompt would
not be.

What is evaluated
-----------------
Every benchmark x language x prompt combination selected in the config:

* AfriMMLU   multiple choice (log-likelihood of A/B/C/D)  -> acc, weighted F1
* AfriXNLI   multiple choice (entailment/neutral/contradiction) -> acc, weighted F1
* AfriMGSM   generation, the final number is extracted    -> exact match

Each benchmark comes with five prompt templates (the updated IrokoBench /
AfroBench prompts). Scores vary a lot from one template to the next, so every
prompt is evaluated and reported, together with the mean and the best score
across prompts (the two ways results are reported in the literature).

Two settings are available:
* direct     the question is in the target language (e.g. Wolof)
* translate  translate-test: the question was machine-translated to English
             (no `eng` variant exists in this setting)

All parameters are loaded from a YAML config file instead of CLI flags.

Requirements
------------
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install "lm_eval[hf]>=0.4.13" pyyaml
(0.4.13 is the first release where the per-prompt IrokoBench tasks register
correctly; older versions fail with "task not found".)

Example Usage
-------------
python evaluate_irokobench.py --config ../configs/benchmark/aya.yaml
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
import yaml

import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from lm_eval.utils import handle_non_serializable


BENCHMARKS = ("afrimmlu", "afrixnli", "afrimgsm")

# One number per benchmark for comparison tables. Metric names are
# "<metric>" when the harness applies no filter, "<metric>/<filter>" otherwise.
# For AfriMGSM, flexible-extract takes the last number in the output, which is
# the fairest across models that do or do not follow the answer format.
HEADLINE = {
    "afrimmlu": "acc",
    "afrixnli": "acc",
    "afrimgsm": "exact_match/flexible-extract",
}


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
# Task selection
# --------------------------------------------------------------------------- #

def task_name(benchmark, lang, prompt, setting, cot=False):
    """
    Harness task name for one benchmark x language x prompt, as registered in
    lm_eval/tasks/{afrimmlu,afrixnli,afrimgsm} (lm_eval >= 0.4.13).
    """
    translate = setting == "translate"
    if benchmark == "afrimmlu":
        kind = "translate" if translate else "direct"
        return f"afrimmlu_{kind}_{lang}_prompt_{prompt}"
    if benchmark == "afrixnli":
        return f"afrixnli_translate_{lang}_prompt_{prompt}" if translate \
            else f"afrixnli_{lang}_prompt_{prompt}"
    if benchmark == "afrimgsm":
        prefix = "afrimgsm_cot" if cot else "afrimgsm"
        return f"{prefix}_translate_{lang}_prompt_{prompt}" if translate \
            else f"{prefix}_{lang}_prompt_{prompt}"
    raise ValueError(f"Unknown benchmark: {benchmark}")


def build_task_plan(benchmark_configs, languages, prompts, setting, available):
    """
    List the tasks to run as (benchmark, lang, prompt, task_name) tuples.
    Combinations the harness does not define (e.g. `eng` in translate-test, or
    `vai`, which only AfriMGSM has) are skipped with a warning rather than
    failing the whole run.
    """
    plan, missing = [], []
    for benchmark in BENCHMARKS:
        bcfg = benchmark_configs.get(benchmark) or {}
        if not bcfg.get("enabled", False):
            continue
        cot = bool(bcfg.get("cot", False)) if benchmark == "afrimgsm" else False
        for lang in languages:
            for prompt in prompts:
                name = task_name(benchmark, lang, prompt, setting, cot)
                if name in available:
                    plan.append((benchmark, lang, prompt, name))
                else:
                    missing.append(name)
    return plan, missing


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def load_model(base_model_id, config):
    """
    Wrap the model in the harness's HFLM class.

    subfolder selects a directory inside the repo (e.g. "v2/sft-lora") when
    several checkpoints live in the same repository. The harness loads the
    tokenizer from the same subfolder; tokenizer_subfolder overrides that (a
    checkpoint directory often ships only weights, with the tokenizer at the
    repo root; set it to "" for the root).
    """
    subfolder = config.get("subfolder") or ""
    tokenizer_subfolder = config.get("tokenizer_subfolder")

    if torch.cuda.is_available():
        device = "cuda:0"
        device_name = torch.cuda.get_device_name(0)
    elif config.get("allow_cpu", False):
        device = "cpu"
        device_name = "cpu"
    else:
        raise RuntimeError(
            "CUDA is not available. A multi-billion-parameter model in bfloat16 "
            "on CPU is slow enough to look like a hang. Fix the driver/torch "
            "mismatch, or set allow_cpu: true in the config to run anyway."
        )
    print(f"Device: {device_name}")

    tokenizer = None
    if tokenizer_subfolder is not None and tokenizer_subfolder != subfolder:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_id, subfolder=tokenizer_subfolder or "",
        )

    hflm_kwargs = dict(
        pretrained=base_model_id,
        subfolder=subfolder,
        tokenizer=tokenizer,
        dtype=config.get("dtype", "bfloat16"),
        device=device,
        batch_size=config.get("batch_size", "auto"),
        max_length=config.get("max_length"),
        trust_remote_code=bool(config.get("trust_remote_code", False)),
    )
    # Only passed when set: reasoning models (Qwen3-style) read it from the
    # chat template; other models ignore it.
    if config.get("enable_thinking") is not None:
        hflm_kwargs["enable_thinking"] = bool(config["enable_thinking"])

    lm = HFLM(**hflm_kwargs)

    run_name = f"{base_model_id}/{subfolder}" if subfolder else base_model_id
    metadata = {
        "run": run_name,
        "base_model_id": base_model_id,
        "subfolder": subfolder or None,
        "device": device_name,
        "lm_eval_version": getattr(lm_eval, "__version__", None),
    }
    return lm, metadata


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

def parse_task_metrics(task_result):
    """
    Harness metrics are keyed "<metric>,<filter>" (e.g. "acc,none",
    "exact_match,flexible-extract"), with stderr under "<metric>_stderr,<filter>".
    Returned as {"acc": 41.2, "acc_stderr": 1.1, ...}, in percent, with the
    filter appended ("exact_match/flexible-extract") when it is not "none".
    """
    metrics = {}
    for key, value in task_result.items():
        if "," not in key or not isinstance(value, (int, float)):
            continue
        metric, filt = key.split(",", 1)
        stderr = metric.endswith("_stderr")
        base = metric[: -len("_stderr")] if stderr else metric
        name = base if filt == "none" else f"{base}/{filt}"
        if stderr:
            name += "_stderr"
        metrics[name] = round(100 * float(value), 2)
    return metrics


def _summarize_prompts(per_prompt):
    """Mean, best and worst score across prompts for every metric."""
    names = sorted({m for scores in per_prompt.values() for m in scores
                    if not m.endswith("_stderr")})
    summary = {}
    for name in names:
        values = {p: s[name] for p, s in per_prompt.items() if name in s}
        if not values:
            continue
        best = max(values, key=values.get)
        summary[name] = {
            "mean": round(statistics.fmean(values.values()), 2),
            "std": round(statistics.pstdev(values.values()), 2) if len(values) > 1 else 0.0,
            "max": values[best],
            "min": min(values.values()),
            "best_prompt": best,
        }
    return summary


def collect_results(raw, plan):
    """
    Nest the harness output as benchmark -> language -> prompt -> metrics,
    add mean/max across prompts, and a one-number summary per benchmark.
    """
    benchmarks = {}
    for benchmark, lang, prompt, name in plan:
        task_result = raw["results"].get(name)
        if task_result is None:
            continue
        metrics = parse_task_metrics(task_result)
        n = (raw.get("n-samples") or {}).get(name) or {}
        metrics["n"] = n.get("effective", n.get("original"))
        lang_entry = benchmarks.setdefault(benchmark, {}).setdefault(lang, {"prompts": {}})
        lang_entry["prompts"][f"prompt_{prompt}"] = metrics

    summary = {}
    for benchmark, langs in benchmarks.items():
        for lang, entry in langs.items():
            per_prompt = {p: {k: v for k, v in m.items() if k != "n"}
                          for p, m in entry["prompts"].items()}
            entry["across_prompts"] = _summarize_prompts(per_prompt)
            head = entry["across_prompts"].get(HEADLINE[benchmark])
            if head:
                summary.setdefault(benchmark, {})[lang] = {
                    "metric": HEADLINE[benchmark],
                    "mean_over_prompts": head["mean"],
                    "best_prompt_score": head["max"],
                    "best_prompt": head["best_prompt"],
                }
    return benchmarks, summary


def write_samples(path, raw, plan):
    """Per-example outputs (document, target, model answer, metrics) as JSONL."""
    samples = raw.get("samples") or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for benchmark, lang, prompt, name in plan:
            for sample in samples.get(name, []):
                record = {"task": name, "benchmark": benchmark, "lang": lang, "prompt": prompt}
                # Raw log-likelihood requests/responses are bulky and add
                # nothing for error analysis; filtered_resps holds the answer.
                record.update({k: v for k, v in sample.items() if k not in ("arguments", "resps")})
                f.write(json.dumps(record, ensure_ascii=False, default=handle_non_serializable) + "\n")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a Hugging Face model on IrokoBench (AfriMMLU, AfriXNLI, AfriMGSM) with lm-evaluation-harness."
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to the YAML config file (default: %(default)s)"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    base_model_id = config["base_model_id"]
    languages = config.get("languages", ["wol"])
    prompts = [int(p) for p in config.get("prompts", [1, 2, 3, 4, 5])]
    setting = config.get("setting", "direct")
    num_fewshot = int(config.get("num_fewshot", 0))
    apply_chat_template = bool(config.get("apply_chat_template", False))
    system_instruction = config.get("system_instruction")
    gen_kwargs = config.get("gen_kwargs")  # e.g. {"max_gen_toks": 512}; generative tasks only
    limit = config.get("limit")  # None -> full test sets; int -> first N per task (debugging only)
    seed = int(config.get("seed", 1234))
    benchmark_configs = config.get("benchmarks") or {}
    output_json = Path(config["output_json"])
    samples_jsonl = config.get("samples_jsonl")
    samples_jsonl = Path(samples_jsonl) if samples_jsonl else None

    if setting not in ("direct", "translate"):
        raise ValueError(f"setting must be 'direct' or 'translate', got {setting!r}")

    task_manager = TaskManager()
    plan, missing = build_task_plan(
        benchmark_configs, languages, prompts, setting, set(task_manager.all_tasks)
    )
    if missing:
        print(f"[warn] {len(missing)} task(s) not defined by the harness, skipped: "
              + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""))
    if not plan:
        raise ValueError(
            "Nothing to evaluate: no enabled benchmark/language/prompt combination "
            "exists in this lm_eval version (IrokoBench per-prompt tasks need lm_eval >= 0.4.13)."
        )
    print(f"{len(plan)} tasks: " + ", ".join(
        f"{b}={sum(1 for x in plan if x[0] == b)}" for b in BENCHMARKS
        if any(x[0] == b for x in plan)))

    lm, metadata = load_model(base_model_id, config)
    print(f"Loaded model: {metadata['run']}")

    raw = lm_eval.simple_evaluate(
        model=lm,
        tasks=[name for *_, name in plan],
        num_fewshot=num_fewshot,
        limit=limit,
        apply_chat_template=apply_chat_template,
        # Few-shot examples as alternating user/assistant turns: the natural
        # format for a chat model; ignored without a chat template.
        fewshot_as_multiturn=apply_chat_template and num_fewshot > 0,
        system_instruction=system_instruction,
        gen_kwargs=gen_kwargs,
        log_samples=samples_jsonl is not None,
        task_manager=task_manager,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
    )

    benchmarks, summary = collect_results(raw, plan)

    results = {
        **metadata,
        "setting": setting,
        "num_fewshot": num_fewshot,
        "apply_chat_template": apply_chat_template,
        "system_instruction": system_instruction,
        "gen_kwargs": gen_kwargs,
        "limit": limit,
        "languages": languages,
        "prompts": prompts,
        "afrimgsm_cot": bool((benchmark_configs.get("afrimgsm") or {}).get("cot", False)),
        "skipped_tasks": missing,
        "summary": summary,
        "benchmarks": benchmarks,
        "task_versions": {name: raw.get("versions", {}).get(name) for *_, name in plan},
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if samples_jsonl:
        write_samples(samples_jsonl, raw, plan)

    print("\n" + lm_eval.utils.make_table(raw))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[ok] results written to: {output_json}")
    if samples_jsonl:
        print(f"[ok] samples written to: {samples_jsonl}")

    del lm
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()