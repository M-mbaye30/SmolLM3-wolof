#!/usr/bin/env python3
"""
hub_vers_jsonl.py
-----------------
Telecharge les splits du jeu SFT depuis le Hub et les ecrit en JSONL,
format attendu par train_sft.py et evaluate_sft.py.

    python3 scripts/hub_vers_jsonl.py \
        --depot galsenai/wolof_sft_cleaned_v1_stratified \
        --sortie data --splits train test

POURQUOI UN SCRIPT PLUTOT QU'UNE CONVERSION DIRECTE

Le champ `tool_calls` doit etre preserve. Une conversion naive qui ne garde
que `role` et `content` le supprime silencieusement : le modele ne voit alors
aucun appel de fonction et le tool use devient inapprenable. C'est ce qui
s'est produit sur un jeu precedent. L'assertion finale rend l'erreur
impossible a manquer.

`content` reste a None quand le message ne porte qu'un appel d'outil : c'est
legitime, et le chat template sait le gerer.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset


def propre(x):
    """Arrow rend des ndarray et des scalaires numpy : ramener en types Python."""
    if isinstance(x, np.ndarray):
        return [propre(v) for v in x]
    if isinstance(x, (list, tuple)):
        return [propre(v) for v in x]
    if isinstance(x, dict):
        return {k: propre(v) for k, v in x.items()}
    if isinstance(x, np.generic):
        return x.item()
    return x


def convertir(depot, split, sortie, revision=None):
    print(f"\n{depot} [{split}] (revision : {revision or 'derniere'})")
    ds = load_dataset(depot, split=split, revision=revision)

    chemin = Path(sortie) / f"{split}.jsonl"
    chemin.parent.mkdir(parents=True, exist_ok=True)

    n_tc = 0
    taches = {}
    with open(chemin, "w", encoding="utf-8") as f:
        for ligne in ds:
            messages = []
            for m in propre(ligne["messages"]):
                msg = {"role": str(m.get("role", "user")),
                       "content": m.get("content")}
                if m.get("tool_calls"):
                    msg["tool_calls"] = m["tool_calls"]
                    n_tc += 1
                messages.append(msg)

            meta = ligne.get("meta")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            meta = propre(meta) if isinstance(meta, dict) else {}

            tache = str(ligne.get("task", ""))
            taches[tache] = taches.get(tache, 0) + 1

            f.write(json.dumps({
                "messages": messages,
                "task": tache,
                "source": str(ligne.get("source", "")),
                "prompt_lang": str(ligne.get("prompt_lang", "")),
                "meta": meta,
            }, ensure_ascii=False) + "\n")

    print(f"  {len(ds):,} exemples -> {chemin}")
    print(f"  messages avec tool_calls : {n_tc:,}")
    for t, n in sorted(taches.items(), key=lambda x: -x[1]):
        print(f"    {t:16} {n:>8,}")
    assert n_tc > 0, (
        f"AUCUN tool_calls conserve pour le split {split} : "
        f"le tool use serait inapprenable.")
    return chemin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depot", default="galsenai/wolof_sft_cleaned_v1_stratified")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--sortie", required=True)
    p.add_argument("--revision", default=None,
                   help="Figer une revision pour que tous les modeles "
                        "soient entraines et evalues sur la meme version")
    a = p.parse_args()
    for split in a.splits:
        convertir(a.depot, split, a.sortie, a.revision)
    print("\n[ok] conversion terminee")


if __name__ == "__main__":
    main()
