#!/usr/bin/env python3
"""Mesure l'oubli catastrophique : BPB en francais et en anglais, avant / apres.

    python3 scripts/06_eval_forgetting.py \\
        --modele /mnt/.../models/wolof-ext4000-lora-v2-merged \\
        --fichier-fr data/eval_fr.txt \\
        --fichier-en data/eval_en.txt \\
        --data-root /mnt/volume_w2l8nkp/galsenllm/data

"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.data import charger_splits
from common.metrics import compute_bpb


def lire(fichier, n=None):
    lignes = [l.strip() for l in open(fichier, encoding="utf-8") if l.strip()]
    return lignes[:n] if n else lignes


def evaluer(chemin, corpus, etiquette):
    tok = AutoTokenizer.from_pretrained(str(chemin))
    model = AutoModelForCausalLM.from_pretrained(
        str(chemin), dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa")
    res = {}
    for langue, textes in corpus.items():
        r = compute_bpb(model, tok, textes)
        res[langue] = r["bpb"]
        print(f"    {langue:10} BPB {r['bpb']:.4f}  ({r['n_octets']:,} octets)")
    del model
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--racine", default=".")
    p.add_argument("--output-root", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--base-id", default="HuggingFaceTB/SmolLM3-3B-Base")
    p.add_argument("--modele", default=None,
                   help="chemin d'un modele precis ; sinon tous sont evalues")
    p.add_argument("--fichier-fr", required=True)
    p.add_argument("--fichier-en", required=True)
    p.add_argument("--n-wolof", type=int, default=500,
                   help="textes wolof, pour verifier que le gain est bien la")
    p.add_argument("--seuil", type=float, default=5.0,
                   help="degradation en %% au-dela de laquelle on alerte")
    a = p.parse_args()

    racine = Path(a.racine)
    output_root = Path(a.output_root) if a.output_root else racine

    # --- corpus -----------------------------------------------------------
    corpus = {"francais": lire(a.fichier_fr), "anglais": lire(a.fichier_en)}
    try:
        _, wolof = charger_splits(
            racine, data_root=Path(a.data_root) if a.data_root else None)
        corpus["wolof"] = wolof[:a.n_wolof]
    except Exception as err:
        print(f"wolof indisponible ({type(err).__name__}) — evaluation fr/en seule")

    print("corpus d'evaluation")
    for langue, textes in corpus.items():
        octets = sum(len(t.encode("utf-8")) for t in textes)
        print(f"  {langue:10} {len(textes):>4} textes | {octets:>8,} octets")

    lignes = []

    # --- reference --------------------------------------------------------
    print("\nmodele de base (reference)")
    ref = evaluer(a.base_id, corpus, "base")
    lignes.append({"modele": "base (non entraine)", **ref})

    # --- modeles a evaluer -------------------------------------------------
    if a.modele:
        candidats = [(Path(a.modele).name, Path(a.modele))]
    else:
        candidats = []
        dossier_modeles = output_root / "models"
        if dossier_modeles.is_dir():
            for d in sorted(dossier_modeles.iterdir()):
                if (d / "config.json").exists() and "init" not in d.name:
                    candidats.append((d.name, d))
        dossier_runs = output_root / "runs"
        if dossier_runs.is_dir():
            for d in sorted(dossier_runs.iterdir()):
                if (d / "model" / "config.json").exists():
                    candidats.append((d.name, d / "model"))

    for nom, chemin in candidats:
        print(f"\n{nom}")
        try:
            lignes.append({"modele": nom, **evaluer(chemin, corpus, nom)})
        except Exception as err:
            print(f"    ignore ({type(err).__name__}: {err})")

    # --- tableau ------------------------------------------------------------
    import pandas as pd
    tableau = pd.DataFrame(lignes)
    for langue in ("francais", "anglais"):
        if langue in tableau.columns:
            tableau[f"delta_{langue}_%"] = (
                100 * (tableau[langue] / ref[langue] - 1)).round(1)

    (output_root / "results").mkdir(parents=True, exist_ok=True)
    sortie = output_root / "results" / "oubli_catastrophique.csv"
    tableau.to_csv(sortie, index=False)

    print("\n" + "=" * 78)
    print("  BPB par langue (avant / apres) et degradation en %")
    print("=" * 78)
    print(tableau.to_string(index=False))

    print(f"  seuil d'alerte : +{a.seuil:.0f} %\n")

    for _, r in tableau.iterrows():
        if r["modele"].startswith("base"):
            continue
        touchees = [l for l in ("francais", "anglais")
                    if f"delta_{l}_%" in r and r[f"delta_{l}_%"] > a.seuil]
        if touchees:
            print(f"  ATTENTION {r['modele']} : oubli sur {', '.join(touchees)}")
        else:
            print(f"  OK        {r['modele']} : pas d'oubli significatif")

    print(f"\nresultats : {sortie}")

if __name__ == "__main__":
    main()
