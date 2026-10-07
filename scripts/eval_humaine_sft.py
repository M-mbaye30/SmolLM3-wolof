#eval_humaine_sft.py for smollm3-wolof-sft-v3

#!/usr/bin/env python3
"""
eval_humaine_sft.py
Evaluation HUMAINE du modele SFT SmolLM3-wolof.

Adapte du script de Mareme (TinyAya).

Modes :
  --auto         N exemples par tache tires du test + des prompts libres ;
                 chaque reponse est ajoutee au fichier de resultats
  --interactif   saisie libre ; chaque test est ajoute au fichier (defaut)
  --historique   affiche les resultats deja sauvegardes et quitte
  --noter        note a la main les reponses pas encore notees par l'annotateur
  --bilan        moyenne des notes par modele et par tache, et quitte

Grille (1 a 5) : justesse, wolof, consigne + commentaire libre.

La notation est A L'AVEUGLE : le nom du modele n'est pas affiche et les
entrees sont melangees. C'est ce qui permet de comparer honnetement le modele
SFT et le modele avant SFT, dont les reponses s'accumulent dans le meme
fichier.

Usage :
    # generer les reponses du modele SFT
    python3 eval_humaine_sft.py --auto

    # puis celles du modele AVANT SFT, pour comparaison
    python3 eval_humaine_sft.py --auto \\
        --modele /mnt/volume_w2l8nkp/galsenllm/OutputOfSmolLM_Model/runs/wolof-ext4000-full-v2/model

    # noter les deux series melangees, sans savoir laquelle est laquelle
    python3 eval_humaine_sft.py --noter --annotateur mouha
    python3 eval_humaine_sft.py --bilan
"""
import re
import argparse
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import sys
from train_sft import CHAT_TEMPLATE

MODELE_LOCAL = "/mnt/volume_w2l8nkp/galsenllm/OutputOfSmolLM_Model/runs_sft/smollm3-wolof-sft-v3/model"

# Split de test officiel (galsenai/wolof_sft_cleaned_v1_stratified).
TEST = "/home/ubuntu/smolLM3Wolof/data/test.jsonl"

RESULTATS = Path("/home/ubuntu/smolLM3Wolof/eval_humaine_sftSmollm3_resultats.json")

N_PAR_TACHE = 5
SEED = 0

# Prompts libres : hors jeu de donnees, pour voir le comportement general.
# Les quatre derniers sollicitent les cibles du protocole (extraction,
# tool use) plutot que la conversation courante.
# A faire relire par un locuteur wolof.
PROMPTS_LIBRES = [
    "Na nga def?",
    "Lan mooy Tabaski?",
    "Jox ma ñetti xalaat ngir jàng wolof bu baax.",
    "Bind ma ab bataaxal bu gàtt ngir sant sama xarit.",
    "Traduis en wolof : Où se trouve la gare routière ?",
    "Translate to Wolof: I am hungry, where can I eat?",
    # extraction
    "Jële ko ci kàddu gii nit ñi ak dëkk yi : Amadou Diop dafa dem Ndakaaru ak Fatou.",
    "Wan jubluwaay la kàddu gii wund? Damaa bëgg yónnee xaalis ci sama xarit.",
    "Wan yëg-yëg la kàddu gii wund? Dama bég lool tey.",
    # tool use : l'outil est decrit dans le message, comme a l'entrainement
    "You have access to the tool get_weather(city). Naka la asamaan si mel tey ci Ndakaaru?",
]

CRITERES = ("justesse", "wolof", "consigne")


def nom_court(modele):
    """'.../smollm3-wolof-sft-v3/model' -> 'smollm3-wolof-sft-v3'."""
    parts = (modele or "?").rstrip("/").split("/")
    return parts[-2] if parts[-1] == "model" and len(parts) > 1 else parts[-1]


# --------------------------------------------------------------------------- #
# Fichier de resultats (accumulation)
# --------------------------------------------------------------------------- #

def charger_resultats():
    if RESULTATS.exists():
        try:
            return json.loads(RESULTATS.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def ecrire(histo):
    RESULTATS.parent.mkdir(parents=True, exist_ok=True)
    RESULTATS.write_text(json.dumps(histo, ensure_ascii=False, indent=2), encoding="utf-8")


def sauver(entrees, modele_id):
    """Ajoute les nouvelles entrees au fichier (accumulation)."""
    histo = charger_resultats()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    for e in entrees:
        e["modele"] = modele_id
        e["date"] = ts
        e.setdefault("notes", {})
        histo.append(e)
    ecrire(histo)
    return len(histo)


# --------------------------------------------------------------------------- #
# Modele
# --------------------------------------------------------------------------- #

def charger(chemin):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"chargement : {chemin}")
    model = AutoModelForCausalLM.from_pretrained(
        chemin, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa")
    tok = AutoTokenizer.from_pretrained(chemin)
    model.eval()

    if not tok.chat_template:
        """
        # Le checkpoint de continual pretraining n'a pas de chat template : il
        # est ajoute au moment du SFT. On applique ici le MEME template, pour
        # que les deux modeles voient exactement le meme format de prompt et
        # que seule la reponse differe.
        #
        # La modification porte sur l'objet tokenizer charge en memoire. Le
        # checkpoint sur disque n'est PAS modifie : il reste le point de depart
        # des entrainements, et doit rester identique a ce qui a produit les
        # resultats precedents.
        """
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        tok.chat_template = CHAT_TEMPLATE
        print("  chat template ChatML applique en memoire (modele sans SFT)")

    return tok, model


def ids_arret(tok, model):
    """Marqueurs de fin de tour.

    Le modele a ete entraine avec le template ChatML : il termine ses reponses
    par <|im_end|>. Le script d'origine cherchait <|END_OF_TURN_TOKEN|>, le
    marqueur de Cohere/Aya, absent de ce vocabulaire — la generation ne se
    serait jamais arretee proprement.
    """
    ids = set()
    gen = model.generation_config.eos_token_id
    ids.update(gen if isinstance(gen, (list, tuple)) else [gen] if gen is not None else [])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for marqueur in ("<|im_end|>", "<|end_of_text|>", "<|END_OF_TURN_TOKEN|>"):
        tid = tok.convert_tokens_to_ids(marqueur)
        if isinstance(tid, int) and tid != tok.unk_token_id:
            ids.add(tid)
    return sorted(i for i in ids if i is not None)


def nettoyer(texte):
    """Retire les balises de raisonnement orphelines.

    SmolLM3 ferme parfois ses blocs avec <think> au lieu de </think> : le
    contenu est valide, seul l'emballage est faux. Meme correctif que dans
    evaluate_sft.py.
    """
    if "</think>" in texte:
        texte = texte.split("</think>")[-1]
    return re.sub(r"</?think>", "", texte).strip()


def generer(tok, model, messages, max_new=256, temperature=0.0):
    """Reponse au dernier tour. Decodage glouton par defaut, comme l'eval auto."""
    import torch
    texte_prompt = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    enc = tok(texte_prompt, return_tensors="pt").to(model.device)

    arret = ids_arret(tok, model)
    kw = dict(max_new_tokens=max_new, eos_token_id=arret,
              pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else arret[0])
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kw.update(do_sample=False)

    with torch.no_grad():
        out = model.generate(**enc, **kw)
    nouveaux = out[0][enc["input_ids"].shape[1]:].tolist()
    s_arrete = any(i in arret for i in nouveaux)
    brut = tok.decode(nouveaux, skip_special_tokens=True).strip()
    return nettoyer(brut), s_arrete


# --------------------------------------------------------------------------- #
# Selection des exemples
# --------------------------------------------------------------------------- #

def exemples_auto():
    """N exemples par tache (graine fixe) + prompts libres.

    Contexte = tours avant la 1re reponse de l'assistant, meme convention que
    evaluate_sft.py (target_turn: first).
    """
    par_tache = defaultdict(list)
    with open(TEST, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            par_tache[ex["task"]].append(ex)

    rng = random.Random(SEED)
    choix = []
    for tache in sorted(par_tache):
        lot = par_tache[tache]
        for ex in rng.sample(lot, min(N_PAR_TACHE, len(lot))):
            msgs = ex["messages"]
            t = next((i for i, m in enumerate(msgs) if m["role"] == "assistant"), None)
            if t is None or t == 0:
                continue
            cible = msgs[t]
            ref = cible.get("content") or ""
            if cible.get("tool_calls"):
                ref += "".join("<tool_call>" + json.dumps(c, ensure_ascii=False) + "</tool_call>"
                               for c in cible["tool_calls"])
            contexte = [{"role": m["role"], "content": m.get("content") or ""}
                        for m in msgs[:t]]
            choix.append({"tache": tache, "source": ex.get("source"),
                          "contexte": contexte, "reference": ref})
    for p in PROMPTS_LIBRES:
        choix.append({"tache": "libre", "source": None,
                      "contexte": [{"role": "user", "content": p}], "reference": None})
    return choix


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #

def mode_auto(tok, model, modele_id, temperature):
    print("\n" + "=" * 70 + "\n  MODE AUTO — exemples par tache + prompts libres\n" + "=" * 70)
    entrees = []
    for ex in exemples_auto():
        reponse, s_arrete = generer(tok, model, ex["contexte"], temperature=temperature)
        prompt = ex["contexte"][-1]["content"]
        print(f"\n[{ex['tache']}] {prompt[:200]}")
        print(f"  → {reponse[:300]}")
        if ex["reference"] is not None:
            print(f"  réf : {ex['reference'][:200]}")
        print(f"  s'arrête : {'oui' if s_arrete else 'NON'}")
        entrees.append({"tache": ex["tache"], "source": ex["source"], "prompt": prompt,
                        "contexte": ex["contexte"], "reponse": reponse,
                        "reference": ex["reference"], "s_arrete": s_arrete, "mode": "auto"})
    n = sauver(entrees, modele_id)
    print(f"\n{len(entrees)} tests ajoutes. Total sauvegarde : {n} -> {RESULTATS.name}")


def mode_interactif(tok, model, modele_id, temperature):
    print("\n" + "=" * 70)
    print("  MODE INTERACTIF — chaque test est sauvegarde")
    print("  Ecris une consigne (wolof, francais, anglais). Entree vide ou 'q' pour quitter")
    print("=" * 70)
    n_tests = 0
    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt in ("", "q", "quit", "exit"):
            break
        reponse, s_arrete = generer(tok, model, [{"role": "user", "content": prompt}],
                                    temperature=temperature)
        print(f"  → {reponse}\n  s'arrête : {'oui' if s_arrete else 'NON'}")
        sauver([{"tache": "libre", "source": None, "prompt": prompt,
                 "contexte": [{"role": "user", "content": prompt}], "reponse": reponse,
                 "reference": None, "s_arrete": s_arrete, "mode": "interactif"}], modele_id)
        n_tests += 1
    print(f"\n{n_tests} tests ajoutes -> {RESULTATS.name}" if n_tests else "\naucun test.")


def afficher_historique():
    histo = charger_resultats()
    if not histo:
        print("aucun resultat sauvegarde pour l'instant.")
        return
    print(f"\n{len(histo)} tests sauvegardes dans {RESULTATS.name}\n")
    for i, e in enumerate(histo, 1):
        print(f"[{i}] ({e.get('date', '?')} — {nom_court(e.get('modele'))}) [{e.get('tache')}]")
        print(f"    Prompt  : {e['prompt'][:200]}")
        print(f"    Réponse : {e['reponse'][:300]}")
        if e.get("reference"):
            print(f"    Réf     : {e['reference'][:200]}")
        if e.get("notes"):
            print(f"    Notes   : {e['notes']}")
        print()


def lire_note(critere):
    while True:
        v = input(f"    {critere} (1-5, vide = passer) : ").strip()
        if v == "":
            return None
        if v in {"1", "2", "3", "4", "5"}:
            return int(v)
        print("    -> entrer un chiffre de 1 a 5")


def mode_noter(annotateur):
    """Note les reponses pas encore notees par cet annotateur.

    A L'AVEUGLE : le nom du modele n'est pas affiche et les entrees sont
    melangees, pour que la comparaison entre le modele SFT et le modele avant
    SFT ne soit pas biaisee par ce qu'on sait de chacun.
    """
    histo = charger_resultats()
    a_noter = [i for i, e in enumerate(histo) if annotateur not in (e.get("notes") or {})]
    random.Random(annotateur).shuffle(a_noter)
    print(f"\n{len(a_noter)} reponses a noter pour '{annotateur}'. "
          f"'q' au commentaire pour arreter.\n")
    print("  justesse : la reponse est-elle correcte ?")
    print("  wolof    : la langue est-elle correcte et naturelle ?")
    print("  consigne : la reponse fait-elle ce qui etait demande (format compris) ?\n")
    for k, i in enumerate(a_noter, 1):
        e = histo[i]
        print("=" * 70)
        print(f"[{k}/{len(a_noter)}] tâche : {e['tache']}")
        print(f"  Prompt   : {e['prompt']}")
        print(f"  Réponse  : {e['reponse']}")
        if e.get("reference"):
            print(f"  Référence: {e['reference']}")
        notes = {c: lire_note(c) for c in CRITERES}
        commentaire = input("    commentaire : ").strip()
        if commentaire == "q":
            break
        notes["commentaire"] = commentaire
        e.setdefault("notes", {})[annotateur] = notes
        ecrire(histo)  # sauvegarde apres chaque note
    print("\nnotes sauvegardees.")


def bilan():
    histo = charger_resultats()
    sommes = defaultdict(lambda: defaultdict(list))
    arrets = defaultdict(list)
    for e in histo:
        cle = (nom_court(e.get("modele")), e.get("tache"))
        arrets[cle].append(e.get("s_arrete", False))
        for notes in (e.get("notes") or {}).values():
            for c in CRITERES:
                if notes.get(c) is not None:
                    sommes[cle][c].append(notes[c])
    print(f"\n{'modèle':28} {'tâche':15} {'n':>3} {'arrêt':>6} "
          + " ".join(f"{c:>9}" for c in CRITERES))
    for cle in sorted(arrets):
        moy = [sum(v) / len(v) if (v := sommes[cle][c]) else None for c in CRITERES]
        print(f"{cle[0][:28]:28} {str(cle[1]):15} {len(arrets[cle]):>3} "
              f"{100 * sum(arrets[cle]) / len(arrets[cle]):>5.0f}% "
              + " ".join(f"{m:>9.2f}" if m is not None else f"{'-':>9}" for m in moy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default=MODELE_LOCAL)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--interactif", action="store_true")
    ap.add_argument("--historique", action="store_true")
    ap.add_argument("--noter", action="store_true")
    ap.add_argument("--bilan", action="store_true")
    ap.add_argument("--annotateur", default="mouha")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = glouton (defaut, comme l'eval automatique)")
    args = ap.parse_args()

    if args.historique:
        return afficher_historique()
    if args.noter:
        return mode_noter(args.annotateur)
    if args.bilan:
        return bilan()

    tok, model = charger(args.modele)
    if args.auto:
        mode_auto(tok, model, args.modele, args.temperature)
    else:
        mode_interactif(tok, model, args.modele, args.temperature)


if __name__ == "__main__":
    main()