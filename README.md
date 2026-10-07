# SmolLM3 pour le wolof

Projet indépendant d'adaptation de **SmolLM3-3B** au wolof. Il regroupe les
scripts, configurations et documentation pour l'extension du tokenizer, le
continual pretraining, le fine-tuning supervisé (SFT) et les évaluations.

Ce dépôt contient le code et les configurations, pas les corpus, les sorties
d'évaluation ni les poids des modèles. Ces artefacts sont volumineux ou peuvent
contenir des données qui ne doivent pas être publiées. Ils restent hors de Git.

## Organisation

| Chemin | Contenu |
| --- | --- |
| `scripts/` | Préparation des données, entraînement, évaluation et utilitaires |
| `common/` | Fonctions communes aux scripts |
| `configs/` | Configurations d'entraînement et d'évaluation |

## Environnement

Créer un environnement Python dédié, puis installer les dépendances :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Les dépendances d'entraînement nécessitent une installation de PyTorch adaptée
au matériel et à la version CUDA de la machine. Si l'installation de PyTorch
depuis `requirements.txt` ne convient pas, installe d'abord la version adaptée
à ta machine, puis installe les autres dépendances.

## Données et artefacts

Les données, checkpoints, modèles fusionnés, tokenizers générés, journaux et
résultats d'évaluation ne sont pas inclus dans le dépôt. Les scripts peuvent
nécessiter des chemins locaux définis dans les fichiers de configuration ou
passés en arguments. Adapte ces chemins à ta machine avant l'exécution.

## Entraînement et évaluations

Les configurations sont dans `configs/`. Exemple de lancement depuis la racine
du dépôt :

```bash
python scripts/03_train.py --config configs/wolof-ext4000-lora.yaml
```

Pour l'évaluation IrokoBench, utilise la configuration correspondante présente
dans `configs/` :

```bash
python scripts/evaluate_irokobench.py --config configs/irokobench_smollm3.yaml
```

Vérifie les chemins du modèle et des fichiers de sortie dans la configuration
avant de lancer un entraînement ou une évaluation.
