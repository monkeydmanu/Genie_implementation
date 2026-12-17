# Modèle du monde Enduro (tinyworlds)

Modèle du monde de type Genie entraîné sur le jeu Atari **Enduro**. Il prédit l'image suivante (64×64) à partir des 3 dernières images et de la commande du joueur [volant, gaz, frein].
- **Tokenizer vidéo** : chaque image est codée en 256 jetons.
- **Modèle de dynamique** : transformer MaskGIT, avec la commande injectée par modulation (FiLM).

Le meilleur modèle est `checkpoints/dynamique_v3`.

## Contenu

```
scripts/       jeu de démo, génération des données, entraînement
inference/     évaluations, comparaisons, attaque adverse, attribution, traçage causal
models/ utils/ datasets/ configs/   code du modèle
data/          enduro_test.h5 (5 000 images de test, utilisées par le jeu et les inférences)
checkpoints/   tokenizer + modèles de dynamique v1, v2, v3
resultats/     résultats des inférences déjà faites (01 à 07)
```

## Installation

Il faut [uv](https://docs.astral.sh/uv/) et un GPU NVIDIA avec CUDA.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # installe uv, s'il n'est pas déjà là
cd <dossier du projet>
uv venv --python 3.12                    # crée l'environnement .venv
uv pip install -r requirements.txt       # installe les dépendances (PyTorch avec CUDA)
source .venv/bin/activate
export PYTHONPATH=.                      # toutes les commandes se lancent depuis le dossier du projet
```

Si la version de PyTorch installée ne correspond pas à votre version de CUDA, l'installer depuis l'index adapté. Exemple : `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`.

## 1. Jeu de démo (temps réel)

```bash
python scripts/play_enduro.py
```

| Touche | Action |
|---|---|
| ← → (ou q/a, d) | volant |
| ↑ (ou z/w) | gaz |
| ↓ (ou s) | frein |
| g | gaz permanent (activé au départ) |
| r | nouvelle scène réelle |
| Échap | quitter |

Le modèle part de 3 vraies images, puis ne voit plus que ses propres images. Options utiles :
- `--steps 10` : meilleures images mais plus lent ;
- `--headless 30` : test sans fenêtre ;
- `--dynamics <checkpoint>` : utiliser un autre modèle.

## 2. Inférences

Chaque script écrit ses images, GIF et chiffres dans le dossier donné en argument. On définit d'abord les deux modèles :

```bash
TOK=checkpoints/tokenizer/video_tokenizer_step_10000
DYN=checkpoints/dynamique_v3/dynamics_step_15000
```

| But | Commande |
|---|---|
| Précision sur 10 pas et effet du volant | `CTX=3 NSTEPS=4 python inference/eval_steer.py $TOK $DYN sortie/eval` |
| Les 9 commandes du jeu tenues 20 pas | `NSTEPS=4 python inference/per_action.py $TOK $DYN 3 sortie/actions` |
| GIF de démonstration | `python inference/demo_video.py $TOK $DYN sortie/demo` |
| Comparaison v1 / v3 contre le vrai jeu | `NSTEPS=4 python inference/compare_models.py sortie/comparatif` |
| Attaque adverse PGD sur le contexte | `python inference/attack_pgd_context.py sortie/pgd` (≈ 18 min) |
| Cartes d'attribution | `python inference/attribution_maps.py sortie/attribution` |
| Traçage causal par bloc | `python inference/causal_tracing.py sortie/tracage` |

## 3. Réentraîner

Les modèles fournis suffisent pour le jeu et les inférences. Réentraîner se fait en 3 étapes, depuis le dossier du projet, avec les réglages qui ont servi aux modèles fournis.

**a) Générer les données d'entraînement** (obligatoire : elles ne sont pas fournies, car elles pèsent 580 Mo).
- Le script joue au vrai jeu Enduro avec une politique aléatoire et enregistre chaque image (64×64) avec la commande jouée.
- Avec la graine 1, on retrouve normalement les données qui ont servi aux modèles fournis.

```bash
python scripts/generate_enduro.py --out data/enduro_frames.h5 --frames 500000 --seed 1
```

Le fichier de test `data/enduro_test.h5` est fourni. Il a été produit avec `--frames 5000 --seed 777`.

**b) Tokenizer** (10 000 pas) :

```bash
NG_RUN_ROOT_DIR=results/tokenizer python scripts/train_video_tokenizer.py -- dataset=ENDURO preload_ratio=1 \
  device=cuda amp=true tf32=true compile=false use_wandb=false n_updates=10001 log_interval=1000
```

**c) Dynamique** (recette de v3 : contexte 8 avec bruit de contexte, 42 500 pas) :

```bash
NG_RUN_ROOT_DIR=results/dynamique python scripts/train_dynamics.py -- dataset=ENDURO preload_ratio=1 device=cuda \
  amp=true tf32=true compile=false use_wandb=false true_actions=true n_actions=8 context_length=8 context_noise=0.2 \
  video_tokenizer_path=checkpoints/tokenizer/video_tokenizer_step_10000 \
  embed_dim=128 hidden_dim=512 num_blocks=8 batch_size_per_gpu=64 gradient_accumulation_steps=2 \
  learning_rate=0.0005 n_updates=42501 log_interval=2500
```

- Les checkpoints sont écrits dans `results/tokenizer/video_tokenizer/checkpoints/` et `results/dynamique/dynamics/checkpoints/`.
- Le tokenizer entraîné en b) remplace celui fourni : mettre son chemin dans `video_tokenizer_path=` de l'étape c), et dans `--tokenizer` du jeu ou `$TOK` des inférences.
- On utilise le nouveau modèle de dynamique avec `--dynamics` (jeu) ou `$DYN` (inférences).
- Pour reprendre un entraînement interrompu : ajouter `checkpoint=<dossier du checkpoint>`.
- Sur un GPU sans bfloat16 (antérieur à la génération Ampere), remplacer `amp=true tf32=true` par `amp=false tf32=false`.
- Si la mémoire manque, réduire `batch_size_per_gpu` (en augmentant `gradient_accumulation_steps` d'autant) ou `preload_ratio` (fraction des données chargées en RAM).

## Résultats déjà obtenus (`resultats/`)

| Dossier | Contenu |
|---|---|
| `01_tokenizer` | Reconstructions (erreur de test 0,0018). |
| `02_dynamique_v1` | Premier modèle avec vraies commandes : tests du volant, démos, 9 commandes, effet des réglages de génération. |
| `03_dynamique_v2` | Contexte 8, étape 27 500 : comparaison avec v1. Le contexte long produit des images bruitées. |
| `04_dynamique_v3` | **Meilleur modèle.** Erreur 0,0079 sur 10 pas (v1 : 0,0092). Volant gauche +6,9 px, tout droit +0,7 px, droite −7,5 px. Le contexte 7 reste bruité : on utilise 3 images de contexte et 4 étapes de génération. |
| `05_attaque_pgd` | Perturbation invisible (8/255) re-calculée à chaque pas : elle annule le virage à droite (score « gauche » 0,66, contre 0,18 pour un bruit aléatoire de même taille). Calculée une seule fois au départ, elle s'efface en 10 pas. |
| `06_attribution` | Le modèle regarde surtout l'horizon et la voiture du joueur. Une attaque limitée aux 10 % de pixels les plus importants inverse le virage. |
| `07_tracage_causal` | Le volant est lu surtout par le bloc 2 ; l'attaque atteint la prédiction au bloc 4. Le tokenizer change 67 % des jetons sous un bruit de ±8/255. |

Chaque dossier contient un `resultats.txt` ou un fichier texte de tests, et les images correspondantes. Les grilles « volant » montrent dans l'ordre : dernière image réelle, gauche, tout droit, droite.

La majorité des scripts ont été développés à l'aide de Claude Opus 5.5.
