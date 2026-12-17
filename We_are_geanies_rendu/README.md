# Réimplémentation de Genie : Pong et carré

Les trois modules de Genie (Bruce et al., 2024) : tokenizer vidéo, modèle d'actions latentes (LAM), dynamique MaskGIT.

- `geanies/` : le code ; `tests/` : les tests.
- `data/` : les données (100 000 images par jeu, 64×64). Elles ont été générées par `geanies.data` (graine 0), et une nouvelle génération les redonne à l'identique.
- `runs/` : les poids entraînés, pour Pong et pour le carré (tokenizer, LAM, dynamique).

## Installation

Il faut Python 3.12, [uv](https://docs.astral.sh/uv/) et un GPU NVIDIA (PyTorch CUDA 12.6).

```bash
uv sync
uv run pytest -q tests
```

## Utiliser les poids fournis

Commencez par calculer les tokens et les actions latentes de chaque jeu (environ 2 min chacun) :

```bash
uv run python -m geanies.pretokenize --tokenizer runs/pong/tokenizer/model.pt --data data/pong.h5
uv run python -m geanies.precompute_actions --lam runs/pong/lam/model.pt --tokens data/pong_tokens.h5

uv run python -m geanies.pretokenize --tokenizer runs/square/tokenizer/model.pt --data data/square8.h5
uv run python -m geanies.precompute_actions --lam runs/square/lam/model.pt --tokens data/square8_tokens.h5
```

Jouer : les flèches du clavier commandent le jeu, et `--arrows` associe chaque flèche (↑ ↓ ← →) à une action latente.

```bash
uv run python -m geanies.play --dynamics runs/pong/dynamics/model.pt --tokenizer runs/pong/tokenizer/model.pt --tokens data/pong_tokens.h5 --arrows 1 2 3 0 --temperature 0
uv run python -m geanies.play --dynamics runs/square/dynamics/model.pt --tokenizer runs/square/tokenizer/model.pt --tokens data/square8_tokens.h5 --arrows 3 0 1 2 --temperature 0
```

Évaluer (PSNR, Δ4PSNR, effet de chaque action) :

```bash
uv run python -m geanies.evaluate --dynamics runs/pong/dynamics/model.pt --tokenizer runs/pong/tokenizer/model.pt --tokens data/pong_tokens.h5 --run runs/pong/eval
uv run python -m geanies.evaluate --dynamics runs/square/dynamics/model.pt --tokenizer runs/square/tokenizer/model.pt --tokens data/square8_tokens.h5 --run runs/square/eval
```

## Tout réentraîner

Les poids réentraînés vont dans `runs/*_new`, pour ne pas écraser ceux qui sont fournis. Les données se régénèrent avec `geanies.data`, par exemple `--game Pong --out data/pong.h5`.

Pong (tokenizer 47 min, LAM 18 min, dynamique 1 h sur une RTX 3060 Ti) :

```bash
uv run python -m geanies.tokenizer --data data/pong.h5 --run runs/pong_new/tokenizer --compile
uv run python -m geanies.pretokenize --tokenizer runs/pong_new/tokenizer/model.pt --data data/pong.h5
uv run python -m geanies.lam --data data/pong.h5 --seed 1 --run runs/pong_new/lam --compile
uv run python -m geanies.precompute_actions --lam runs/pong_new/lam/model.pt --tokens data/pong_tokens.h5
uv run python -m geanies.dynamics --tokens data/pong_tokens.h5 --tokenizer runs/pong_new/tokenizer/model.pt --run runs/pong_new/dynamics --compile
```

Carré (le tokenizer est appris sur le carré à 4 px par pas, puis réutilisé à 8 px par pas) :

```bash
uv run python -m geanies.tokenizer --data data/square.h5 --steps 5000 --run runs/square_new/tokenizer --compile
uv run python -m geanies.pretokenize --tokenizer runs/square_new/tokenizer/model.pt --data data/square8.h5
uv run python -m geanies.lam --data data/square8.h5 --seed 1 --run runs/square_new/lam --compile
uv run python -m geanies.precompute_actions --lam runs/square_new/lam/model.pt --tokens data/square8_tokens.h5
uv run python -m geanies.dynamics --tokens data/square8_tokens.h5 --tokenizer runs/square_new/tokenizer/model.pt --steps 10000 --run runs/square_new/dynamics --compile
```

Les poids réentraînés peuvent différer un peu de ceux fournis, car le GPU n'est pas parfaitement déterministe. Le LAM est le module le plus sensible : sa graine change nettement les actions qu'il trouve.
