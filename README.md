# Modèles du monde de type Genie

Chaque dossier contient une partie du projet :

- **`TinyWorlds/`** : démo jouable du jeu Enduro, inférences (évaluations, attaque adverse, explicabilité) et réentraînement du modèle.
- **`We_are_geanies_rendu/`** : réimplémentation de Genie sur Pong et sur un carré mobile, à tester, évaluer ou réentraîner.

L'environnement Python est commun aux deux projets. Il se trouve dans `.venv` et est décrit par `pyproject.toml` et `uv.lock`. Pour l'installer, lancer une fois :

```bash
uv sync
```

Le README de chaque dossier détaille le lancement.
