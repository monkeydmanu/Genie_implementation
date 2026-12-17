"""Données : Pong (Atari, émulateur ALE) joué par un joueur automatique, ou jeux du carré ; on garde les vraies actions.

Ces vraies actions ne servent jamais à l'entraînement (Genie apprend sans labels).
Elles servent seulement à évaluer le LAM et à mesurer la contrôlabilité.
"""
import argparse
import os

import h5py
import numpy as np
import torch
from PIL import Image

# Rangées de pixels à garder (on retire le score) et actions utiles par jeu.
CROPS = {"Pong": (34, 194)}
ACTIONS = {"Pong": [0, 2, 3]}  # NOOP, HAUT, BAS
BALL, PADDLE = [236, 236, 236], [92, 186, 92]  # couleurs exactes dans l'image Pong de l'émulateur


def pong_track(obs):
    """Action (indice dans ACTIONS['Pong']) qui rapproche notre raquette (verte, à droite) de la balle."""
    field = obs[34:194]
    ball = np.nonzero(np.all(field == BALL, -1).any(1))[0]
    paddle = np.nonzero(np.all(field[:, 140:144] == PADDLE, -1).any(1))[0]
    if len(ball) == 0 or len(paddle) == 0:
        return 0  # pas de balle (temps mort après un point) : on ne bouge pas
    dy = ball.mean() - paddle.mean()
    return 0 if abs(dy) < 4 else (1 if dy < 0 else 2)


# Jeux synthétiques (pour vérifier le LAM sur un cas où l'action se voit sans ambiguïté)
SQUARE_BG, SQUARE, SQUARE_BALL = (20, 30, 70), (220, 60, 60), (240, 240, 240)
SQUARE_ACTIONS = ["haut", "bas", "gauche", "droite"]


def generate_square(steps, out, ball=False, size=64, side=8, speed=4, episode_len=1000, seed=0):
    """« Carré » : un carré rouge que le joueur déplace de `speed` pixels par pas (haut, bas, gauche, droite),
    action tirée au hasard à chaque pas, donc impossible à deviner à partir des images passées.
    Le terrain est un tore (le carré qui sort d'un côté rentre de l'autre) : chaque action produit toujours
    un déplacement visible, sans cas « bloqué contre un bord ».
    ball=True (« carré + balle ») : une balle 4x4 rebondit seule sur les bords, sans lien avec les actions.
    Le LAM doit alors séparer ce que fait l'action (le carré) de ce que fait le monde (la balle)."""
    rng = np.random.default_rng(seed)
    moves = np.array([[0, -speed], [0, speed], [-speed, 0], [speed, 0]])  # (dx, dy) ; y vers le bas
    frames = np.empty((steps, size, size, 3), np.uint8)
    acts = rng.integers(4, size=steps)
    episode = np.arange(steps) // episode_len
    for i in range(steps):
        if i % episode_len == 0:  # nouvel épisode : positions et vitesse au hasard
            pos = rng.integers(0, size, 2)
            bpos = rng.uniform(0, size - 4, 2)
            bvel = rng.choice([-3, -2, 2, 3], 2).astype(float)
        img = np.empty((size, size, 3), np.uint8)
        img[:] = SQUARE_BG
        rows, cols = (pos[1] + np.arange(side)) % size, (pos[0] + np.arange(side)) % size
        img[np.ix_(rows, cols)] = SQUARE
        if ball:
            bx, by = bpos.astype(int)
            img[by : by + 4, bx : bx + 4] = SQUARE_BALL
            bpos += bvel
            for d in range(2):  # rebond sur les bords
                if bpos[d] < 0 or bpos[d] > size - 4:
                    bvel[d] = -bvel[d]
                    bpos[d] = np.clip(bpos[d], 0, size - 4)
        frames[i] = img
        pos = (pos + moves[acts[i]]) % size  # acts[i] = action jouée juste après frames[i]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with h5py.File(out, "w") as f:
        f["frames"], f["actions"], f["episode"] = frames, acts, episode
        f.attrs["n_actions"], f.attrs["game"] = 4, "SquareBall" if ball else "Square"
    print(f"{steps} frames, {episode[-1] + 1} épisodes, carré{' + balle' if ball else ''} -> {out}")


def generate(game, steps, out, size=64, p_change=0.2, p_random=0.3, seed=0):
    """Pong : la raquette suit la balle, sauf pendant des passages aléatoires (proportion p_random).
    Les autres jeux : actions aléatoires. Dans les deux cas, un mode dure ~1/p_change pas
    (une action isolée serait presque invisible à cause de l'inertie)."""
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    # sticky actions désactivées : l'action enregistrée est exactement celle jouée
    env = gym.make(f"ALE/{game}-v5", repeat_action_probability=0.0)
    actions = ACTIONS.get(game, list(range(env.action_space.n)))
    top, bottom = CROPS.get(game, (0, None))
    rng = np.random.default_rng(seed)

    frames = np.empty((steps, size, size, 3), np.uint8)
    acts = np.empty(steps, np.int64)  # acts[i] = action jouée juste après frames[i]
    episode = np.empty(steps, np.int64)
    obs, _ = env.reset(seed=seed)
    track = game == "Pong"
    a, ep, n_ball, n_random = 0, 0, 0, 0
    random_mode = not track
    for i in range(steps):
        frames[i] = np.asarray(Image.fromarray(obs[top:bottom]).resize((size, size), Image.BILINEAR))
        if track:
            n_ball += bool(np.all(obs[34:194] == BALL, -1).any())
        if rng.random() < p_change:  # changement de mode / d'action aléatoire
            random_mode = not track or rng.random() < p_random
            a = int(rng.integers(len(actions)))
        if not random_mode:
            a = pong_track(obs)
        n_random += random_mode
        acts[i], episode[i] = a, ep
        obs, _, term, trunc, _ = env.step(actions[a])
        if term or trunc:
            obs, _ = env.reset()
            ep += 1
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with h5py.File(out, "w") as f:
        f["frames"], f["actions"], f["episode"] = frames, acts, episode
        f.attrs["n_actions"], f.attrs["game"] = len(actions), game
    print(f"{steps} frames, {ep + 1} épisodes, {n_random / steps:.0%} des pas en mode aléatoire -> {out}")
    if track:
        print(f"balle visible dans {n_ball / steps:.1%} des frames")


class Clips:
    """Tout le dataset sur le GPU (~1,2 Go pour 100k frames 64x64), tirage de clips sans DataLoader."""

    def __init__(self, path, T, device="cuda"):
        with h5py.File(path) as f:
            self.frames = torch.from_numpy(f["frames"][:]).to(device)  # [N, H, W, C] uint8
            self.actions = torch.from_numpy(f["actions"][:]).to(device)
            episode = torch.from_numpy(f["episode"][:])
            self.n_actions = int(f.attrs["n_actions"])
        n = len(episode)
        # un clip ne doit pas chevaucher deux épisodes
        self.starts = torch.nonzero(episode[: n - T + 1] == episode[T - 1 :]).squeeze(1).to(device)
        self.T = T

    def sample(self, B):
        return self.clip(self.starts[torch.randint(len(self.starts), (B,), device=self.starts.device)])

    def clip(self, starts):  # indices de première image [B] -> images et vraies actions des clips
        idx = starts[:, None] + torch.arange(self.T, device=starts.device)  # [B, T]
        x = self.frames[idx].permute(0, 1, 4, 2, 3).float() / 127.5 - 1  # [B, T, C, H, W] dans [-1, 1]
        return x, self.actions[idx]  # actions [B, T]


def show(path, n=4, T=8):
    import matplotlib.pyplot as plt

    clips = Clips(path, T, device="cpu")
    x, a = clips.sample(n)
    names = ["rien", "haut", "bas"] if clips.n_actions == 3 else SQUARE_ACTIONS if clips.n_actions == 4 else [str(k) for k in range(clips.n_actions)]
    fig, axes = plt.subplots(n, T, figsize=(T * 1.5, n * 1.6))
    fig.suptitle("Sous chaque image : l'action qui l'a produite (jouée après l'image précédente)", fontsize=10)
    for i in range(n):
        for t in range(T):
            axes[i, t].imshow((x[i, t].permute(1, 2, 0) + 1) / 2)
            axes[i, t].set_title("début" if t == 0 else names[a[i, t - 1]], fontsize=8)
            axes[i, t].axis("off")
    out = path.replace(".h5", ".png")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print(f"{len(clips.starts)} clips possibles, aperçu -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--game", default="Pong")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--out", default=None)
    p.add_argument("--speed", type=int, default=4, help="Carré : pixels par pas")
    p.add_argument("--show", default=None, help="chemin d'un .h5 à visualiser")
    args = p.parse_args()
    out = args.out or f"data/{args.game.lower()}.h5"
    if args.show:
        show(args.show)
    elif args.game in ("Square", "SquareBall"):
        generate_square(args.steps, out, ball=args.game == "SquareBall", speed=args.speed)
    else:
        generate(args.game, args.steps, out)
