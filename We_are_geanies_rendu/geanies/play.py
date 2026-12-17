"""Jouer dans le monde appris. On part d'une vraie image, on choisit une action au clavier,
la dynamics génère l'image suivante par MaskGIT (25 passes), le tokenizer la décode.
"""
import argparse
import math

import torch

from geanies.dynamics import Dynamics
from geanies.pretokenize import TokenClips
from geanies.tokenizer import Tokenizer
from geanies.train import autocast, load, setup


@torch.no_grad()
def maskgit_sample(model, tokens, actions, steps=25, temperature=1.0):
    """Remplit la dernière image de `tokens` [B, T, P] (entièrement [MASK]) en `steps` passes (MaskGIT).
    À chaque passe : un token tiré pour chaque case masquée, on garde les plus sûrs, on remasque le reste.
    Planning cosinus (Chang et al., 2022) : après la passe i, il reste P·cos(π/2 · i/steps) cases masquées."""
    x = tokens.clone()
    P = x.shape[2]
    for i in range(1, steps + 1):
        with autocast(x.device.type):
            logits = model(x, actions)[:, -1].float()  # [B, P, 1000]
        probs = torch.softmax(logits / max(temperature, 1e-4), -1)  # 0 ≈ toujours le plus probable
        sampled = torch.multinomial(probs.flatten(0, 1), 1).view(probs.shape[:2])
        conf = probs.gather(-1, sampled[..., None]).squeeze(-1)
        unknown = x[:, -1] == model.mask_id
        sampled = torch.where(unknown, sampled, x[:, -1])  # les cases déjà fixées ne changent plus
        conf = torch.where(unknown, conf, torch.inf)
        n_masked = math.floor(P * math.cos(math.pi / 2 * i / steps))
        if n_masked > 0:
            remask = conf.argsort(-1)[:, :n_masked]  # les moins sûrs
            sampled.scatter_(1, remask, model.mask_id)
        x[:, -1] = sampled
    return x[:, -1]


class World:
    """Le monde jouable : historique de tokens et d'actions, fenêtre glissante de T images."""

    def __init__(self, dynamics, tokenizer, start_tokens, start_actions=None, steps=25, temperature=1.0):
        self.dyn, self.tok, self.steps, self.temperature = dynamics, tokenizer, steps, temperature
        self.T = dynamics.transformer.pos_t.shape[0]
        self.tokens = start_tokens  # [1, c, P]
        self.actions = start_actions if start_actions is not None else start_tokens.new_zeros(1, start_tokens.shape[1] - 1)

    def step(self, action):  # action : entier, ou None pour une dynamics sans action -> nouvelle image [3, H, W]
        if action is not None:
            self.actions = torch.cat([self.actions, self.actions.new_tensor([[action]])], 1)
        ctx = self.tokens[:, -(self.T - 1):]  # au plus T-1 images passées, comme à l'entraînement
        x = torch.cat([ctx, torch.full_like(ctx[:, :1], self.dyn.mask_id)], 1)
        a = None if action is None else self.actions[:, -(x.shape[1] - 1):]
        new = maskgit_sample(self.dyn, x, a, self.steps, self.temperature)
        self.tokens = torch.cat([self.tokens, new[:, None]], 1)
        return self.frame()

    @torch.no_grad()
    def frame(self):  # décode la dernière image, avec les T-1 précédentes comme contexte (décodeur causal)
        with autocast(self.tokens.device.type):
            img = self.tok.from_tokens(self.tokens[:, -self.T:])[0, -1].float()
        return ((img.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()


ARROWS = ["up", "down", "left", "right"]  # ordre des actions du carré (data.SQUARE_ACTIONS)


def keyboard(world, mode, n_actions, arrows=None):
    """Fenêtre matplotlib : une touche = une action = une nouvelle image.
    arrows : actions latentes branchées sur ↑ ↓ ← → (choisies après coup, en regardant ce que fait chaque action)."""
    import matplotlib.pyplot as plt

    for k in plt.rcParams:  # les flèches servent au jeu, pas à la navigation de matplotlib
        if k.startswith("keymap.") and k != "keymap.quit":
            plt.rcParams[k] = []
    if mode == "real" and n_actions == 4:
        keys = {k: i for i, k in enumerate(ARROWS)}
        help_ = "flèches = vrais boutons du carré"
    elif mode == "real":
        keys = {" ": 0, "up": 1, "down": 2}
        help_ = "espace = rien, ↑ = haut, ↓ = bas"
    elif mode == "latent":
        keys = {str(k): k for k in range(n_actions)}
        help_ = f"touches 0 à {n_actions - 1} = actions latentes"
        if arrows:
            keys.update(zip(ARROWS, arrows))
            help_ += "\n" + ", ".join(f"{k} = {a}" for k, a in zip("↑↓←→", arrows))
    else:
        keys, help_ = None, "n'importe quelle touche = image suivante"
    fig, ax = plt.subplots(figsize=(5, 5.4))
    im = ax.imshow(world.frame(), interpolation="nearest")
    ax.axis("off")
    ax.set_title(f"{help_}\nq = quitter", fontsize=9)

    def on_key(event):
        if keys is not None and event.key not in keys:
            return
        action = None if keys is None else keys[event.key]
        im.set_data(world.step(action))
        ax.set_title(f"{help_}\nimage {world.tokens.shape[1]}, action {event.key}", fontsize=9)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dynamics", default="runs/dynamics/model.pt")
    p.add_argument("--tokenizer", default="runs/tokenizer/model.pt")
    p.add_argument("--tokens", default="data/pong_tokens.h5", help="d'où viennent les images de départ")
    p.add_argument("--actions", choices=["latent", "real", "none"], default="latent",
                   help="les actions avec lesquelles la dynamics a été entraînée")
    p.add_argument("--context", type=int, default=1, help="nombre de vraies images de départ (Genie : 1)")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arrows", type=int, nargs=4, default=None, help="actions latentes pour ↑ ↓ ← → (ex. carré : 3 1 2 0)")
    args = p.parse_args()

    device = setup(args.seed)
    dyn = load(Dynamics, args.dynamics, device).eval()
    tok = load(Tokenizer, args.tokenizer, device).eval()
    clips = TokenClips(args.tokens, device)
    tokens, real, _, latent = clips.sample(1)
    c = args.context
    start_actions = {"latent": latent, "real": real, "none": None}[args.actions]
    start_actions = None if start_actions is None else start_actions[:, : c - 1]
    world = World(dyn, tok, tokens[:, :c], start_actions, args.steps, args.temperature)
    keyboard(world, args.actions, dyn.no_action, args.arrows)


if __name__ == "__main__":
    main()
