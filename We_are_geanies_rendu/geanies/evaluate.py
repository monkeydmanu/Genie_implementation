"""Évaluation du monde appris.

À partir de la 1re vraie image de N clips, on génère les images 2 à T (MaskGIT) et on les compare aux vraies :
- PSNR globale et sur les pixels qui bougent, à chaque horizon, et plafond du tokenizer ;
- ΔtPSNR de Genie (actions inférées vs actions au hasard), et version « actions mélangées entre clips » ;
- effet de chaque bouton : déplacement des raquettes verte (contrôlée) et orange (IA du jeu).
"""
import argparse
import csv
import os

import h5py
import torch

from geanies.data import Clips
from geanies.dynamics import Dynamics
from geanies.play import maskgit_sample
from geanies.pretokenize import TokenClips
from geanies.tokenizer import Tokenizer
from geanies.train import autocast, load, setup

GREEN, ORANGE, BACKGROUND = (92, 186, 92), (213, 130, 74), (144, 72, 17)  # couleurs Pong en 64x64
GREEN_COLS, ORANGE_COLS = slice(55, 58), slice(6, 9)  # colonnes mesurées sur les vraies images (56 et 7)


@torch.no_grad()
def generate(dyn, tok, start, actions, n_frames, steps=25, temperature=1.0):
    """start [N, 1, P] tokens de la 1re image, actions [N, ≥n_frames-1] ou None -> images [N, n_frames, 3, H, W]."""
    seq = start
    for t in range(1, n_frames):
        x = torch.cat([seq, torch.full_like(seq[:, :1], dyn.mask_id)], 1)
        new = maskgit_sample(dyn, x, None if actions is None else actions[:, :t], steps, temperature)
        seq = torch.cat([seq, new[:, None]], 1)
    with autocast(seq.device.type):
        return tok.from_tokens(seq).float().clamp(-1, 1)


def psnr_per_frame(pred, real):
    """PSNR globale et sur les pixels qui bougent (entre deux vraies images), pour chaque image [T]."""
    err = (pred - real).pow(2)
    glob = 10 * torch.log10(4 / err.mean((0, 2, 3, 4)))
    moving = torch.zeros_like(real[:, :, :1], dtype=torch.bool)
    moving[:, 1:] = (real[:, 1:] - real[:, :-1]).abs().amax(2, keepdim=True) > 0.1
    mov = 10 * torch.log10(4 * moving.sum((0, 2, 3, 4)) * 3 / ((err * moving).sum((0, 2, 3, 4)) + 1e-12))
    return glob, mov


def paddle_y(img, color, cols):
    """Hauteur moyenne (en pixels, 0 = haut) des pixels plus proches de `color` que du fond, dans les colonnes `cols`.
    img [N, 3, H, W] dans [-1, 1] -> [N] (nan si aucun pixel)."""
    band = (img[..., cols] + 1) * 127.5  # [N, 3, H, c]
    c, bg = (torch.tensor(v, dtype=band.dtype, device=band.device)[:, None, None] for v in (color, BACKGROUND))
    hit = ((band - c).abs().sum(1) < (band - bg).abs().sum(1)).float()  # [N, H, c]
    rows = torch.arange(img.shape[2], device=img.device, dtype=band.dtype)[:, None]
    return (hit * rows).sum((1, 2)) / hit.sum((1, 2))  # nan si 0 / 0


def paddle_moves(frames, k=4):
    """Déplacement moyen (pixels, + = vers le bas) des raquettes entre l'image 1 et l'image 1+k."""
    out = []
    for color, cols in ((GREEN, GREEN_COLS), (ORANGE, ORANGE_COLS)):
        d = paddle_y(frames[:, k], color, cols) - paddle_y(frames[:, 0], color, cols)
        out.append(d.nanmean().item())
    return out


def square_xy(img):
    """Jeux du carré : position (x, y) du carré rouge, moyenne circulaire (le terrain est un tore, un carré
    à cheval sur le bord est coupé en deux). img [N, 3, H, W] dans [-1, 1] -> [N, 2] (nan si aucun pixel)."""
    from geanies.data import SQUARE, SQUARE_BG

    px = (img + 1) * 127.5
    c, bg = (torch.tensor(v, dtype=px.dtype, device=px.device)[:, None, None] for v in (SQUARE, SQUARE_BG))
    hit = ((px - c).abs().sum(1) < (px - bg).abs().sum(1)).float()  # [N, H, W]
    size = img.shape[-1]
    ang = torch.arange(size, device=img.device, dtype=px.dtype) * 2 * torch.pi / size
    out = []
    for w in (hit.sum(1), hit.sum(2)):  # poids par colonne (x), puis par ligne (y)
        a = torch.atan2((w * ang.sin()).sum(1), (w * ang.cos()).sum(1))
        out.append(torch.where(w.sum(1) > 0, a * size / (2 * torch.pi), torch.nan))
    return torch.stack(out, 1)


def square_moves(frames, k=4):
    """Déplacement moyen du carré (dx, dy en pixels, + = droite / bas) entre l'image 1 et l'image 1+k,
    en suivant pas à pas pour ne pas confondre un tour du tore avec un retour en arrière."""
    size = frames.shape[-1]
    total = 0
    for t in range(k):
        d = square_xy(frames[:, t + 1]) - square_xy(frames[:, t])
        total = total + (d + size / 2) % size - size / 2
    return total.nanmean(0).tolist()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dynamics", default="runs/dynamics/model.pt")
    p.add_argument("--tokenizer", default="runs/tokenizer/model.pt")
    p.add_argument("--tokens", default="data/pong_tokens.h5")
    p.add_argument("--actions", choices=["latent", "real", "none"], default="latent",
                   help="les actions avec lesquelles la dynamics a été entraînée")
    p.add_argument("--run", default="runs/eval/latent")
    p.add_argument("--n", type=int, default=64, help="nombre de clips")
    p.add_argument("--t", type=int, default=4, help="horizon du ΔtPSNR (Genie : 4)")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = setup(args.seed)
    os.makedirs(args.run, exist_ok=True)
    dyn = load(Dynamics, args.dynamics, device).eval()
    tok = load(Tokenizer, args.tokenizer, device).eval()
    tc = TokenClips(args.tokens, device)
    tokens, real_actions, starts, latent = tc.sample(args.n)
    T = tokens.shape[1]
    with h5py.File(args.tokens) as f:
        frames_path = f.attrs["frames"]
    with h5py.File(frames_path) as f:
        game = f.attrs.get("game", "Pong")
    square = game in ("Square", "SquareBall")
    measure = square_moves if square else paddle_moves
    x = Clips(frames_path, T, device).clip(starts)[0]  # vraies images [N, T, 3, H, W]
    gen = lambda a: generate(dyn, tok, tokens[:, :1], a, T, args.steps, args.temperature)

    # 1. PSNR à chaque horizon : plafond du tokenizer, actions inférées, au hasard (Genie), mélangées
    with autocast(device):
        recon = tok.from_tokens(tokens).float().clamp(-1, 1)
    conditions = {"tokenizer": recon}
    if args.actions == "none":
        conditions["sans action"] = gen(None)
    else:
        inferred = latent if args.actions == "latent" else real_actions[:, :-1]
        assert inferred is not None, "pas d'actions latentes : lancer geanies.precompute_actions"
        conditions["inférées"] = gen(inferred)
        conditions["hasard"] = gen(torch.randint(dyn.no_action, inferred.shape, device=device))
        conditions["mélangées"] = gen(inferred[torch.randperm(args.n, device=device)])
    rows = []
    for name, pred in conditions.items():
        glob, mov = psnr_per_frame(pred, x)
        for t in range(1, T):
            rows.append(dict(condition=name, horizon=t, psnr=glob[t].item(), psnr_moving=mov[t].item()))
    with open(os.path.join(args.run, "psnr.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    get = lambda c, t, k="psnr": next(r[k] for r in rows if r["condition"] == c and r["horizon"] == t)
    print(f"PSNR (dB) après t images générées, {args.n} clips. Plafond = tokenizer seul.")
    print("t   " + "  ".join(f"{c:>12}" for c in conditions))
    for t in range(1, T):
        print(f"{t:<4}" + "  ".join(f"{get(c, t):6.2f}/{get(c, t, 'psnr_moving'):5.2f}" for c in conditions))
    print("(globale / pixels qui bougent)")
    if args.actions != "none":
        t = args.t
        print(f"Δ{t}PSNR Genie (inférées − hasard) : {get('inférées', t) - get('hasard', t):.2f} dB ; "
              f"inférées − mélangées : {get('inférées', t) - get('mélangées', t):.2f} dB")

    # 2. effet de chaque bouton, répété 4 fois, et la même mesure sur les vraies images comme référence
    k = min(4, T - 1)
    moves = []
    if square:
        print(f"\nDéplacement moyen du carré après {k} pas (pixels sur 64, + = vers la droite / le bas)")
        print("action             dx       dy")
    else:
        print(f"\nDéplacement moyen des raquettes après {k} pas (pixels sur 64, + = vers le bas)")
        print("action          verte   orange")
    gm, om = measure(x, k)
    print(f"{'vraies images':<14}{gm:7.2f}  {om:7.2f}   (référence : actions variées des vrais clips)")
    actions_list = [None] if args.actions == "none" else range(dyn.no_action)
    from geanies.data import SQUARE_ACTIONS

    names = (SQUARE_ACTIONS if square else ["rien", "haut", "bas"]) if args.actions == "real" else None
    for a in actions_list:
        acts = None if a is None else torch.full((args.n, T - 1), a, device=device)
        g, o = measure(generate(dyn, tok, tokens[:, :1], acts, k + 1, args.steps, args.temperature), k)
        label = "sans action" if a is None else (names[a] if names else f"latente {a}")
        moves.append(dict(action=label, green=g, orange=o))
        print(f"{label:<14}{g:7.2f}  {o:7.2f}")
    if args.actions == "real":  # référence : vraies images des clips où la même vraie action est tenue k pas
        for a in range(len(names)):
            keep = (real_actions[:, :k] == a).all(1)
            if keep.any():
                g, o = measure(x[keep], k)
                print(f"{'vrai ' + names[a]:<14}{g:7.2f}  {o:7.2f}   ({int(keep.sum())} clips réels)")
    with open(os.path.join(args.run, "buttons.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["action", "green", "orange"])
        w.writeheader()
        w.writerows(moves)
    save_curves(rows, conditions, T, os.path.join(args.run, "psnr.png"))


def save_curves(rows, conditions, T, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title in zip(axes, ("psnr", "psnr_moving"), ("PSNR globale", "PSNR des pixels qui bougent")):
        for c in conditions:
            ax.plot(range(1, T), [r[key] for r in rows if r["condition"] == c], marker="o", label=c)
        ax.set(title=title, xlabel="images générées", ylabel="dB")
    axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
