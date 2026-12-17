"""Annoter tout le dataset avec les actions latentes du LAM gelé.

Les actions sont ajoutées au fichier de tokens (geanies.pretokenize), pour les mêmes clips (mêmes `starts`) :
latent_actions[s] = les T-1 actions du clip s. Le LAM est causal, donc comme pour les tokens on stocke
clip par clip. Affiche aussi le bilan du LAM sur tout le dataset (matrice de confusion, pureté).
"""
import argparse

import h5py
import numpy as np
import torch

from geanies.data import Clips
from geanies.lam import LAM
from geanies.train import autocast, load, setup


@torch.no_grad()
def precompute_actions(lam, tokens, batch=256, device="cuda"):
    model = load(LAM, lam, device).eval()
    with h5py.File(tokens) as f:
        starts, real, frames = torch.from_numpy(f["starts"][:]).to(device), f["actions"][:], f.attrs["frames"]
        T = f["tokens"].shape[1]
    assert model.encoder.pos_t.shape[0] == T, "le LAM et le tokenizer doivent avoir le même nombre d'images par clip"
    clips = Clips(frames, T, device)
    latent = np.empty((len(starts), T - 1), np.int8)
    for i in range(0, len(starts), batch):
        x, _ = clips.clip(starts[i : i + batch])
        with autocast(device):
            q = model.encode(x)[1]
        latent[i : i + batch] = model.fsq.to_indices(q.float()).cpu().numpy()
    with h5py.File(tokens, "a") as f:
        if "latent_actions" in f:
            del f["latent_actions"]
        f["latent_actions"] = latent
        f.attrs["n_latent_actions"], f.attrs["lam"] = model.fsq.codebook_size, lam

    # bilan sur tout le dataset : l'action latente t correspond à la vraie action real[:, t]
    n, k = model.fsq.codebook_size, int(real.max()) + 1
    conf = np.zeros((n, k), np.int64)
    np.add.at(conf, (latent.ravel(), real[:, :-1].ravel()), 1)
    print(f"{len(starts)} clips annotés -> {tokens}")
    print("répartition des actions latentes :", np.round(conf.sum(1) / conf.sum(), 3))
    print("matrice de confusion (lignes : actions latentes ; colonnes : vraies actions)")
    print(conf)
    print(f"pureté {conf.max(1).sum() / conf.sum():.3f} (hasard : {conf.sum(0).max() / conf.sum():.3f})")
    return conf


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lam", default="runs/lam/model.pt")
    p.add_argument("--tokens", default="data/pong_tokens.h5")
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    precompute_actions(args.lam, args.tokens, args.batch, setup())
