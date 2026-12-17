"""Encoder une fois tout le dataset avec le tokenizer gelé.

Le tokenizer est causal : le token d'une image dépend des images qui la précèdent dans le clip.
On stocke donc les tokens clip par clip, pour chaque début de clip possible : tokens[s] = tokens du clip
qui commence à starts[s]. C'est exactement ce que donnerait le tokenizer à la volée .
Coût : N × T × 256 entiers sur 16 bits, environ 410 Mo pour 100 000 images et T = 8.
"""
import argparse

import h5py
import numpy as np
import torch

from geanies.data import Clips
from geanies.tokenizer import Tokenizer
from geanies.train import autocast, load, setup


@torch.no_grad()
def pretokenize(tokenizer, data, out, batch=256, device="cuda"):
    model = load(Tokenizer, tokenizer, device).eval()
    T = model.encoder.pos_t.shape[0]
    clips = Clips(data, T, device)
    S, P = len(clips.starts), model.side**2
    tokens = np.empty((S, T, P), np.int16)  # 1000 codes < 2^15
    actions = np.empty((S, T), np.int8)
    for i in range(0, S, batch):
        x, a = clips.clip(clips.starts[i : i + batch])
        with autocast(device):
            q = model.encode(x)
        tokens[i : i + batch] = model.fsq.to_indices(q.float()).cpu().numpy()
        actions[i : i + batch] = a.cpu().numpy()
    with h5py.File(out, "w") as f:
        f["tokens"], f["starts"], f["actions"] = tokens, clips.starts.cpu().numpy(), actions
        f.attrs["n_actions"], f.attrs["codebook_size"] = clips.n_actions, model.fsq.codebook_size
        f.attrs["frames"], f.attrs["tokenizer"] = data, tokenizer
    used = len(np.unique(tokens)) / model.fsq.codebook_size
    print(f"{S} clips de {T} images, {tokens.nbytes / 2**20:.0f} Mo, {used:.1%} des codes utilisés -> {out}")


class TokenClips:
    """Clips de tokens pré-calculés, tout sur le GPU, tirés comme `Clips`."""

    def __init__(self, path, device="cuda"):
        with h5py.File(path) as f:
            self.tokens = torch.from_numpy(f["tokens"][:]).to(device)  # [S, T, P] int16
            self.actions = torch.from_numpy(f["actions"][:]).long().to(device)  # vraies actions, évaluation seule
            self.starts = torch.from_numpy(f["starts"][:]).to(device)  # indice de la 1re image dans le .h5 d'images
            self.n_actions, self.codebook_size = int(f.attrs["n_actions"]), int(f.attrs["codebook_size"])
            # actions latentes du LAM, absentes tant que geanies.precompute_actions n'a pas tourné
            self.latent = torch.from_numpy(f["latent_actions"][:]).long().to(device) if "latent_actions" in f else None
            self.n_latent = int(f.attrs.get("n_latent_actions", 8))  # 8 (FSQ [2, 2, 2]) ou 4 (FSQ [2, 2])

    def sample(self, B):
        """tokens [B, T, P], vraies actions [B, T], indices de 1re image [B], actions latentes [B, T-1] ou None."""
        s = torch.randint(len(self.tokens), (B,), device=self.tokens.device)
        latent = None if self.latent is None else self.latent[s]
        return self.tokens[s].long(), self.actions[s], self.starts[s], latent


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="runs/tokenizer/model.pt")
    p.add_argument("--data", default="data/pong.h5")
    p.add_argument("--out", default=None, help="par défaut : data/<nom>_tokens.h5")
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    pretokenize(args.tokenizer, args.data, args.out or args.data.replace(".h5", "_tokens.h5"), args.batch, setup())
