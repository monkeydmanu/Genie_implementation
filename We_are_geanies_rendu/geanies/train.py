"""Infrastructure commune aux trois entraînements : optimiseur, learning rate, journal CSV, checkpoints."""
import csv
import math
import os
import time

import torch


def setup(seed=0):
    """Choisit le GPU s'il existe, active TF32 (matmuls fp32 plus rapides sur RTX 30xx)."""
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # Windows : sinon « Δ » plante quand la sortie va dans un fichier
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return "cuda" if torch.cuda.is_available() else "cpu"


def compile_blocks(model, enabled):
    """torch.compile sur chaque STTransformer, sur place : les noms des poids (checkpoints) ne changent pas.
    Sous Windows, demande le paquet triton-windows. Mesuré : +40 % d'it/s à D = 128."""
    if enabled:
        from geanies.blocks import STTransformer
        for m in model.modules():
            if isinstance(m, STTransformer):
                m.compile()
    return model


def autocast(device):
    """bf16 sur GPU ; sur CPU on reste en fp32 (bf16 y est lent et ne sert qu'à tester)."""
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


def optimizer(model, steps, lr, warmup=0.05, min_lr=0.1, wd=1e-4, betas=(0.9, 0.9)):
    """AdamW, pas de weight decay sur les vecteurs (biais, normes, positions apprises 1D).
    Learning rate : montée linéaire sur `warmup` (part des steps), puis cosinus jusqu'à min_lr × lr.
    Défauts : betas et wd de Genie (table 8), warm-up 5 % comme TinyWorlds."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0}],
                            lr=lr, betas=betas)
    n_warm = max(1, int(warmup * steps))

    def factor(s):
        if s < n_warm:
            return (s + 1) / n_warm
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, (s - n_warm) / max(1, steps - n_warm))))
        return min_lr + (1 - min_lr) * cos

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


class Log:
    """Journal CSV (un fichier par type de ligne : run/train.csv, run/eval.csv) et affichage console."""

    def __init__(self, run):
        os.makedirs(run, exist_ok=True)
        self.run, self.t0, self.started = run, time.time(), set()

    def __call__(self, step, file="train", **values):
        row = {"step": step, "time_s": round(time.time() - self.t0, 1), **{k: float(v) for k, v in values.items()}}
        new = file not in self.started
        self.started.add(file)
        with open(os.path.join(self.run, file + ".csv"), "w" if new else "a", newline="") as f:
            w = csv.DictWriter(f, list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


def save(model, run, config, name="model.pt"):
    """Checkpoint : poids + arguments du constructeur, pour recharger sans connaître la config."""
    torch.save({"config": config, "state": model.state_dict()}, os.path.join(run, name))


def load(cls, path, device):
    ckpt = torch.load(path, map_location=device)
    model = cls(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model
