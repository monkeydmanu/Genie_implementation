"""Dynamics MaskGIT (Genie, section 2.1) : tokens des images passées + action -> tokens de l'image suivante.

Entraînement : les tokens des images 2..T sont remplacés par [MASK] avec une probabilité tirée entre 0,5 et 1,
et le modèle retrouve les tokens cachés (entropie croisée sur les positions masquées uniquement).
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from geanies.blocks import STTransformer
from geanies.pretokenize import TokenClips
from geanies.train import Log, autocast, compile_blocks, load, optimizer, save, setup


class Dynamics(nn.Module):
    """L'action a_{t-1} (qui mène à l'image t) est ajoutée à tous les tokens de l'image t (additif, Genie).
    L'image 1 reçoit l'embedding « pas d'action ». adaln=True : l'action module chaque bloc (AdaLN-Zero)."""

    def __init__(self, dim=256, heads=8, depth=8, T=8, P=256, codebook=1000, n_actions=8, adaln=False, pos="learned"):
        super().__init__()
        self.mask_id, self.no_action, self.adaln = codebook, n_actions, adaln
        self.tok_emb = nn.Embedding(codebook + 1, dim)  # +1 : le token [MASK]
        self.act_emb = nn.Embedding(n_actions + 1, dim)  # +1 : « pas d'action »
        self.transformer = STTransformer(dim, heads, depth, P, T, cond_dim=dim if adaln else None, pos=pos)
        self.head = nn.Linear(dim, codebook)

    def forward(self, tokens, actions=None):  # tokens [B, T, P] (avec mask_id), actions [B, ≥T-1] ou None -> logits [B, T, P, 1000]
        B, T, _ = tokens.shape
        a = torch.full((B, T), self.no_action, dtype=torch.long, device=tokens.device)
        if actions is not None:
            a[:, 1:] = actions[:, : T - 1]
        e = self.act_emb(a)  # [B, T, D]
        h = self.tok_emb(tokens)
        h = self.transformer(h, cond=e) if self.adaln else self.transformer(h + e[:, :, None])
        return self.head(h)


def mask_tokens(tokens, mask_id, clean_past=0.0):
    """Taux tiré uniformément dans [0,5 ; 1] pour chaque clip ; l'image 1 n'est jamais masquée (Genie).
    clean_past : pour cette part des clips, les images avant une coupure tirée au hasard restent
    intactes, comme en génération où le passé est connu et seule l'image suivante est masquée."""
    B, T, P = tokens.shape
    rate = 0.5 + 0.5 * torch.rand(B, 1, 1, device=tokens.device)
    mask = torch.rand(B, T, P, device=tokens.device) < rate
    mask[:, 0] = False
    if clean_past > 0:
        cut = torch.randint(1, T, (B, 1), device=tokens.device)  # 1re image masquée
        before = torch.arange(T, device=tokens.device)[None] < cut  # [B, T]
        mask &= ~(before & (torch.rand(B, 1, device=tokens.device) < clean_past))[:, :, None]
    return torch.where(mask, mask_id, tokens), mask


def get_actions(batch, mode):
    """Actions de transition [B, T-1] selon le mode : latentes (LAM), vraies (comparaison) ou aucune."""
    tokens, real, _, latent = batch
    if mode == "latent":
        assert latent is not None, "lancer d'abord geanies.precompute_actions"
        return latent
    return real[:, :-1] if mode == "real" else None  # vraie action t = jouée juste après l'image t


@torch.no_grad()
def evaluate(model, clips, mode, n_batches=10, B=32, device="cuda"):
    """Image T entièrement masquée, images 1..T-1 vraies (situation de génération), prédiction en une passe.
    Précision sur tous les tokens et sur ceux qui changent depuis l'image T-1, avec les bonnes actions
    puis avec les actions d'autres clips du batch (l'écart mesure si les actions servent)."""
    model.eval()
    s = dict(acc=0.0, acc_changed=0.0, acc_shuffled=0.0, acc_changed_shuffled=0.0, copy_baseline=0.0)
    for _ in range(n_batches):
        batch = clips.sample(B)
        tokens, actions = batch[0], get_actions(batch, mode)
        x = tokens.clone()
        x[:, -1] = model.mask_id
        changed = tokens[:, -1] != tokens[:, -2]
        s["copy_baseline"] += (~changed).float().mean()  # recopier l'image T-1
        for suffix, a in (("", actions), ("_shuffled", None if actions is None else actions[torch.randperm(B, device=device)])):
            with autocast(device):
                pred = model(x, a)[:, -1].argmax(-1)
            ok = pred == tokens[:, -1]
            s["acc" + suffix] += ok.float().mean()
            s["acc_changed" + suffix] += ok[changed].float().mean() if changed.any() else 0.0
    model.train()
    return {k: float(v) / n_batches for k, v in s.items()}


@torch.no_grad()
def save_prediction(model, tokenizer, clips, mode, path, device):
    """Pour 4 clips : vraie image T (haut) et image T prédite en une passe à partir des vraies images 1..T-1 (bas)."""
    import matplotlib.pyplot as plt

    batch = clips.sample(4)
    tokens, actions = batch[0], get_actions(batch, mode)
    x = tokens.clone()
    x[:, -1] = model.mask_id
    with autocast(device):
        x[:, -1] = model(x, actions)[:, -1].argmax(-1)
        real = tokenizer.from_tokens(tokens)[:, -1].float().clamp(-1, 1)
        pred = tokenizer.from_tokens(x)[:, -1].float().clamp(-1, 1)
    fig, axes = plt.subplots(2, 4, figsize=(6, 3.2))
    for i in range(4):
        for row, img in enumerate((real[i], pred[i])):
            axes[row, i].imshow(((img.permute(1, 2, 0) + 1) / 2).cpu())
            axes[row, i].axis("off")
    axes[0, 0].set_title("vraie image T", fontsize=8, loc="left")
    axes[1, 0].set_title("prédite", fontsize=8, loc="left")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="data/pong_tokens.h5")
    p.add_argument("--tokenizer", default="runs/tokenizer/model.pt", help="pour décoder les prédictions en images")
    p.add_argument("--run", default="runs/dynamics")
    p.add_argument("--actions", choices=["latent", "real", "none"], default="latent")
    p.add_argument("--adaln", action="store_true", help="AdaLN-Zero au lieu de l'action additive")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--pos", choices=["learned", "sincos"], default="sincos", help="positions spatiales : 2D fixes ou apprises (Genie : learned)")
    p.add_argument("--clean_past", type=float, default=0.5, help="part des clips au passé intact (Genie : 0)")
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--compile", action="store_true", help="torch.compile des transformers (triton-windows sous Windows)")
    args = p.parse_args()

    device = setup()
    clips = TokenClips(args.tokens, device)
    T, P = clips.tokens.shape[1:]
    n_actions = {"latent": clips.n_latent, "real": clips.n_actions, "none": 1}[args.actions]  # latent : codes du LAM utilisé
    config = dict(dim=args.dim, heads=args.heads, depth=args.depth, T=int(T), P=int(P),
                  codebook=clips.codebook_size, n_actions=n_actions, adaln=args.adaln, pos=args.pos)
    model = Dynamics(**config).to(device)
    compile_blocks(model, args.compile)
    print(f"dynamics : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M paramètres, actions={args.actions}, "
          f"adaln={args.adaln}, device={device}")
    tokenizer = None
    if os.path.exists(args.tokenizer):
        from geanies.tokenizer import Tokenizer
        tokenizer = load(Tokenizer, args.tokenizer, device).eval()
    opt, sched = optimizer(model, args.steps, args.lr)
    log = Log(args.run)
    fixed = clips.sample(args.batch)

    for step in range(1, args.steps + 1):
        batch = fixed if args.overfit else clips.sample(args.batch)
        tokens, actions = batch[0], get_actions(batch, args.actions)
        x, mask = mask_tokens(tokens, model.mask_id, args.clean_past)
        with autocast(device):
            logits = model(x, actions)
        loss = F.cross_entropy(logits[mask].float(), tokens[mask])  # seulement sur les tokens masqués
        if not torch.isfinite(loss):  # divergence : on arrête pour libérer le GPU 
            raise RuntimeError(f"perte non finie au step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            acc = (logits[mask].argmax(-1) == tokens[mask]).float().mean()
            log(step, loss=loss.item(), masked_acc=acc.item(), lr=sched.get_last_lr()[0])
        if step % args.eval_every == 0 or step == args.steps:
            log(step, "eval", **evaluate(model, clips, args.actions, device=device))
            save(model, args.run, config)
            if tokenizer is not None:
                save_prediction(model, tokenizer, clips, args.actions, os.path.join(args.run, f"pred_{step}.png"), device)


if __name__ == "__main__":
    main()
