"""Latent action model (Genie, section 2.1) : retrouver, sans labels, l'action jouée entre deux images.

Encodeur : images x_1..x_T -> une action latente par transition (x_t -> x_{t+1}), parmi 4 (FSQ [2, 2]).
Décodeur : x_1..x_{T-1} + actions -> prédit x_2..x_T. Pour bien prédire, il doit utiliser les actions.
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from geanies.blocks import FSQ, STTransformer
from geanies.data import Clips
from geanies.tokenizer import psnr
from geanies.train import Log, autocast, compile_blocks, optimizer, save, setup


class LAM(nn.Module):
    """Le décodeur voit toutes les images passées (Genie). 4 actions (FSQ [2, 2]) ; z_norm évite l'effondrement.
    pos="sincos" et pool="attn" sont les défauts de la ligne de commande ; "learned" et "mean" = version Genie."""

    def __init__(self, dim=128, heads=4, enc_depth=4, dec_depth=4, T=8, size=64, patch=8, levels=(2, 2), z_norm=True, pos="learned", pool="mean"):
        super().__init__()
        self.patch, self.side = patch, size // patch
        P, pix = self.side**2, 3 * patch * patch
        self.enc_in = nn.Linear(pix, dim)
        self.encoder = STTransformer(dim, heads, enc_depth, P, T, pos=pos)
        self.to_action = nn.Linear(dim, len(levels))
        # pool="attn" : moyenne pondérée par un score appris, pour que les quelques patchs où l'action
        # se voit (carré, raquette) ne soient pas noyés dans les dizaines de patchs du fond
        self.pool_score = nn.Linear(dim, 1) if pool == "attn" else None
        self.fsq = FSQ(list(levels))
        # z recentré et réduit sur le batch avant le FSQ (BatchNorm sans paramètres). Sur Pong, la moyenne
        # des patchs est presque la même pour tous les clips (le fond domine) : sans ça, tous les z tombent du
        # même côté de l'arrondi dès l'initialisation, puis saturent le tanh (le LAM s'effondre).
        self.z_norm = nn.BatchNorm1d(len(levels), affine=False) if z_norm else None
        self.dec_in = nn.Linear(pix, dim)
        self.action_emb = nn.Linear(len(levels), dim)  # action additive (Genie)
        self.decoder = STTransformer(dim, heads, dec_depth, P, T - 1, pos=pos)
        self.dec_out = nn.Linear(dim, pix)

    def patches(self, x):  # [B, T, 3, H, W] -> [B, T, P, 3·p·p]
        return rearrange(x, "b t c (h p1) (w p2) -> b t (h w) (c p1 p2)", p1=self.patch, p2=self.patch)

    def encode(self, x):  # x [B, T, 3, H, W] -> (actions continues, actions quantifiées) [B, T-1, 3]
        h = self.encoder(self.enc_in(self.patches(x)))
        h = h[:, 1:]  # sortie à l'image t+1 (causal : a vu x_1..x_{t+1})
        w = self.pool_score(h).softmax(2) if self.pool_score is not None else 1 / h.shape[2]
        z = self.to_action((w * h).sum(2))  # moyenne des patchs (pondérée si pool="attn")
        if self.z_norm is not None:
            z = self.z_norm(z.flatten(0, 1).float()).view_as(z)
        return z, self.fsq(z)

    def decode(self, x, q):  # x [B, T-1, 3, H, W], q [B, T-1, 3] -> prédiction de x_2..x_T
        h = self.dec_in(self.patches(x))
        h = self.decoder(h + self.action_emb(q)[:, :, None])  # même action ajoutée à tous les patchs de l'image
        p = self.dec_out(h)
        return rearrange(p, "b t (h w) (c p1 p2) -> b t c (h p1) (w p2)", h=self.side, p1=self.patch, p2=self.patch)

    def forward(self, x):
        z, q = self.encode(x)
        return self.decode(x[:, :-1], q), z, q

    def actions(self, x):  # images -> indices d'actions latentes [B, T-1] dans [0, n_actions)
        return self.fsq.to_indices(self.encode(x)[1])


@torch.no_grad()
def evaluate(model, clips, n_batches=10, B=32, device="cuda"):
    """Actions utilisées, matrice de confusion avec les vraies actions, pureté, et
    gain de PSNR des actions inférées sur les actions d'autres clips (≈ 0 : les actions ne servent à rien)."""
    model.eval()
    n = model.fsq.codebook_size
    conf = torch.zeros(n, clips.n_actions, dtype=torch.long, device=device)
    se = se_rand = 0.0
    for _ in range(n_batches):
        x, a = clips.sample(B)
        with autocast(device):
            x_hat, _, q = model(x)
            # actions d'un autre clip du batch : même distribution, donc si l'encodeur sort toujours
            # la même action, rien ne change et le ΔPSNR vaut 0 (des actions jamais vues le gonfleraient)
            x_rand = model.decode(x[:, :-1], q[torch.randperm(B, device=device)])
        se += F.mse_loss(x_hat.float(), x[:, 1:])
        se_rand += F.mse_loss(x_rand.float(), x[:, 1:])
        # l'action latente t (de x_t à x_{t+1}) correspond à la vraie action a[t], jouée juste après x_t
        conf += torch.bincount(model.fsq.to_indices(q.float()).flatten() * clips.n_actions + a[:, :-1].flatten(),
                               minlength=n * clips.n_actions).view(n, clips.n_actions)
    model.train()
    purity = conf.max(1).values.sum() / conf.sum()
    used = (conf.sum(1) > 0).float().mean()
    p, p_rand = psnr(se / n_batches), psnr(se_rand / n_batches)
    return dict(psnr=p.item(), delta_psnr=(p - p_rand).item(), purity=purity.item(), actions_used=used.item()), conf


@torch.no_grad()
def save_actions(model, x, path, device):
    """Une ligne par action latente : on part de la 1re image du clip et on répète la même action."""
    import matplotlib.pyplot as plt

    n, T = model.fsq.codebook_size, x.shape[1]
    q = model.fsq.from_indices(torch.arange(n, device=device))[:, None].expand(n, T - 1, -1)
    with autocast(device):
        pred = model.decode(x[:1, :-1].expand(n, -1, -1, -1, -1), q).float().clamp(-1, 1)
    fig, axes = plt.subplots(n, T, figsize=(T * 1.3, n * 1.3))
    for k in range(n):
        for t in range(T):
            img = x[0, 0] if t == 0 else pred[k, t - 1]
            axes[k, t].imshow(((img.permute(1, 2, 0) + 1) / 2).cpu())
            axes[k, t].axis("off")
        axes[k, 0].set_title(f"action {k}", fontsize=7, loc="left")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/pong.h5")
    p.add_argument("--run", default="runs/lam")
    p.add_argument("--steps", type=int, default=30_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--enc_depth", type=int, default=4)
    p.add_argument("--dec_depth", type=int, default=4)
    p.add_argument("--patch", type=int, default=8)
    p.add_argument("--levels", type=int, nargs="+", default=[2, 2], help="FSQ des actions : [2,2] = 4 actions, [2,2,2] = 8 (Genie)")
    p.add_argument("--no_z_norm", dest="z_norm", action="store_false", help="sans BatchNorm sur z avant le FSQ (le LAM s'effondre)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pool", choices=["mean", "attn"], default="attn", help="mise en commun des patchs pour l'action (Genie : mean)")
    p.add_argument("--pos", choices=["learned", "sincos"], default="sincos", help="positions spatiales : 2D fixes ou apprises (Genie : learned)")
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--compile", action="store_true", help="torch.compile des transformers (triton-windows sous Windows)")
    args = p.parse_args()

    device = setup(args.seed)
    config = dict(dim=args.dim, heads=args.heads, enc_depth=args.enc_depth, dec_depth=args.dec_depth,
                  T=args.T, patch=args.patch, z_norm=args.z_norm, levels=tuple(args.levels), pos=args.pos, pool=args.pool)
    model = LAM(**config).to(device)
    compile_blocks(model, args.compile)
    print(f"LAM : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M paramètres, device={device}")
    clips = Clips(args.data, args.T, device)
    opt, sched = optimizer(model, args.steps, args.lr)
    log = Log(args.run)
    fixed, _ = clips.sample(args.batch)

    for step in range(1, args.steps + 1):
        x = fixed if args.overfit else clips.sample(args.batch)[0]
        with autocast(device):
            x_hat, z, q = model(x)
        loss = F.mse_loss(x_hat.float(), x[:, 1:])
        if not torch.isfinite(loss):  # divergence : on arrête pour libérer le GPU
            raise RuntimeError(f"perte non finie au step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            used = model.fsq.to_indices(q.detach().float()).unique().numel()  # actions vues dans ce batch
            log(step, loss=loss.item(), psnr=psnr(loss.detach()).item(),
                z_std=z.detach().float().std((0, 1)).mean().item(), z_abs=z.detach().float().abs().mean().item(),
                batch_actions=used, lr=sched.get_last_lr()[0])
        if step % args.eval_every == 0 or step == args.steps:
            metrics, conf = evaluate(model, clips, device=device)
            log(step, "eval", **metrics)
            print("matrice de confusion (lignes : actions latentes ; colonnes : vraies actions rien / haut / bas)")
            print(conf.cpu().numpy())
            torch.save(conf.cpu(), os.path.join(args.run, "confusion.pt"))
            save(model, args.run, config)
            save_actions(model, fixed, os.path.join(args.run, f"actions_{step}.png"), device)


if __name__ == "__main__":
    main()
