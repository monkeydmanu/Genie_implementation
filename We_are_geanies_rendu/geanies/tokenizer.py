"""Video tokenizer ST-ViViT (Genie, section 2.1) : images -> tokens discrets (FSQ) -> images."""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from geanies.blocks import FSQ, STTransformer
from geanies.data import Clips
from geanies.train import Log, autocast, compile_blocks, optimizer, save, setup


class Tokenizer(nn.Module):
    """Encodeur : patchs -> linéaire -> STTransformer causal -> 4 nombres -> FSQ.
    Décodeur : code -> linéaire -> STTransformer causal -> pixels des patchs.
    Causal en temps : le token de l'image t ne dépend que des images 1..t (comme Genie)."""

    def __init__(self, dim=128, heads=4, enc_depth=4, dec_depth=4, T=8, size=64, patch=4, levels=(8, 5, 5, 5)):
        super().__init__()
        self.patch, self.side = patch, size // patch
        P, pix = self.side**2, 3 * patch * patch
        self.patch_in = nn.Linear(pix, dim)
        self.encoder = STTransformer(dim, heads, enc_depth, P, T)
        self.to_code = nn.Linear(dim, len(levels))
        self.fsq = FSQ(list(levels))
        self.from_code = nn.Linear(len(levels), dim)
        self.decoder = STTransformer(dim, heads, dec_depth, P, T)
        self.patch_out = nn.Linear(dim, pix)

    def encode(self, x):  # x [B, T, 3, H, W] dans [-1, 1] -> code quantifié [B, T, P, 4]
        p = rearrange(x, "b t c (h p1) (w p2) -> b t (h w) (c p1 p2)", p1=self.patch, p2=self.patch)
        return self.fsq(self.to_code(self.encoder(self.patch_in(p))))

    def decode(self, q):  # [B, T, P, 4] -> [B, T, 3, H, W]
        p = self.patch_out(self.decoder(self.from_code(q)))
        return rearrange(p, "b t (h w) (c p1 p2) -> b t c (h p1) (w p2)", h=self.side, p1=self.patch, p2=self.patch)

    def forward(self, x):
        q = self.encode(x)
        return self.decode(q), q

    def tokens(self, x):  # images -> entiers [B, T, P] dans [0, 1000)
        return self.fsq.to_indices(self.encode(x))

    def from_tokens(self, idx):  # entiers [B, T, P] -> images
        return self.decode(self.fsq.from_indices(idx))


def psnr(mse):  # images dans [-1, 1] : amplitude 2, donc PSNR = 10 log10(4 / MSE)
    return 10 * torch.log10(4 / mse)


@torch.no_grad()
def evaluate(model, clips, n_batches=10, B=32, device="cuda"):
    """PSNR globale, PSNR sur les pixels qui bougent (balle, raquettes), part des codes utilisés."""
    model.eval()
    se = se_mov = n_mov = 0.0
    used = torch.zeros(model.fsq.codebook_size, dtype=torch.bool, device=device)
    for _ in range(n_batches):
        x, _ = clips.sample(B)
        with autocast(device):
            x_hat, q = model(x)
        err = (x_hat.float() - x).pow(2)  # [B, T, 3, H, W]
        se += err.mean()
        moving = (x[:, 1:] - x[:, :-1]).abs().amax(2, keepdim=True) > 0.1  # [B, T-1, 1, H, W]
        se_mov += (err[:, 1:] * moving).sum()
        n_mov += moving.sum() * 3
        used[model.fsq.to_indices(q.float()).flatten()] = True
    model.train()
    return psnr(se / n_batches).item(), psnr(se_mov / n_mov).item(), used.float().mean().item()


@torch.no_grad()
def save_comparison(model, x, path, device):
    """Ligne du haut : originales ; ligne du bas : reconstructions (un clip)."""
    import matplotlib.pyplot as plt

    with autocast(device):
        x_hat = model(x[:1])[0].float().clamp(-1, 1)
    T = x.shape[1]
    fig, axes = plt.subplots(2, T, figsize=(T * 1.5, 3.2))
    for t in range(T):
        for row, img in enumerate((x[0, t], x_hat[0, t])):
            axes[row, t].imshow(((img.permute(1, 2, 0) + 1) / 2).cpu())
            axes[row, t].axis("off")
    axes[0, 0].set_title("original", fontsize=8, loc="left")
    axes[1, 0].set_title("reconstruit", fontsize=8, loc="left")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/pong.h5")
    p.add_argument("--run", default="runs/tokenizer")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--enc_depth", type=int, default=4)
    p.add_argument("--dec_depth", type=int, default=4)
    p.add_argument("--overfit", action="store_true", help="un seul batch fixe : la perte doit tendre vers 0")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--compile", action="store_true", help="torch.compile des transformers (triton-windows sous Windows)")
    args = p.parse_args()

    device = setup()
    config = dict(dim=args.dim, heads=args.heads, enc_depth=args.enc_depth, dec_depth=args.dec_depth, T=args.T)
    model = Tokenizer(**config).to(device)
    compile_blocks(model, args.compile)
    print(f"tokenizer : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M paramètres, device={device}")
    clips = Clips(args.data, args.T, device)
    opt, sched = optimizer(model, args.steps, args.lr)
    log = Log(args.run)
    fixed, _ = clips.sample(args.batch)

    for step in range(1, args.steps + 1):
        x = fixed if args.overfit else clips.sample(args.batch)[0]
        with autocast(device):
            x_hat, _ = model(x)
        loss = F.mse_loss(x_hat.float(), x)
        if not torch.isfinite(loss):  # divergence : on arrête pour libérer le GPU
            raise RuntimeError(f"perte non finie au step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            log(step, loss=loss.item(), psnr=psnr(loss.detach()).item(), lr=sched.get_last_lr()[0])
        if step % args.eval_every == 0 or step == args.steps:
            g, mov, usage = evaluate(model, clips, device=device)
            log(step, "eval", eval_psnr=g, eval_psnr_moving=mov, codes_used=usage)
            save(model, args.run, config)
            save_comparison(model, fixed, os.path.join(args.run, f"recon_{step}.png"), device)


if __name__ == "__main__":
    main()
