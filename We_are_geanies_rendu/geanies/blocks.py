"""Briques communes aux trois modules : quantizer FSQ et transformer spatio-temporel (ST).

Notation des shapes : B batch, T temps, P patchs par frame, D dimension du modèle, C dimension de la condition.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class FSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al. 2023). Un niveau par dimension, ex. [8, 5, 5, 5] -> 1000 codes."""

    def __init__(self, levels):
        super().__init__()
        self.register_buffer("L", torch.tensor(levels, dtype=torch.float32), persistent=False)
        basis = torch.cumprod(torch.tensor([1] + levels[:-1]), 0)  # base mixte pour passer code <-> entier
        self.register_buffer("basis", basis, persistent=False)
        self.codebook_size = int(torch.tensor(levels).prod())

    def forward(self, z):  # z [..., len(levels)] réel -> code quantifié dans [-1, 1]
        bounded = (torch.tanh(z) + 1) / 2 * (self.L - 1)  # dans [0, L-1]
        q = bounded + (bounded.round() - bounded).detach()  # straight-through : arrondi en avant, identité en arrière
        return q / (self.L - 1) * 2 - 1

    def to_indices(self, q):  # code [..., d] -> entier [...]
        digits = ((q + 1) / 2 * (self.L - 1)).round().long()
        return (digits * self.basis).sum(-1)

    def from_indices(self, idx):  # entier [...] -> code [..., d]
        digits = (idx[..., None] // self.basis) % self.L.long()
        return digits / (self.L - 1) * 2 - 1


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, causal=False):  # x [N, S, D], attention sur S
        q, k, v = rearrange(self.qkv(x), "n s (three h d) -> three n h s d", three=3, h=self.heads)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)  # noyau flash/efficient si dispo
        return self.out(rearrange(y, "n h s d -> n s (h d)"))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


class STBlock(nn.Module):
    """Pre-norm : attention spatiale (dans une frame), attention temporelle (même patch, frames passées), SwiGLU.

    Si cond_dim est donné, conditionnement AdaLN-Zero (DiT) : la condition produit décalage, échelle
    et porte pour chacune des 3 sous-couches. La couche qui les produit est initialisée à zéro, donc
    porte = 0 et le bloc vaut l'identité au départ.
    """

    def __init__(self, dim, heads, causal, cond_dim=None, mlp_ratio=4):
        super().__init__()
        self.causal = causal
        affine = cond_dim is None  # avec AdaLN, l'échelle vient de la condition
        self.norms = nn.ModuleList(nn.RMSNorm(dim, elementwise_affine=affine) for _ in range(3))
        self.spatial, self.temporal = Attention(dim, heads), Attention(dim, heads)
        self.mlp = SwiGLU(dim, mlp_ratio * dim)
        self.ada = None
        if cond_dim:
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 9 * dim))
            nn.init.zeros_(self.ada[1].weight)
            nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, cond=None):  # x [B, T, P, D], cond [B, T, C]
        B, T, P, _ = x.shape
        if self.ada is None:
            mods = [(0, 0, 1)] * 3
        else:
            m = self.ada(cond)[:, :, None].chunk(9, -1)  # [B, T, 1, D] chacun, même condition pour tous les patchs
            mods = [m[0:3], m[3:6], m[6:9]]

        def sub(i, h):  # entrée normalisée puis modulée : h * (1 + échelle) + décalage
            shift, scale, _ = mods[i]
            return self.norms[i](h) * (1 + scale) + shift

        h = rearrange(sub(0, x), "b t p d -> (b t) p d")
        x = x + mods[0][2] * rearrange(self.spatial(h), "(b t) p d -> b t p d", b=B)
        h = rearrange(sub(1, x), "b t p d -> (b p) t d")
        x = x + mods[1][2] * rearrange(self.temporal(h, self.causal), "(b p) t d -> b t p d", b=B)
        return x + mods[2][2] * self.mlp(sub(2, x))


def sincos_2d(P, dim):
    """Positions 2D fixes (sinus / cosinus de la ligne et de la colonne, comme MAE) : [P, dim], P = côté²."""
    side, d = int(P**0.5), dim // 4
    omega = 1.0 / 10000 ** (torch.arange(d) / d)
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    y, x = y.flatten()[:, None] * omega, x.flatten()[:, None] * omega
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], 1)


class STTransformer(nn.Module):
    """Empilement de STBlock avec positions spatiales apprises (défaut) ou 2D fixes (pos="sincos"),
    et positions temporelles apprises."""

    def __init__(self, dim, heads, depth, P, T, causal=True, cond_dim=None, pos="learned"):
        super().__init__()
        if pos == "sincos":  # le modèle sait d'emblée quelle case est voisine de quelle autre, en ligne comme en colonne
            self.register_buffer("pos_p", sincos_2d(P, dim), persistent=False)
        else:
            self.pos_p = nn.Parameter(torch.randn(P, dim) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(T, dim) * 0.02)
        self.blocks = nn.ModuleList(STBlock(dim, heads, causal, cond_dim) for _ in range(depth))
        self.norm = nn.RMSNorm(dim)

    def forward(self, x, cond=None):  # x [B, T, P, D] ; T peut être plus petit qu'à l'entraînement
        x = x + self.pos_p + self.pos_t[: x.shape[1], None]
        for blk in self.blocks:
            x = blk(x, cond)
        return self.norm(x)
