"""Causal tracing of the steering command inside the Enduro dynamics model (v3, ctx 3, 8 blocks x 3 FiLM sites).
Scenes = those of attack_pgd_context.py. One pass, next frame fully masked, true context.
Score S = mean over the tokens where the RIGHT and LEFT predictions differ of [log p(RIGHT token) - log p(LEFT token)].
Effect of an intervention on the RIGHT run = (S_right - S_intervened) / (S_right - S_left): 0 = nothing, 1 = fully LEFT.
  1. command graft: the FiLM site(s) of one block (or one site) receive LEFT instead of RIGHT;
     "only this block": every site gets LEFT except this block, which keeps RIGHT (how much RIGHT survives = sufficiency).
  2. activation patching: the output of block k for the predicted frame comes from the LEFT run, for all tokens or one region.
  3. attack: the output of block k for the predicted frame comes from the run on the PGD-attacked context (eps 8/255):
     share of the attack's effect already present after block k.
Usage: causal_tracing.py [out_dir]  (env: NSCENES=16)"""
import sys, os, h5py, torch, numpy as np
import torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

out = sys.argv[1] if len(sys.argv) > 1 else 'resultats/07_tracage_causal'
os.makedirs(out, exist_ok=True); dev = 'cuda'; CTX = 3
vt, _ = load_videotokenizer_from_checkpoint('checkpoints/tokenizer/video_tokenizer_step_10000', dev); vt.eval()
dyn, _ = load_dynamics_from_checkpoint('checkpoints/dynamique_v3/dynamics_step_15000', dev); dyn.eval()
for p in list(vt.parameters()) + list(dyn.parameters()): p.requires_grad_(False)
blocks = dyn.transformer.blocks; NB = len(blocks)
SITES = [(k, n, getattr(b, n).norm) for k, b in enumerate(blocks) for n in ('spatial_attn', 'temporal_attn', 'ffn')]

f = h5py.File('data/enduro_test.h5'); FR, A, EP = f['frames'][:], f['actions'][:], f['episode'][:]
STEER = {2: 1, 5: 1, 7: 1, 3: -1, 6: -1, 8: -1}
vec = lambda a: [STEER.get(int(a), 0), a in (1, 7, 8), a in (4, 5, 6)] if a >= 0 else [0, 0, 0]
starts = [s for s in range(100, len(FR) - CTX - 1, 150) if EP[s] == EP[s + CTX]][:int(os.environ.get('NSCENES', 16))]
N = len(starts)
x0 = torch.from_numpy(np.stack([FR[s:s + CTX] for s in starts])).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
ctx_act = torch.tensor([[vec(a) for a in A[s:s + CTX - 1]] for s in starts], dtype=torch.float32, device=dev)
cond = lambda s: torch.cat([ctx_act, torch.tensor([[[s, 1., 0.]]], device=dev).expand(N, 1, 3)], 1)
cR, cL = cond(1.), cond(-1.)

# hooks: FiLM override per site, block-output recording / patching
film_over, rec, patch = {}, {}, {}
for _, _, m in SITES:
    m.to_gamma_beta.register_forward_hook(lambda mod, inp, o: torch.nn.Sequential.forward(mod, film_over[mod]) if mod in film_over else o)
for k, b in enumerate(blocks):
    def hook(mod, inp, o, k=k):
        rec[k] = o.detach()
        if k in patch:
            src, tok = patch[k]  # src [N, T, P, E]; tok [N, P] bool, patched on the predicted frame only
            o = o.clone(); o[:, -1] = torch.where(tok[..., None], src[:, -1], o[:, -1])
        return o
    b.register_forward_hook(hook)


def logits(lat, c):
    inp = torch.cat([lat, dyn.mask_token.to(lat.dtype).expand(N, 1, lat.shape[2], -1)], 1)
    return dyn(inp, training=False, conditioning=c)[0][:, -1]


i2l = lambda i: vt.quantizer.get_latents_from_indices(i, dim=-1)
with torch.no_grad():
    lat0 = i2l(vt.tokenize(x0))
    tR, tL = logits(lat0, cR).argmax(-1), logits(lat0, cL).argmax(-1)
D = (tR != tL).float()


def S(lg):  # [N]
    lp = F.log_softmax(lg, -1)
    return ((lp.gather(-1, tR[..., None])[..., 0] - lp.gather(-1, tL[..., None])[..., 0]) * D).sum(1) / D.sum(1).clamp_min(1)


@torch.no_grad()
def run(lat=lat0, c=cR):
    return S(logits(lat, c))


sR = run(); recR = dict(rec); sL = run(c=cL); recL = dict(rec)
den = (sR - sL).mean()
eff = lambda s: ((sR - s).mean() / den).item()  # ratio of means: robust to scenes with a small RIGHT/LEFT gap
rep = [f'{N} scènes, S droite {sR.mean():.2f}, S gauche {sL.mean():.2f}  (effet 0 = reste DROITE, 1 = devient GAUCHE)', '']

# 1. command graft
graft_site = []
for k, n, m in SITES:
    film_over.clear(); film_over[m.to_gamma_beta] = cL; graft_site.append(eff(run()))
graft_block, only_block = [], []
for k in range(NB):
    mods = [m.to_gamma_beta for kk, _, m in SITES if kk == k]
    film_over.clear(); film_over.update({mm: cL for mm in mods}); graft_block.append(eff(run()))
    film_over.clear(); film_over.update({m.to_gamma_beta: cL for kk, _, m in SITES if kk != k}); only_block.append(1 - eff(run()))
film_over.clear()
rep.append('1. greffe de la commande GAUCHE (le reste reçoit DROITE)')
rep.append('   bloc   bloc entier   spatial  temporel   FFN    | seul bloc à recevoir DROITE: part de DROITE conservée')
for k in range(NB):
    rep.append(f'   {k + 1:4d}   {graft_block[k]:10.2f}   {graft_site[3 * k]:7.2f}  {graft_site[3 * k + 1]:7.2f}  {graft_site[3 * k + 2]:6.2f}    | {only_block[k]:.2f}')

# 2. activation patching LEFT -> RIGHT, predicted frame, by region (16x16 tokens, 4x4 px each)
im = ((x0[:, -1].permute(0, 2, 3, 1) + 1) * 127.5).cpu().numpy()
lines_px = np.abs(im - np.median(im, 2, keepdims=True)).sum(-1) > 60
lines_tok = torch.from_numpy(lines_px.reshape(N, 16, 4, 16, 4).any((2, 4))).to(dev)
rows = torch.arange(16, device=dev)[:, None].expand(16, 16)
horizon = (rows < 3).expand(N, 16, 16)
bottom = (rows >= 13).expand(N, 16, 16)  # the player's car and the road just in front
road = lines_tok & ~horizon & ~bottom
rest = ~(horizon | bottom | road)
REG = {'tout': torch.ones_like(horizon), 'horizon (3 rangées)': horizon, 'bas / voiture (3 rangées)': bottom,
       'lignes de route': road, 'reste (herbe/neige)': rest}
patch_eff = {r: [] for r in REG}
for k in range(NB):
    for r, msk in REG.items():
        patch.clear(); patch[k] = (recL[k], msk.reshape(N, -1)); patch_eff[r].append(eff(run()))
patch.clear()
rep += ['', '2. sortie du bloc k (image prédite) remplacée par celle de l\'exécution GAUCHE, par région',
        '   région                       part des jetons  ' + ' '.join(f'b{k + 1:<5d}' for k in range(NB))]
for r, msk in REG.items():
    rep.append(f'   {r:28s} {msk.float().mean():14.2f}   ' + ' '.join(f'{v:6.2f}' for v in patch_eff[r]))

# 3. attack: PGD eps 8/255 on the context (targeted: RIGHT command, LEFT-prediction tokens), then patch attacked activations
eps = 2 * 8 / 255
delta = torch.zeros_like(x0).uniform_(-eps, eps).requires_grad_(True)
for _ in range(40):
    lat = vt.quantizer(vt.encoder((x0 + delta).clamp(-1, 1)))
    lg = logits(lat, cR)
    loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tL.reshape(-1))
    g, = torch.autograd.grad(loss, delta)
    with torch.no_grad():
        delta -= 2.5 * eps / 40 * g.sign(); delta.clamp_(-eps, eps)
with torch.no_grad():
    xa = torch.round(((x0 + delta).clamp(-1, 1) + 1) * 127.5) / 127.5 - 1
    latA = i2l(vt.tokenize(xa))
sA = run(latA); recA = dict(rec)
attack_eff = eff(sA)
ctx_changed = (vt.tokenize(xa) != vt.tokenize(x0)).float().mean().item()
attack_patch = []
for k in range(NB):
    patch.clear(); patch[k] = (recA[k], torch.ones(N, 256, dtype=torch.bool, device=dev)); attack_patch.append(eff(run()))
patch.clear()
diverge = [((recA[k][:, -1] - recR[k][:, -1]).norm(dim=-1).mean() / recR[k][:, -1].norm(dim=-1).mean()).item() for k in range(NB)]
diverge_ctx = [((recA[k][:, :-1] - recR[k][:, :-1]).norm(dim=-1).mean() / recR[k][:, :-1].norm(dim=-1).mean()).item() for k in range(NB)]
rep += ['', f'3. attaque PGD eps 8/255 sur le contexte: effet {attack_eff:.2f} (jetons de contexte changés: {100 * ctx_changed:.1f} %)',
        '   bloc   part de l\'effet de l\'attaque déjà présente dans l\'image prédite | écart relatif activations: image prédite / contexte']
for k in range(NB):
    rep.append(f'   {k + 1:4d}   {attack_patch[k] / max(attack_eff, 1e-6):10.2f}{"":52s}| {diverge[k]:.2f} / {diverge_ctx[k]:.2f}')
txt = '\n'.join(rep); print(txt); open(f'{out}/resultats.txt', 'w').write(txt + '\n')

# figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
x = np.arange(1, NB + 1)
ax[0].bar(x - 0.27, graft_site[0::3], 0.27, label='attention spatiale', color='#4C78A8')
ax[0].bar(x, graft_site[1::3], 0.27, label='attention temporelle', color='#F58518')
ax[0].bar(x + 0.27, graft_site[2::3], 0.27, label='FFN', color='#54A24B')
ax[0].plot(x, graft_block, 'k.-', label='bloc entier')
ax[0].set(title='1. Greffe de GAUCHE dans un seul bloc', xlabel='bloc', ylabel='effet (0 = droite, 1 = gauche)', xticks=x)
ax[0].legend(fontsize=8, frameon=False)
for (r, v), c in zip(patch_eff.items(), ['k', '#4C78A8', '#E45756', '#F58518', '#9D9D9D']):
    ax[1].plot(x, v, '.-', color=c, label=r)
ax[1].set(title='2. Activations GAUCHE greffées après le bloc k', xlabel='bloc', ylabel='effet', xticks=x)
ax[1].legend(fontsize=8, frameon=False)
ax[2].plot(x, np.array(attack_patch) / max(attack_eff, 1e-6), 'k.-', label='part de l\'effet présente')
ax[2].plot(x, diverge, '.-', color='#E45756', label='écart activations, image prédite')
ax[2].plot(x, diverge_ctx, '.-', color='#4C78A8', label='écart activations, contexte')
ax[2].set(title=f'3. Attaque PGD 8/255 (effet {attack_eff:.2f})', xlabel='bloc', xticks=x)
ax[2].legend(fontsize=8, frameon=False)
for a in ax: a.spines[['top', 'right']].set_visible(False); a.axhline(0, color='#ccc', lw=0.8)
plt.tight_layout(); plt.savefig(f'{out}/tracage.png', dpi=110)
print('figure:', f'{out}/tracage.png')
