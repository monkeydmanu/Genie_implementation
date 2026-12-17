"""Attribution maps for the Enduro world model (v3, ctx 3), on the scenes of attack_pgd_context.py.
Explained quantity S = "the model predicts the RIGHT-turn frame rather than the LEFT-turn frame", with command RIGHT+gas:
  S = mean over the tokens where the RIGHT and LEFT one-pass predictions differ of [log p(RIGHT token) - log p(LEFT token)].
Methods (on the 3 context frames):
  - integrated gradients, baseline = blurred context (thin road lines and cars removed, sky/grass colours kept);
  - occlusion: 8x8 patches replaced by the blurred baseline in the 3 frames, map = drop of S.
Checks: share of attribution per region (sky / road lines+objects / background) vs its area, and a causal test:
  a PGD that lowers S (eps 16/255) restricted to the 10 % most-attributed pixels vs 10 % random pixels vs all pixels.
Usage: attribution_maps.py [out_dir]   (env: NSCENES=6 IG_STEPS=32)"""
import sys, os, h5py, torch, numpy as np, cv2
import torch.nn.functional as F
sys.path.insert(0, '.')
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

out = sys.argv[1] if len(sys.argv) > 1 else 'resultats/06_attribution'
os.makedirs(out, exist_ok=True); dev = 'cuda'
CTX, IG_STEPS = 3, int(os.environ.get('IG_STEPS', 32))
vt, _ = load_videotokenizer_from_checkpoint('checkpoints/tokenizer/video_tokenizer_step_10000', dev); vt.eval()
dyn, _ = load_dynamics_from_checkpoint('checkpoints/dynamique_v3/dynamics_step_15000', dev); dyn.eval()
for p in list(vt.parameters()) + list(dyn.parameters()): p.requires_grad_(False)

f = h5py.File('data/enduro_test.h5'); FR, A, EP = f['frames'][:], f['actions'][:], f['episode'][:]
STEER = {2: 1, 5: 1, 7: 1, 3: -1, 6: -1, 8: -1}
vec = lambda a: [STEER.get(int(a), 0), a in (1, 7, 8), a in (4, 5, 6)] if a >= 0 else [0, 0, 0]
starts = [s for s in range(100, len(FR) - CTX - 1, 150) if EP[s] == EP[s + CTX]][:int(os.environ.get('NSCENES', 6))]  # same as the attack
N = len(starts)
x0 = torch.from_numpy(np.stack([FR[s:s + CTX] for s in starts])).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1  # [N, CTX, 3, 64, 64]
ctx_act = torch.tensor([[vec(a) for a in A[s:s + CTX - 1]] for s in starts], dtype=torch.float32, device=dev)
condR = torch.cat([ctx_act, torch.tensor([[[1., 1., 0.]]], device=dev).expand(N, 1, 3)], 1)
condL = torch.cat([ctx_act, torch.tensor([[[-1., 1., 0.]]], device=dev).expand(N, 1, 3)], 1)


def logits(frames, cond):  # differentiable one pass, next frame fully masked -> [B, P, K]
    lat = vt.quantizer(vt.encoder(frames))
    inp = torch.cat([lat, dyn.mask_token.to(lat.dtype).expand(lat.shape[0], 1, lat.shape[2], -1)], 1)
    return dyn(inp, training=False, conditioning=cond)[0][:, -1]


with torch.no_grad():
    tR, tL = logits(x0, condR).argmax(-1), logits(x0, condL).argmax(-1)  # [N, P]
    D = (tR != tL).float()
print('jetons qui distinguent DROITE/GAUCHE par scène:', D.sum(1).int().tolist())


def S(frames, idx=slice(None)):  # [B] right-vs-left margin under command RIGHT
    lp = F.log_softmax(logits(frames, condR[idx]), -1)
    m = lp.gather(-1, tR[idx, :, None])[..., 0] - lp.gather(-1, tL[idx, :, None])[..., 0]
    return (m * D[idx]).sum(1) / D[idx].sum(1).clamp_min(1)


def blur(x):  # removes 1-2 px lines and small cars, keeps large colour areas
    b = x.flatten(0, 1)
    for _ in range(3): b = F.avg_pool2d(b, 7, 1, 3, count_include_pad=False)
    return b.view_as(x)


base = blur(x0)
# integrated gradients (Riemann midpoint)
grads = torch.zeros_like(x0)
for k in range(IG_STEPS):
    xi = (base + (k + 0.5) / IG_STEPS * (x0 - base)).requires_grad_(True)
    g, = torch.autograd.grad(S(xi).sum(), xi); grads += g / IG_STEPS
ig = (x0 - base) * grads  # [N, CTX, 3, H, W]
with torch.no_grad():
    s_x, s_b = S(x0), S(base)
comp = ig.flatten(1).sum(1) / (s_x - s_b)
print('S propre', [round(v, 2) for v in s_x.tolist()], '| S flou', [round(v, 2) for v in s_b.tolist()])
print('complétude IG (somme carte / (S - S flou), idéal 1, approché à cause de l\'arrondi du tokenizer):', [round(v, 2) for v in comp.tolist()])
igmap = ig.sum(2).abs().sum(1)  # [N, H, W] |attribution| summed over channels then frames

# occlusion 8x8 in the 3 frames at once
occ = torch.zeros(N, 8, 8, device=dev)
with torch.no_grad():
    for n in range(N):
        xs = x0[n:n + 1].repeat(64, 1, 1, 1, 1)
        for p in range(64):
            i, j = divmod(p, 8); xs[p, :, :, i * 8:i * 8 + 8, j * 8:j * 8 + 8] = base[n, :, :, i * 8:i * 8 + 8, j * 8:j * 8 + 8]
        occ[n] = (s_x[n] - S(xs, [n] * 64)).view(8, 8)
occmap = F.interpolate(occ[:, None], size=64, mode='nearest')[:, 0]

# regions on the last context frame: sky = top rows, lines/objects = pixels far from their row median, background = the rest
im = ((x0[:, -1].permute(0, 2, 3, 1) + 1) * 127.5).cpu().numpy()
lines_m = np.abs(im - np.median(im, 2, keepdims=True)).sum(-1) > 60
sky = np.zeros_like(lines_m); sky[:, :11] = True
lines_m &= ~sky; bg = ~(lines_m | sky)
rep = ['', 'part de l\'attribution |IG| par région (entre parenthèses: part de la surface)']
for name, m in (('ciel/décor haut', sky), ('lignes de route + objets', lines_m), ('fond (herbe/neige)', bg)):
    a = (igmap.cpu().numpy() * m).sum((1, 2)) / igmap.cpu().numpy().sum((1, 2))
    rep.append(f'  {name:26s} {a.mean():.2f} ({m.mean():.2f})   par scène: ' + ' '.join(f'{v:.2f}' for v in a))
oc = occ.cpu().numpy()
rep.append(f'occlusion: baisse de S max {oc.max((1, 2)).round(2).tolist()} | min {oc.min((1, 2)).round(2).tolist()} (S propre ci-dessus)')

# causal check: PGD lowering S with the perturbation allowed only on some pixels
eps = 2 * 16 / 255


def pgd_masked(mask, steps=40):  # mask [N, 1, 1, H, W] in {0,1}
    delta = torch.zeros_like(x0, requires_grad=True)
    for _ in range(steps):
        g, = torch.autograd.grad(S((x0 + delta * mask).clamp(-1, 1)).sum(), delta)
        with torch.no_grad():
            delta -= 2.5 * eps / steps * g.sign(); delta.clamp_(-eps, eps)
    with torch.no_grad():
        return S((x0 + delta * mask).clamp(-1, 1))


flat = igmap.flatten(1); k = int(0.1 * flat.shape[1])
top = torch.zeros_like(flat); top.scatter_(1, flat.topk(k, 1).indices, 1.)
torch.manual_seed(0)
rnd = torch.zeros_like(flat); rnd.scatter_(1, torch.rand_like(flat).topk(k, 1).indices, 1.)
rep.append('\ntest causal: attaque eps 16/255 qui fait baisser S, pixels autorisés -> S après attaque (S propre: %.2f en moyenne)' % s_x.mean())
for name, m in (('10 % les plus attribués', top), ('10 % au hasard', rnd), ('tous les pixels', torch.ones_like(flat))):
    s_a = pgd_masked(m.view(N, 1, 1, 64, 64))
    rep.append(f'  {name:24s} S = {s_a.mean():+.2f}   (baisse {(s_x - s_a).mean():.2f})')
rep.append('S > 0 : le modèle préfère l\'image DROITE ; S < 0 : il préfère l\'image GAUCHE.')
txt = '\n'.join(rep); print(txt); open(f'{out}/resultats.txt', 'w').write(txt + '\n')


def heat(m, frame):  # overlay a [H,W] map on a uint8 RGB frame
    m = m / (m.max() + 1e-8)
    h = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (0.45 * frame + 0.55 * h).astype(np.uint8)


rows = []
for n in range(N):
    fr = im[n].astype(np.uint8)
    rows.append(np.concatenate([fr, heat(igmap[n].cpu().numpy(), fr), heat(occmap[n].clamp_min(0).cpu().numpy(), fr),
                                (top[n].view(64, 64, 1).cpu().numpy() * 255).repeat(3, 2).astype(np.uint8)], 1))
big = np.concatenate(rows, 0)
cv2.imwrite(f'{out}/cartes.png', cv2.resize(big[:, :, ::-1], (big.shape[1] * 4, big.shape[0] * 4), interpolation=cv2.INTER_NEAREST))
print('image:', f'{out}/cartes.png', ': colonnes = dernière image de contexte | gradients intégrés | occlusion (baisse de S) | 10 % pixels les plus attribués')
