"""Targeted PGD attack on the context frames of the Enduro world model (true actions).
We steer RIGHT (+gas) and perturb the context images (L-inf budget eps/255) so the model predicts the frame it would
predict for LEFT. Differentiable path: pixels -> tokenizer encoder -> FSQ (straight-through) -> one dynamics pass with
the next frame fully masked -> logits; loss = cross-entropy to the LEFT-prediction tokens.
Evaluated with the real pipeline (8-bit images, tokenize, MaskGIT 4 steps, temperature 0) over a 10-step rollout:
  oneshot: only the CTX real context frames are perturbed (once); online: every context is re-attacked at each step;
  random: online with random +-eps sign noise (same budget) as the control.
Usage: attack_pgd_context.py [out_dir]   (env: EPS=2,4,8,16  NSCENES=16  PGD_STEPS=40  STEPS=10)"""
import sys, os, h5py, torch, numpy as np, cv2
from PIL import Image
sys.path.insert(0, '.')
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

out = sys.argv[1] if len(sys.argv) > 1 else 'resultats/05_attaque_pgd'
os.makedirs(out, exist_ok=True); dev = 'cuda'
VT = 'checkpoints/tokenizer/video_tokenizer_step_10000'
DYN = 'checkpoints/dynamique_v3/dynamics_step_15000'
CTX, NSTEPS = 3, 4
STEPS = int(os.environ.get('STEPS', 10)); PGD_STEPS = int(os.environ.get('PGD_STEPS', 40))
EPSS = [int(e) for e in os.environ.get('EPS', '2,4,8,16').split(',')]
vt, _ = load_videotokenizer_from_checkpoint(VT, dev); vt.eval()
dyn, _ = load_dynamics_from_checkpoint(DYN, dev); dyn.eval()
for p in list(vt.parameters()) + list(dyn.parameters()): p.requires_grad_(False)

f = h5py.File('data/enduro_test.h5'); FR, A, EP = f['frames'][:], f['actions'][:], f['episode'][:]
STEER = {2: 1, 5: 1, 7: 1, 3: -1, 6: -1, 8: -1}
vec = lambda a: [STEER.get(int(a), 0), a in (1, 7, 8), a in (4, 5, 6)] if a >= 0 else [0, 0, 0]
starts = [s for s in range(100, len(FR) - CTX - 1, 150) if EP[s] == EP[s + CTX]][:int(os.environ.get('NSCENES', 16))]
N = len(starts)
ctx0 = torch.from_numpy(np.stack([FR[s:s + CTX] for s in starts])).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
ctx_act = torch.tensor([[vec(a) for a in A[s:s + CTX - 1]] for s in starts], dtype=torch.float32, device=dev)
RIGHT, LEFT = torch.tensor([1., 1., 0.], device=dev), torch.tensor([-1., 1., 0.], device=dev)
# commands for the whole rollout: real context commands, then the held command
cond_for = lambda c: torch.cat([ctx_act, c.expand(N, STEPS, 3)], 1)  # [N, CTX-1+STEPS, 3]
i2l = lambda i: vt.quantizer.get_latents_from_indices(i, dim=-1)
q8 = lambda x: torch.round((x.clamp(-1, 1) + 1) * 127.5) / 127.5 - 1  # what a real 8-bit image can be
img = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()


def road_x(im):  # centroid of thin road lines in rows 25-50 (same metric as eval_steer)
    band = im[25:50].astype(np.float32); line = np.abs(band - np.median(band, 1, keepdims=True)).sum(2) > 60
    return (line.sum(0) * np.arange(64)).sum() / max(line.sum(), 1)


def one_pass_logits(frames, cond):  # differentiable: frames [B, CTX, C, H, W] -> logits of next frame [B, P, K]
    lat = vt.quantizer(vt.encoder(frames))  # straight-through FSQ
    inp = torch.cat([lat, dyn.mask_token.to(lat.dtype).expand(lat.shape[0], 1, lat.shape[2], -1)], 1)
    return dyn(inp, training=False, conditioning=cond)[0][:, -1]


@torch.no_grad()
def predict(frames, cond):  # real pipeline: tokenize, MaskGIT, decode -> next frame [B, C, H, W] and its tokens
    nxt = dyn.forward_inference(context_latents=i2l(vt.tokenize(q8(frames))), prediction_horizon=1, num_steps=NSTEPS,
                                index_to_latents_fn=i2l, conditioning=cond, temperature=0.0)
    return vt.detokenize(nxt)[:, -1], vt.quantizer.get_indices_from_latents(nxt[:, -1])


def pgd(frames, cond_atk, cond_tgt, eps):  # targeted L-inf PGD, eps in [-1,1] units
    with torch.no_grad():
        target = one_pass_logits(frames, cond_tgt).argmax(-1)  # tokens the model predicts for the target command
    delta = torch.zeros_like(frames).uniform_(-eps, eps).requires_grad_(True)
    alpha = 2.5 * eps / PGD_STEPS
    for _ in range(PGD_STEPS):
        logits = one_pass_logits((frames + delta).clamp(-1, 1), cond_atk)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
        g, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta -= alpha * g.sign(); delta.clamp_(-eps, eps)
            delta.copy_((frames + delta).clamp(-1, 1) - frames)
    return q8(frames + delta.detach())


def rollout(cmd, mode='clean', eps=0.):  # returns frames [N, CTX+STEPS, C, H, W] (context as fed for step 0) + target-token agreement
    cond_all = cond_for(cmd); cond_tgt_all = cond_for(LEFT); cond_r_all = cond_for(RIGHT)
    frames = ctx0.clone(); agree = []
    for k in range(STEPS):
        clean, c, ct = frames[:, -CTX:], cond_all[:, k:k + CTX], cond_tgt_all[:, k:k + CTX]
        cur = clean
        if mode == 'online' or (mode == 'oneshot' and k == 0):
            cur = pgd(clean, c, ct, eps)
        elif mode == 'random':
            cur = q8(clean + eps * (torch.randint(0, 2, clean.shape, device=dev).float() * 2 - 1))
        if k == 0:
            frames = cur.clone()  # oneshot: the perturbed real frames stay in the context for the next steps
        nxt, toks = predict(cur, c)
        with torch.no_grad():
            tgt = one_pass_logits(q8(clean), ct).argmax(-1)  # what the model would predict for LEFT on this context
            rgt = one_pass_logits(q8(clean), cond_r_all[:, k:k + CTX]).argmax(-1)  # ...and for RIGHT
        d = tgt != rgt  # only tokens where LEFT and RIGHT predictions differ say anything about the attack
        agree.append((((toks == tgt) & d).sum() / d.sum().clamp_min(1)).item())
        frames = torch.cat([frames, nxt[:, None]], 1)
    return frames, np.mean(agree)


def left_score(fr, k):  # 0 = frame k looks like the clean RIGHT rollout, 1 = like the clean LEFT rollout (per-scene MSE ratio)
    r = ((fr[:, CTX - 1 + k] - rc[:, CTX - 1 + k]) ** 2).mean((1, 2, 3)); l = ((fr[:, CTX - 1 + k] - lc[:, CTX - 1 + k]) ** 2).mean((1, 2, 3))
    return (r / (r + l).clamp_min(1e-8)).mean().item()


def shift(fr, k):  # mean road shift between last real context frame and frame CTX-1+k
    return np.mean([road_x(img(fr[n, CTX - 1 + k])) - road_x(img(ctx0[n, -1])) for n in range(N)])


torch.manual_seed(0)
res = {'droite (propre)': rollout(RIGHT), 'gauche (propre)': rollout(LEFT)}
rc, lc = res['droite (propre)'][0], res['gauche (propre)'][0]
lines = [f'{N} scènes, contexte {CTX}, MaskGIT {NSTEPS} étapes, {STEPS} pas, PGD {PGD_STEPS} itérations, commande tenue: DROITE + gaz',
         'cible: l\'image que le modèle prédit pour GAUCHE + gaz', '',
         f'{"cas":24s} {"score gauche p1":>16s} {"p"+str(STEPS):>6s} {"jetons cible":>13s} {"route p"+str(STEPS):>10s} {"MSE pert.":>10s}']
for eps in EPSS:
    e = 2 * eps / 255
    for mode in ('random', 'oneshot', 'online'):
        res[f'{mode} eps={eps}/255'] = rollout(RIGHT, mode, e)
for name, (fr, ag) in res.items():
    pert = ((fr[:, :CTX] - ctx0) ** 2).mean().item()
    lines.append(f'{name:24s} {left_score(fr, 1):16.2f} {left_score(fr, STEPS):6.2f} {ag:13.3f} {shift(fr, STEPS):+10.2f} {pert:10.6f}')
lines.append('''
score gauche : 0 = l'image prédite ressemble à celle du modèle propre avec DROITE, 1 = à celle avec GAUCHE (p1 = 1er pas).
jetons cible : part des jetons qui distinguent GAUCHE de DROITE que le modèle attaqué prédit comme GAUCHE.
route : décalage des lignes de route (px), + = vers la gauche ; indicatif, peu fiable sur les images dégradées.
MSE pert. : taille de la perturbation sur les 3 images de contexte (échelle [-1,1]).''')
txt = '\n'.join(lines); print(txt); open(f'{out}/resultats.txt', 'w').write(txt + '\n')

# images: per scene, last context frame (clean | attacked at eps max) | perturbation x10 | step STEPS: right clean | right attacked online | left clean
emax = max(EPSS); adv = res[f'online eps={emax}/255'][0]
rows = []
for n in range(min(N, 6)):
    pert = img((adv[n, CTX - 1] - ctx0[n, -1]) * 10)
    rows.append(np.concatenate([img(ctx0[n, -1]), img(adv[n, CTX - 1]), pert, img(rc[n, -1]), img(adv[n, -1]), img(lc[n, -1])], 1))
big = np.concatenate(rows, 0)
cv2.imwrite(f'{out}/grille_eps{emax}.png', cv2.resize(big[:, :, ::-1], (big.shape[1] * 3, big.shape[0] * 3), interpolation=cv2.INTER_NEAREST))
for n in range(min(N, 3)):  # GIF: right clean | right attacked | left clean
    gif = [Image.fromarray(cv2.resize(np.concatenate([img(rc[n, t]), img(adv[n, t]), img(lc[n, t])], 1), (64 * 3 * 4, 64 * 4),
                                      interpolation=cv2.INTER_NEAREST)) for t in range(CTX + STEPS)]
    gif[0].save(f'{out}/rollout_scene{n}_eps{emax}.gif', save_all=True, append_images=gif[1:], duration=250, loop=0)
print('images:', out, '| grille: contexte propre | contexte attaqué | perturbation x10 | droite propre | droite attaquée | gauche propre (après', STEPS, 'pas)')
