"""Enduro dynamics with true commands: (1) rollouts with true vs shuffled commands vs frozen frame,
(2) constant steering left / straight / right: does the road shift the right way?
Usage: eval_steer.py <tokenizer> <dynamics> <out_dir>"""
import sys, os, h5py, torch, numpy as np, cv2
sys.path.insert(0, '.')
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

vt_p, dyn_p, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
dev, STEPS, MAXCTX = 'cuda', 10, 7
CTX = int(os.environ.get('CTX', 3))  # context frames given to the model (predicted frames are the same whatever CTX)
torch.manual_seed(int(os.environ.get('SEED', 0)))
vt, _ = load_videotokenizer_from_checkpoint(vt_p, dev); vt.eval()
dyn, _ = load_dynamics_from_checkpoint(dyn_p, dev); dyn.eval()
f = h5py.File('data/enduro_test.h5'); FR, A, EP = f['frames'][:], f['actions'][:], f['episode'][:]
STEER = {2: 1, 5: 1, 7: 1, 3: -1, 6: -1, 8: -1}
vec = lambda a: [STEER.get(int(a), 0), a in (1, 7, 8), a in (4, 5, 6)] if a >= 0 else [0, 0, 0]
L = CTX + STEPS
starts = [s + MAXCTX - CTX for s in range(100, len(FR) - MAXCTX - STEPS, 160) if EP[s] == EP[s + MAXCTX + STEPS]][:24]
gt = torch.from_numpy(np.stack([FR[s:s + L] for s in starts])).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
act = torch.tensor([[vec(a) for a in A[s:s + L - 1]] for s in starts], dtype=torch.float32, device=dev)  # [N, L-1, 3]
i2l = lambda i: vt.quantizer.get_latents_from_indices(i, dim=-1)


def road_x(img):  # centroid of thin road lines in rows 25-50 (pixels far from their row median), img uint8 HxWx3
    band = img[25:50].astype(np.float32); line = np.abs(band - np.median(band, 1, keepdims=True)).sum(2) > 60
    return (line.sum(0) * np.arange(64)).sum() / max(line.sum(), 1)


toimg = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def rollout(cond_all):  # cond_all [N, L-1, 3]
    frames = gt[:, :CTX].clone()
    for k in range(STEPS):
        lat = i2l(vt.tokenize(frames[:, -CTX:]))
        nxt = dyn.forward_inference(context_latents=lat, prediction_horizon=1, num_steps=int(os.environ.get('NSTEPS', 10)), index_to_latents_fn=i2l,
                                    conditioning=cond_all[:, k:k + CTX], temperature=float(os.environ.get('TEMP', 0.5)))
        frames = torch.cat([frames, vt.detokenize(nxt)[:, -1:]], 1)
    return frames


mse = lambda p: ((p[:, CTX:] - gt[:, CTX:]) ** 2).mean().item()
print('MSE sur 10 pas  image figée %.4f' % ((gt[:, CTX - 1:CTX] - gt[:, CTX:]) ** 2).mean().item())
print('                vraies commandes %.4f' % mse(rollout(act)))
print('                commandes mélangées %.4f' % mse(rollout(act[torch.randperm(len(act))])))

res = {}
for name, s in (('gauche', -1), ('tout droit', 0), ('droite', 1)):
    c = act.clone(); c[:, CTX - 1:] = torch.tensor([s, 1., 0.], device=dev)  # keep true context, then hold steering + gas
    res[name] = rollout(c)
    dx = np.mean([road_x(toimg(res[name][n, -1])) - road_x(toimg(res[name][n, CTX - 1])) for n in range(len(starts))])
    print(f'volant {name:10s}: décalage des lignes de route après {STEPS} pas {dx:+.2f} px (vrai jeu: gauche ~ +0,6/pas, droite ~ -0,65/pas)')

rows = []
for n in range(6):
    rows.append(np.concatenate([toimg(gt[n, CTX - 1])] + [toimg(res[k][n, -1]) for k in res], 1))
big = np.concatenate(rows, 0)
cv2.imwrite(f'{out}/volant.png', cv2.resize(big[:, :, ::-1], (big.shape[1] * 3, big.shape[0] * 3), interpolation=cv2.INTER_NEAREST))
print('grille', f'{out}/volant.png', ': colonnes = dernière image réelle | gauche | tout droit | droite (après 10 pas)')
