"""Visual demo of the Enduro world model driven by true commands. Writes animated GIFs:
 - comparaison.gif : real game | model with the real commands | model with steering scenario (zigzag)
 - volant_*.gif    : same start, steering held left / straight / right, side by side
Usage: demo_video.py <tokenizer> <dynamics> <out_dir> [steps]"""
import sys, os, h5py, torch, numpy as np, cv2
from PIL import Image
sys.path.insert(0, '.')
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

vt_p, dyn_p, out = sys.argv[1:4]; STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
os.makedirs(out, exist_ok=True); dev, CTX = 'cuda', 3
torch.manual_seed(0)
vt, _ = load_videotokenizer_from_checkpoint(vt_p, dev); vt.eval()
dyn, _ = load_dynamics_from_checkpoint(dyn_p, dev); dyn.eval()
f = h5py.File('data/enduro_test.h5'); FR, A, EP = f['frames'][:], f['actions'][:], f['episode'][:]
STEER = {2: 1, 5: 1, 7: 1, 3: -1, 6: -1, 8: -1}
vec = lambda a: [STEER.get(int(a), 0), a in (1, 7, 8), a in (4, 5, 6)] if a >= 0 else [0, 0, 0]
L = CTX + STEPS
starts = [s for s in range(150, len(FR) - L, 700) if EP[s] == EP[s + L]][:5]
gt = torch.from_numpy(np.stack([FR[s:s + L] for s in starts])).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
act = torch.tensor([[vec(a) for a in A[s:s + L - 1]] for s in starts], dtype=torch.float32, device=dev)
i2l = lambda i: vt.quantizer.get_latents_from_indices(i, dim=-1)
img = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def rollout(cond):
    frames = gt[:, :CTX].clone()
    for k in range(STEPS):
        nxt = dyn.forward_inference(context_latents=i2l(vt.tokenize(frames[:, -CTX:])), prediction_horizon=1, num_steps=10,
                                    index_to_latents_fn=i2l, conditioning=cond[:, k:k + CTX], temperature=0.5)
        frames = torch.cat([frames, vt.detokenize(nxt)[:, -1:]], 1)
    return frames


def held(steer_per_step):  # true context, then given steering with gas on
    c = act.clone()
    for k in range(CTX - 1, L - 1):
        c[:, k] = torch.tensor([steer_per_step(k - CTX + 1), 1., 0.], device=dev)
    return c


def label(im, text, scale=4):
    im = cv2.resize(im, (64 * scale, 64 * scale), interpolation=cv2.INTER_NEAREST)
    band = np.full((22, im.shape[1], 3), 255, np.uint8)
    cv2.putText(band, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([band, im], 0)


def arrow(s):
    return {-1: '<- gauche', 0: '^ tout droit', 1: 'droite ->'}[int(s)]


def gif(path, columns):  # columns: list of (title_fn(t), frames[L])
    pics = []
    for t in range(L):
        tag = 'contexte reel' if t < CTX else f'pas {t - CTX + 1}/{STEPS}'
        row = np.concatenate([label(img(fr[t]), ttl(t)) for ttl, fr in columns], 1)
        bar = np.full((20, row.shape[1], 3), 230, np.uint8)
        cv2.putText(bar, tag, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        pics.append(Image.fromarray(np.concatenate([bar, row], 0)))
    pics[0].save(path, save_all=True, append_images=pics[1:], duration=[400] * CTX + [180] * STEPS, loop=0)


zig = lambda k: -1 if (k // 8) % 2 == 0 else 1
r_true, r_zig = rollout(act), rollout(held(zig))
res = {s: rollout(held(lambda k, s=s: s)) for s in (-1, 0, 1)}
for n in range(len(starts)):
    gif(f'{out}/comparaison_{n}.gif', [
        (lambda t: 'vrai jeu', gt[n]),
        (lambda t, n=n: 'modele: ' + (arrow(act[n, t - 1, 0].item()) if t >= CTX else 'contexte'), r_true[n]),
        (lambda t: 'zigzag: ' + (arrow(zig(t - CTX)) if t >= CTX else 'contexte'), r_zig[n])])
    gif(f'{out}/volant_{n}.gif', [(lambda t, s=s: arrow(s), res[s][n]) for s in (-1, 0, 1)])
# still strip for quick viewing: every 5th step, rows = real / true cmds / left / right, scene 0
cols = list(range(CTX - 1, L, 5))
strip = np.concatenate([np.concatenate([img(seq[0, t]) for t in cols], 1) for seq in (gt, r_true, res[-1], res[1])], 0)
cv2.imwrite(f'{out}/bande_scene0.png', cv2.resize(strip[:, :, ::-1], (strip.shape[1] * 3, strip.shape[0] * 3), interpolation=cv2.INTER_NEAREST))
print('ok', sorted(os.listdir(out)))
