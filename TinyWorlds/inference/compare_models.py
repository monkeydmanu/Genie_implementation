"""Side-by-side: real game | old model (ctx 3) | v2 step 27500 ctx 3 | v2 step 27500 ctx 7, same start, same true commands.
Predicted frames are aligned (same target frames whatever the context). Writes GIFs + a still strip per scene.
Usage: compare_models.py <out_dir> [steps]"""
import sys, os, h5py, torch, numpy as np, cv2
from PIL import Image
sys.path.insert(0, '.')
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

out = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
os.makedirs(out, exist_ok=True); dev, MAXCTX = 'cuda', 7
vt, _ = load_videotokenizer_from_checkpoint('checkpoints/tokenizer/video_tokenizer_step_10000', dev); vt.eval()
MODELS = [('ancien (ctx 3)', 'checkpoints/dynamique_v1/dynamics_step_15000', 3),
          ('v3 ctx 3', 'checkpoints/dynamique_v3/dynamics_step_15000', 3),
          ('v3 ctx 7', 'checkpoints/dynamique_v3/dynamics_step_15000', 7)]
f = h5py.File('data/enduro_test.h5'); FR, A, EP = f['frames'][:], f['actions'][:], f['episode'][:]
STEER = {2: 1, 5: 1, 7: 1, 3: -1, 6: -1, 8: -1}
vec = lambda a: [STEER.get(int(a), 0), a in (1, 7, 8), a in (4, 5, 6)] if a >= 0 else [0, 0, 0]
L = MAXCTX + STEPS
starts = [s for s in range(150, len(FR) - L, 900) if EP[s] == EP[s + L]][:5]
gt = torch.from_numpy(np.stack([FR[s:s + L] for s in starts])).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
act = torch.tensor([[vec(a) for a in A[s:s + L - 1]] for s in starts], dtype=torch.float32, device=dev)
i2l = lambda i: vt.quantizer.get_latents_from_indices(i, dim=-1)
img = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def rollout(dyn, ctx):
    torch.manual_seed(0)
    frames, cond = gt[:, MAXCTX - ctx:MAXCTX].clone(), act[:, MAXCTX - ctx:]
    for k in range(STEPS):
        nxt = dyn.forward_inference(context_latents=i2l(vt.tokenize(frames[:, -ctx:])), prediction_horizon=1, num_steps=int(os.environ.get('NSTEPS', 10)),
                                    index_to_latents_fn=i2l, conditioning=cond[:, k:k + ctx], temperature=0.5)
        frames = torch.cat([frames, vt.detokenize(nxt)[:, -1:]], 1)
    return frames[:, ctx:]  # [N, STEPS] predicted only


cols = [('vrai jeu', gt[:, MAXCTX:])]
for name, path, ctx in MODELS:
    dyn, _ = load_dynamics_from_checkpoint(path, dev); dyn.eval()
    p = rollout(dyn, ctx); cols.append((name, p))
    print(f'{name:16s} MSE {((p - gt[:, MAXCTX:]) ** 2).mean().item():.4f}')


def label(im, text):
    im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_NEAREST)
    band = np.full((22, 256, 3), 255, np.uint8)
    cv2.putText(band, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([band, im], 0)


for n in range(len(starts)):
    pics = []
    for t in range(STEPS):
        row = np.concatenate([label(img(seq[n, t]), name) for name, seq in cols], 1)
        bar = np.full((20, row.shape[1], 3), 230, np.uint8)
        cv2.putText(bar, f'pas {t + 1}/{STEPS}  (memes commandes reelles pour tous)', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        pics.append(Image.fromarray(np.concatenate([bar, row], 0)))
    pics[0].save(f'{out}/comparatif_{n}.gif', save_all=True, append_images=pics[1:], duration=250, loop=0)
    ts = [0, 4, 9, 14, STEPS - 1]
    strip = np.concatenate([np.concatenate([label(img(seq[n, t]), f'{name} p{t + 1}') for t in ts], 1) for name, seq in cols], 0)
    Image.fromarray(strip).save(f'{out}/bande_{n}.png')
print('ok', out)
