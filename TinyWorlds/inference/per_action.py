"""Hold each of the 9 Enduro commands for STEPS steps from the same real scenes (true context), on one dynamics model.
Prints road-line shift and frame change per command, writes a 3x3 GIF per scene and a still grid at the last step.
Usage: per_action.py <tokenizer> <dynamics> <ctx> <out_dir> [steps]"""
import sys, os, h5py, torch, numpy as np, cv2
from PIL import Image
sys.path.insert(0, '.')
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

vt_p, dyn_p, CTX, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 20
os.makedirs(out, exist_ok=True); dev = 'cuda'
NAMES = ['NOOP', 'FIRE (gaz)', 'RIGHT', 'LEFT', 'DOWN (frein)', 'DOWNRIGHT', 'DOWNLEFT', 'RIGHTFIRE', 'LEFTFIRE']
STEER = {2: 1, 5: 1, 7: 1, 3: -1, 6: -1, 8: -1}
vec = lambda a: [STEER.get(int(a), 0), a in (1, 7, 8), a in (4, 5, 6)] if a >= 0 else [0, 0, 0]
vt, _ = load_videotokenizer_from_checkpoint(vt_p, dev); vt.eval()
dyn, _ = load_dynamics_from_checkpoint(dyn_p, dev); dyn.eval()
f = h5py.File('data/enduro_test.h5'); FR, A, EP = f['frames'][:], f['actions'][:], f['episode'][:]
starts = [s for s in range(300, len(FR) - CTX - 1, 1100) if EP[s] == EP[s + CTX]][:4]
S = len(starts)
ctx = torch.from_numpy(np.stack([FR[s:s + CTX] for s in starts])).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
ctx_act = torch.tensor([[vec(a) for a in A[s:s + CTX - 1]] for s in starts], dtype=torch.float32, device=dev)  # [S, CTX-1, 3]
i2l = lambda i: vt.quantizer.get_latents_from_indices(i, dim=-1)
img = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()

# batch = every (action, scene) pair; context commands are the real ones, then the chosen command is held
frames = ctx.repeat(9, 1, 1, 1, 1)                                     # [9S, CTX, C, H, W], index = a*S + s
held = torch.tensor([vec(a) for a in range(9)], device=dev).repeat_interleave(S, 0)  # [9S, 3]
cond = torch.cat([ctx_act.repeat(9, 1, 1), held[:, None].expand(-1, STEPS, -1)], 1)  # [9S, CTX-1+STEPS, 3]
torch.manual_seed(0)
with torch.no_grad():
    for k in range(STEPS):
        nxt = dyn.forward_inference(context_latents=i2l(vt.tokenize(frames[:, -CTX:])), prediction_horizon=1, num_steps=int(os.environ.get('NSTEPS', 10)),
                                    index_to_latents_fn=i2l, conditioning=cond[:, k:k + CTX], temperature=0.5)
        frames = torch.cat([frames, vt.detokenize(nxt)[:, -1:]], 1)
U = np.stack([[img(frames[i, t]) for t in range(frames.shape[1])] for i in range(9 * S)])  # [9S, CTX+STEPS, H, W, 3]


def road_x(im):  # centroid of thin road lines, rows 25-50
    band = im[25:50].astype(np.float32); line = np.abs(band - np.median(band, 1, keepdims=True)).sum(2) > 60
    return (line.sum(0) * np.arange(64)).sum() / max(line.sum(), 1)


print(f'{STEPS} pas, {S} scènes, contexte {CTX}')
print(f'{"commande":14s} décalage route   changement image/pas')
for a in range(9):
    idx = range(a * S, (a + 1) * S)
    dx = np.mean([road_x(U[i, -1]) - road_x(U[i, CTX - 1]) for i in idx])
    ch = np.mean([np.abs(U[i, CTX:].astype(int) - U[i, CTX - 1:-1].astype(int)).mean() for i in idx])
    print(f'{NAMES[a]:14s} {dx:+7.2f} px        {ch:.2f}')


def tile(im, text):
    im = cv2.resize(im, (192, 192), interpolation=cv2.INTER_NEAREST)
    band = np.full((20, 192, 3), 255, np.uint8)
    cv2.putText(band, text, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([band, im], 0)


for s in range(S):
    pics = []
    for t in range(CTX - 1, CTX + STEPS):
        grid = np.concatenate([np.concatenate([tile(U[(r * 3 + c) * S + s, t], NAMES[r * 3 + c]) for c in range(3)], 1) for r in range(3)], 0)
        bar = np.full((20, grid.shape[1], 3), 230, np.uint8)
        cv2.putText(bar, 'image reelle' if t < CTX else f'pas {t - CTX + 1}/{STEPS}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        pics.append(Image.fromarray(np.concatenate([bar, grid], 0)))
    pics[0].save(f'{out}/actions_scene{s}.gif', save_all=True, append_images=pics[1:], duration=[700] + [220] * STEPS, loop=0)
still = np.concatenate([np.concatenate([tile(U[s, CTX - 1], 'depart')] + [tile(U[a * S + s, -1], NAMES[a]) for a in range(9)], 1) for s in range(S)], 0)
Image.fromarray(still).save(f'{out}/actions_pas{STEPS}.png')
print('ok', out)
