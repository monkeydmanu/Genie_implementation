"""Drive the Enduro world model in real time with the keyboard (OpenCV window, no extra dependency).

Keys (hold them; key repeat keeps them active):
  left / right arrows  (or q/a, d)  steer
  up arrow (or z/w)                 gas          down arrow (or s)  brake
  g  toggle permanent gas    r  restart from another real scene    Esc  quit
The model starts from real frames of data/enduro_test.h5, then only ever sees its own generated frames.

Usage:
  python scripts/play_enduro.py
  python scripts/play_enduro.py --steps 10            # better images, slower
  python scripts/play_enduro.py --headless 40         # no window: scripted commands, prints timing, saves last frame
"""
import argparse
import time
import cv2
import h5py
import numpy as np
import torch
from utils.utils import load_videotokenizer_from_checkpoint, load_dynamics_from_checkpoint

KEYS = {  # cv2.waitKeyEx codes (Linux/X11) and letters, QWERTY + AZERTY
    'left': {65361, 2424832, ord('q'), ord('a')}, 'right': {65363, 2555904, ord('d')},
    'gas': {65362, 2490368, ord('z'), ord('w')}, 'brake': {65364, 2621440, ord('s')},
}
HOLD = 0.6  # s a key stays "held" after its last event (covers the OS key-repeat delay)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokenizer', default='checkpoints/tokenizer/video_tokenizer_step_10000')
    p.add_argument('--dynamics', default='checkpoints/dynamique_v3/dynamics_step_15000')
    p.add_argument('--ctx', type=int, default=3, help='context frames (3 for the current best model)')
    p.add_argument('--steps', type=int, default=4, help='MaskGIT decoding steps per frame: fewer = faster')
    p.add_argument('--temperature', type=float, default=0.5)
    p.add_argument('--fps', type=float, default=7.5, help='target rate; the real game runs 7.5 model steps per second')
    p.add_argument('--scale', type=int, default=8)
    p.add_argument('--headless', type=int, default=0, help='run N scripted steps without a window (test)')
    args = p.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    vt, _ = load_videotokenizer_from_checkpoint(args.tokenizer, dev); vt.eval()
    dyn, _ = load_dynamics_from_checkpoint(args.dynamics, dev); dyn.eval()
    i2l = lambda i: vt.quantizer.get_latents_from_indices(i, dim=-1)
    real = h5py.File('data/enduro_test.h5', 'r')['frames']
    rng = np.random.default_rng()

    def restart():
        s = int(rng.integers(0, len(real) - args.ctx))
        f = torch.from_numpy(real[s:s + args.ctx]).to(dev).permute(0, 3, 1, 2).float()[None] / 127.5 - 1
        return f, [torch.tensor([0., 1., 0.], device=dev)] * (args.ctx - 1)  # context assumed driven with gas, no steering

    frames, acts = restart()
    last = {k: -1e9 for k in KEYS}
    gas_lock, n, t_model = True, 0, []
    if not args.headless:
        cv2.namedWindow('Enduro world model', cv2.WINDOW_AUTOSIZE)

    while True:
        t0 = time.time()
        if args.headless:  # scripted: 10 left, 10 straight, 10 right, ...
            phase = (n // 10) % 3
            steer, gas, brake = [-1, 0, 1][phase], 1, 0
        else:
            now = time.time()
            held = {k: now - last[k] < HOLD for k in KEYS}
            steer = int(held['right']) - int(held['left'])
            brake = int(held['brake'])
            gas = int((held['gas'] or gas_lock) and not brake)

        cmd = torch.tensor([steer, gas, brake], dtype=torch.float32, device=dev)
        cond = torch.stack(acts[-(args.ctx - 1):] + [cmd])[None] if args.ctx > 1 else cmd[None, None]  # [1, ctx, 3]
        with torch.no_grad():
            nxt = dyn.forward_inference(context_latents=i2l(vt.tokenize(frames)), prediction_horizon=1, num_steps=args.steps,
                                        index_to_latents_fn=i2l, conditioning=cond, temperature=args.temperature)
            new = vt.detokenize(nxt)[:, -1:]
        frames, acts = torch.cat([frames[:, 1:], new], 1), acts[1:] + [cmd]
        if dev == 'cuda':
            torch.cuda.synchronize()
        t_model.append(time.time() - t0)
        n += 1

        im = ((new[0, 0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()[:, :, ::-1]
        if args.headless:
            if n >= args.headless:
                cv2.imwrite('play_enduro_last.png', cv2.resize(im, (512, 512), interpolation=cv2.INTER_NEAREST))
                print(f'{n} images, {1000 * np.mean(t_model[2:]):.0f} ms/image en moyenne -> {1 / np.mean(t_model[2:]):.1f} images/s ; '
                      f'dernière image: play_enduro_last.png')
                return
            continue

        big = cv2.resize(im, (64 * args.scale, 64 * args.scale), interpolation=cv2.INTER_NEAREST)
        hud = f"volant {['<-', '|', '->'][steer + 1]}  {'GAZ' if gas else ''}{'FREIN' if brake else ''}  " \
              f"{'(gaz auto)' if gas_lock else ''}  {1 / max(np.mean(t_model[-10:]), 1e-3):.1f} img/s"
        cv2.putText(big, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(big, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow('Enduro world model', big)

        # read keys until the frame period is over (at least one poll)
        deadline = t0 + 1 / args.fps
        while True:
            k = cv2.waitKeyEx(max(1, int(1000 * (deadline - time.time()))))
            if k == 27 or cv2.getWindowProperty('Enduro world model', cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return
            if k == ord('g'):
                gas_lock = not gas_lock
            elif k == ord('r'):
                frames, acts = restart()
            elif k != -1:
                for name, codes in KEYS.items():
                    if k in codes:
                        last[name] = time.time()
            if time.time() >= deadline:
                break


if __name__ == '__main__':
    main()
