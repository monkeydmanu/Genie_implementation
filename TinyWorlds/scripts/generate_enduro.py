"""Generate Enduro (Atari) gameplay frames for latent-action training.
True actions are saved next to the frames ONLY to grade the learned latent actions afterwards; training never reads them.
One stored frame = one env step (frameskip 8), and the action stored at index i is the one taken between frame i and i+1.
Usage: python scripts/generate_enduro.py --out data/enduro_frames.h5 --frames 50000 --seed 0
"""
import argparse
import cv2
import h5py
import numpy as np
import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

# NOOP FIRE RIGHT LEFT DOWN DOWNRIGHT DOWNLEFT RIGHTFIRE LEFTFIRE: mostly accelerate, steer often, brake sometimes
ACTION_PROBS = np.array([0.06, 0.26, 0.08, 0.08, 0.04, 0.03, 0.03, 0.21, 0.21])
CROP = (slice(44, 156), slice(8, 160))  # game area: drop the HUD below and the black bar on the left


def to_frame(obs):
    return cv2.resize(obs[CROP], (64, 64), interpolation=cv2.INTER_AREA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--frames', type=int, default=50000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_episode_steps', type=int, default=2500)
    args = p.parse_args()
    assert abs(ACTION_PROBS.sum() - 1) < 1e-9

    rng = np.random.default_rng(args.seed)
    env = gym.make('ALE/Enduro-v5', repeat_action_probability=0.0, frameskip=8)  # no sticky actions: stored action = applied action
    out = h5py.File(args.out, 'w')  # written as we go: 500k frames would not fit in RAM twice
    frames = out.create_dataset('frames', (args.frames, 64, 64, 3), np.uint8, chunks=(256, 64, 64, 3), compression='lzf')
    actions = np.zeros(args.frames, np.int16)
    episode = np.zeros(args.frames, np.int32)
    buf, CH = np.zeros((10000, 64, 64, 3), np.uint8), 10000

    ep, obs, steps, a, hold = 0, env.reset(seed=args.seed)[0], 0, 1, 0
    for i in range(args.frames):
        if hold == 0:  # hold each action 1-6 steps, like a player
            a, hold = int(rng.choice(9, p=ACTION_PROBS)), int(rng.integers(1, 7))
        buf[i % CH], actions[i], episode[i] = to_frame(obs), a, ep
        if i % CH == CH - 1 or i == args.frames - 1:
            frames[i - i % CH:i + 1] = buf[:i % CH + 1]
        obs, _, term, trunc, _ = env.step(a)
        hold -= 1
        steps += 1
        if term or trunc or steps >= args.max_episode_steps:
            ep, steps, hold = ep + 1, 0, 0
            obs = env.reset(seed=args.seed * 1000 + ep)[0]
            actions[i] = -1  # no valid transition from the last frame of an episode
        if i % 5000 == 0:
            print(f'{i}/{args.frames} frames, episode {ep}', flush=True)

    out.create_dataset('actions', data=actions)
    out.create_dataset('episode', data=episode)
    out.attrs['action_meanings'] = env.unwrapped.get_action_meanings()
    out.close()
    print(f'saved {args.out}: {args.frames} frames, {ep + 1} episodes, action counts {np.bincount(actions[actions >= 0], minlength=9).tolist()}')


if __name__ == '__main__':
    main()
