"""Training data from the benchmark's 3D simulator, in this repo's format.

    python -m benchmarks.safe_control_gym_3d.collect --episodes 800 --out data/scg3d/train.npz

As the 2D version (benchmarks/safe_control_gym/collect.py): each episode a random mass
(0.022-0.032 kg), a random constant horizontal force (up to 0.06 N, any direction), a random
reference (figure-8 or circle, 0.5-1.0 m) and a random initial state as in the task, flown by
the benchmark's 3D PID with thrust noise (5% of hover). Never the evaluation runs (own seeds).
Episodes are cut into 50-step windows (1 s).

Two 3D-specific steps: yaw is unwrapped over each episode (the benchmark reports it in
[-pi, pi], and a jump of 2 pi is not motion), and windows outside the flight envelope (tilt
over 1 rad, body rates over 10 rad/s: mostly the last moments of episodes that crash) are
dropped. Euler angles are singular at 90 degrees of pitch, and a first model trained with those
windows collapsed: its multi-step loss went through them and reached 1e4.
"""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.safe_control_gym.common import NOMINAL_MASS
from benchmarks.safe_control_gym_3d.common import env_func, to_ours

WINDOW = 50
MASS_RANGE, MAX_FORCE = (0.022, 0.032), 0.06
MAX_TILT, MAX_RATE = 1.0, 10.0  # flight envelope of the training windows (rad, rad/s)


def in_envelope(s):
    """A window (T+1, 12), our order, inside the envelope: roll and pitch, body rates."""
    return np.abs(s[:, 6:8]).max() < MAX_TILT and np.abs(s[:, 9:12]).max() < MAX_RATE


def collect(episodes, seed=0, noise=0.05, log=print):
    from safe_control_gym.utils.registration import make
    rng = np.random.default_rng(seed)
    S, A, meta = [], [], []
    for e in range(episodes):
        mass = rng.uniform(*MASS_RANGE)
        mag, ang = MAX_FORCE * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)  # uniform over the disc
        force = (mag * np.cos(ang), mag * np.sin(ang))
        info = {"trajectory_type": str(rng.choice(["figure8", "circle"])),
                "trajectory_scale": float(rng.uniform(0.5, 1.0))}
        f = env_func(force=force, mass=mass, seed=200_000 + seed * 10_000 + e, task_info=info)
        env, ctrl = f(), make("pid", f)
        obs, inf = env.reset()
        ctrl.reset()
        hover = mass * 9.8 / 4
        lo, hi = env.physical_action_bounds
        states, thrusts = [obs], []
        for _ in range(int(env.CTRL_FREQ * env.EPISODE_LEN_SEC)):
            u = np.clip(ctrl.select_action(obs, inf) + rng.normal(0, noise * hover, 4), lo, hi)
            obs, _, done, inf = env.step(u)
            states.append(obs)
            thrusts.append(u)
            if done:
                break
        env.close()
        ctrl.close()
        s, a = to_ours(np.array(states)), np.array(thrusts, dtype=np.float64)
        s[:, 8] = np.unwrap(s[:, 8])  # yaw, continuous
        for i in range(0, len(a) - WINDOW + 1, WINDOW):
            if not in_envelope(s[i:i + WINDOW + 1]):
                continue
            S.append(s[i:i + WINDOW + 1])
            A.append(a[i:i + WINDOW])
            meta.append((mass, *force))
        if (e + 1) % 50 == 0:
            log(f"{e + 1}/{episodes} episodes, {len(S)} windows")
    return np.array(S), np.array(A), np.array(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/scg3d/train.npz")
    args = p.parse_args()
    S, A, meta = collect(args.episodes, args.seed, log=lambda m: print(m, flush=True))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    X, U, Y = S[:, :-1].reshape(-1, 12), A.reshape(-1, 4), S[:, 1:].reshape(-1, 12)
    np.savez(args.out, states=X, thrusts=U, next_states=Y, wind=np.zeros((len(X), 2)),
             traj_states=S, traj_thrusts=A, traj_wind=np.zeros((len(S), 2)),
             mass=NOMINAL_MASS, traj_mass=meta[:, 0], traj_force_x=meta[:, 1], traj_force_y=meta[:, 2])
    print(f"saved {args.out}: {len(S)} windows of {A.shape[1]} steps ({len(X)} transitions)")


if __name__ == "__main__":
    main()
