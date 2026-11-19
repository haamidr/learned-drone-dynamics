"""Training data from the benchmark's own simulator, in this repo's format.

    python -m benchmarks.safe_control_gym.collect --episodes 600 --out data/scg/train.npz

Each episode: random mass in the benchmark's randomization range (0.022-0.032 kg), random
constant side force (|fx| <= 0.06 N), random reference (figure-8 or circle, 0.5-1.0 m), random
initial state as in the task, flown by the benchmark's PID with thrust noise (5% of hover) so
the data covers more than one controller's behaviour. Never the exact evaluation runs: those
use their own seeds. Episodes are cut into 50-step windows (1 s) for training.
"""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.safe_control_gym.common import NOMINAL_MASS, env_func, thrusts_to_ours, to_ours

WINDOW = 50


def collect(episodes, seed=0, noise=0.05, log=print):
    from safe_control_gym.utils.registration import make
    rng = np.random.default_rng(seed)
    S, A, meta = [], [], []
    for e in range(episodes):
        mass, fx = rng.uniform(0.022, 0.032), rng.uniform(-0.06, 0.06)
        info = {"trajectory_type": str(rng.choice(["figure8", "circle"])),
                "trajectory_scale": float(rng.uniform(0.5, 1.0))}
        f = env_func(fx=fx, mass=mass, seed=100_000 + seed * 10_000 + e, task_info=info)
        env, ctrl = f(), make("pid", f)
        obs, inf = env.reset()
        ctrl.reset()
        hover = mass * 9.8 / 2
        lo, hi = env.physical_action_bounds
        states, thrusts = [obs], []
        for _ in range(int(env.CTRL_FREQ * env.EPISODE_LEN_SEC)):
            u = np.clip(ctrl.select_action(obs, inf) + rng.normal(0, noise * hover, 2), lo, hi)
            obs, _, done, inf = env.step(u)
            states.append(obs)
            thrusts.append(u)
            if done:
                break
        env.close()
        ctrl.close()
        s, a = to_ours(np.array(states)), thrusts_to_ours(np.array(thrusts))
        for i in range(0, len(a) - WINDOW + 1, WINDOW):
            S.append(s[i:i + WINDOW + 1])
            A.append(a[i:i + WINDOW])
            meta.append((mass, fx))
        if (e + 1) % 50 == 0:
            log(f"{e + 1}/{episodes} episodes, {len(S)} windows")
    return np.array(S), np.array(A), np.array(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/scg/train.npz")
    args = p.parse_args()
    S, A, meta = collect(args.episodes, args.seed, log=lambda m: print(m, flush=True))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    X, U, Y = S[:, :-1].reshape(-1, 6), A.reshape(-1, 2), S[:, 1:].reshape(-1, 6)
    np.savez(args.out, states=X, thrusts=U, next_states=Y, wind=np.zeros((len(X), 2)),
             traj_states=S, traj_thrusts=A, traj_wind=np.zeros((len(S), 2)),
             mass=NOMINAL_MASS, sample_mass=np.repeat(meta[:, 0], A.shape[1]),
             traj_mass=meta[:, 0], traj_force_x=meta[:, 1])
    print(f"saved {args.out}: {len(S)} windows of {A.shape[1]} steps ({len(X)} transitions)")


if __name__ == "__main__":
    main()
