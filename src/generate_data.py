"""Generate training data and save it to data/nominal.npz.

Two kinds of data:
  * uniform samples: random states and thrusts covering the whole state box, one step each
  * trajectories: realistic flights under the hover controller (with extra thrust noise),
    used both as extra one-step samples and for multi-step training
"""
import argparse
from pathlib import Path

import numpy as np

from src.controller import THRUST_HIGH, THRUST_LOW, fly
from src.simulator import DT, step

# sampling ranges for state x = [px, pz, vx, vz, phi, omega]
STATE_LOW = np.array([-5.0, 0.0, -3.0, -3.0, -0.6, -3.0])
STATE_HIGH = np.array([5.0, 10.0, 3.0, 3.0, 0.6, 3.0])

# trajectory start states are milder than the uniform box so flights stay realistic
TRAJ_START_LOW = np.array([-5.0, 0.0, -1.5, -1.5, -0.3, -1.0])
TRAJ_START_HIGH = np.array([5.0, 10.0, 1.5, 1.5, 0.3, 1.0])
TRAJ_NOISE = 0.15  # 3x the evaluation noise, so training flights explore more


def generate_uniform(n_samples, rng, dt=DT):
    X = rng.uniform(STATE_LOW, STATE_HIGH, size=(n_samples, 6))
    U = rng.uniform(THRUST_LOW, THRUST_HIGH, size=(n_samples, 2))
    Y = np.stack([step(x, u, dt=dt) for x, u in zip(X, U)])
    return X, U, Y


def generate_trajectories(n_traj, length, rng, noise=TRAJ_NOISE):
    """Returns states (n_traj, length + 1, 6) and thrusts (n_traj, length, 2)."""
    S, A = zip(*(fly(rng.uniform(TRAJ_START_LOW, TRAJ_START_HIGH), length, rng, noise)
                 for _ in range(n_traj)))
    return np.array(S), np.array(A)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50_000, help="uniform one-step samples")
    parser.add_argument("--n-traj", type=int, default=500, help="controller trajectories")
    parser.add_argument("--traj-len", type=int, default=100, help="steps per trajectory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/nominal.npz")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    X, U, Y = generate_uniform(args.n, rng)
    S, A = generate_trajectories(args.n_traj, args.traj_len, rng)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, states=X, thrusts=U, next_states=Y, traj_states=S, traj_thrusts=A, dt=DT)
    print(f"saved {args.n} uniform samples and {args.n_traj} x {args.traj_len}-step "
          f"trajectories to {args.out}")


if __name__ == "__main__":
    main()
