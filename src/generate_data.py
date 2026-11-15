"""Sample random states and thrusts, step the simulator, save data/nominal.npz."""
import argparse
from pathlib import Path

import numpy as np

from src.simulator import step

MASS, G = 0.5, 9.81
HOVER = MASS * G / 2  # thrust per motor that balances gravity

# sampling ranges for state x = [px, pz, vx, vz, phi, omega]
STATE_LOW = np.array([-5.0, 0.0, -3.0, -3.0, -0.6, -3.0])
STATE_HIGH = np.array([5.0, 10.0, 3.0, 3.0, 0.6, 3.0])
THRUST_LOW, THRUST_HIGH = 0.5 * HOVER, 1.5 * HOVER


def generate(n_samples, seed=0, dt=0.05):
    rng = np.random.default_rng(seed)
    X = rng.uniform(STATE_LOW, STATE_HIGH, size=(n_samples, 6))
    U = rng.uniform(THRUST_LOW, THRUST_HIGH, size=(n_samples, 2))
    Y = np.stack([step(x, u, dt=dt) for x, u in zip(X, U)])
    return X, U, Y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/nominal.npz")
    args = parser.parse_args()

    X, U, Y = generate(args.n, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, states=X, thrusts=U, next_states=Y, dt=0.05)
    print(f"saved {args.n} samples to {args.out}")


if __name__ == "__main__":
    main()
