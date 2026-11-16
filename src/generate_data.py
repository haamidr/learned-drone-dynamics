"""Generate training data and save it to an .npz file (default data/nominal.npz).

Two kinds of data:
  * uniform samples: random states and thrusts covering the whole state box, one step each
  * trajectories: realistic flights under the hover controller (with extra thrust noise),
    used both as extra one-step samples and for multi-step training

Wind (a constant force in newtons, `wind=(wx, wz)`) is either fixed with --wind, or drawn
at random per sample / per trajectory with --wind-max. The wind used is saved alongside.
Mass works the same way: fixed with --mass, or random per sample / trajectory with
--mass-range. --sensor-noise adds the simulator's SENSOR_NOISE to trajectory observations
(as in live traffic); the uniform samples stay exact.
"""
import argparse
from pathlib import Path

import numpy as np

from src.controller import THRUST_HIGH, THRUST_LOW, fly
from src.simulator import DT, MASS, SENSOR_NOISE, step

# sampling ranges for state x = [px, pz, vx, vz, phi, omega]
STATE_LOW = np.array([-5.0, 0.0, -3.0, -3.0, -0.6, -3.0])
STATE_HIGH = np.array([5.0, 10.0, 3.0, 3.0, 0.6, 3.0])

# trajectory start states are milder than the uniform box so flights stay realistic
TRAJ_START_LOW = np.array([-5.0, 0.0, -1.5, -1.5, -0.3, -1.0])
TRAJ_START_HIGH = np.array([5.0, 10.0, 1.5, 1.5, 0.3, 1.0])
TRAJ_NOISE = 0.15  # 3x the evaluation noise, so training flights explore more


def sample_wind(n, rng, wind=(0.0, 0.0), wind_max=None):
    """(n, 2) wind forces: fixed `wind`, or uniform in [-wind_max, wind_max] per component."""
    if wind_max is not None:
        return rng.uniform(-np.asarray(wind_max), wind_max, size=(n, 2))
    return np.tile(np.asarray(wind, dtype=float), (n, 1))


def sample_mass(n, rng, mass=MASS, mass_range=None):
    """(n,) masses: fixed `mass`, or uniform in mass_range = (low, high)."""
    if mass_range is not None:
        return rng.uniform(*mass_range, size=n)
    return np.full(n, float(mass))


def generate_uniform(n_samples, rng, winds, dt=DT, masses=None):
    masses = np.full(n_samples, MASS) if masses is None else masses
    X = rng.uniform(STATE_LOW, STATE_HIGH, size=(n_samples, 6))
    U = rng.uniform(THRUST_LOW, THRUST_HIGH, size=(n_samples, 2))
    Y = np.array([step(x, u, dt=dt, wind=w, mass=m)
                  for x, u, w, m in zip(X, U, winds, masses)]).reshape(-1, 6)
    return X, U, Y


def generate_trajectories(n_traj, length, rng, winds=None, noise=TRAJ_NOISE, masses=None,
                          sensor_noise=None):
    """Returns states (n_traj, length + 1, 6) and thrusts (n_traj, length, 2)."""
    winds = np.zeros((n_traj, 2)) if winds is None else winds
    masses = np.full(n_traj, MASS) if masses is None else masses
    S, A = [], []
    for w, m in zip(winds, masses):
        s, a = fly(rng.uniform(TRAJ_START_LOW, TRAJ_START_HIGH), length, rng, noise, wind=w, mass=m)
        if sensor_noise is not None:
            s = s + rng.normal(0.0, sensor_noise, s.shape)
        S.append(s)
        A.append(a)
    return np.array(S).reshape(n_traj, length + 1, 6), np.array(A).reshape(n_traj, length, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50_000, help="uniform one-step samples")
    parser.add_argument("--n-traj", type=int, default=500, help="controller trajectories")
    parser.add_argument("--traj-len", type=int, default=100, help="steps per trajectory")
    parser.add_argument("--wind", type=float, nargs=2, default=(0.0, 0.0), metavar=("WX", "WZ"),
                        help="fixed wind force in N")
    parser.add_argument("--wind-max", type=float, nargs=2, default=None, metavar=("WX", "WZ"),
                        help="random wind per sample/trajectory, uniform in +-these values")
    parser.add_argument("--mass", type=float, default=MASS, help="drone mass in kg (drift)")
    parser.add_argument("--mass-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                        help="random mass per sample/trajectory, uniform in [LO, HI] kg")
    parser.add_argument("--sensor-noise", action="store_true",
                        help="add sensor noise to trajectory observations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/nominal.npz")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    W = sample_wind(args.n, rng, args.wind, args.wind_max)
    M = sample_mass(args.n, rng, args.mass, args.mass_range)
    X, U, Y = generate_uniform(args.n, rng, W, masses=M)
    W_traj = sample_wind(args.n_traj, rng, args.wind, args.wind_max)
    M_traj = sample_mass(args.n_traj, rng, args.mass, args.mass_range)
    S, A = generate_trajectories(args.n_traj, args.traj_len, rng, W_traj, masses=M_traj,
                                 sensor_noise=SENSOR_NOISE if args.sensor_noise else None)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, states=X, thrusts=U, next_states=Y, wind=W,
             traj_states=S, traj_thrusts=A, traj_wind=W_traj, mass=args.mass, sample_mass=M,
             traj_mass=M_traj, sensor_noise=SENSOR_NOISE if args.sensor_noise else 0.0, dt=DT)
    print(f"saved {args.n} uniform samples and {args.n_traj} x {args.traj_len}-step "
          f"trajectories to {args.out}")


if __name__ == "__main__":
    main()
