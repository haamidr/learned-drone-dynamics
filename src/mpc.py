"""Model-predictive control with the learned dynamics: does a better model fly better?

    python -m src.mpc                         # -> results/mpc.md, results/mpc.png
    python -m src.mpc --episodes 2 --quick    # smoke run

Task: start in hover at (0, 5) m, fly to (1, 5.5) m and hold it for 5 s, with noisy sensors
(the same noise as live traffic) and the drone's true mass and wind unknown to the controller.

The planner is the same for every model: the cross-entropy method (CEM) over thrust sequences
of HORIZON steps (0.75 s). Each control step it samples SAMPLES sequences around the previous
plan, rolls them out through the model, keeps the best tenth, refits, ITERS times, applies the
first thrusts and plans again from the next observed state (receding horizon). Thrusts stay
within the hover controller's limits (0.5-1.5x hover), the range the models were trained on.
History models get their context from the last K observed steps, held fixed over the plan.

Controllers compared:
- PD / PID: cascaded position controllers on the nominal model (no wind or mass knowledge;
  the PID's integral removes steady offsets such as a constant wind)
- MPC with: the physics prior alone (nominal mass, no wind), the plain learned MLP (no
  history), the adaptive hybrid model (infers mass and wind from the last 10 steps), the
  ensemble of 5 hybrids (mean prediction, plus a penalty on member disagreement), and the
  true simulator with the true mass and wind (an upper bound no real controller has)

Metrics per condition (EPISODES episodes, same starts and noise for every controller):
- hold error: RMS distance to the target over the last 2 s
- settle time: first time after which the drone stays within 10 cm
- crashes: tilt beyond 1 rad or altitude below 0 (the episode stops)
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.controller import THRUST_HIGH, THRUST_LOW
from src.drift import load_dir
from src.model import PhysicsDynamics
from src.simulator import ARM, DT, G, HOVER, INERTIA, MASS, SENSOR_NOISE, step

TARGET = np.array([1.0, 5.5])
STEPS = 100                     # 5 s
HORIZON, SAMPLES, ITERS, ELITE = 15, 200, 4, 20
SPREAD = 0.08 * HOVER           # initial sampling std around the previous plan; wider spreads
                                # pile samples onto the thrust limits and bias the plan (with
                                # the true model: 7 cm high at 0.65 kg with 0.3 x hover)
HOLD_FROM = STEPS - 40          # last 2 s
CONDITIONS = [  # (label, mass, wind_x, inside the models' training range)
    ("nominal", 0.5, 0.0, True),
    ("1 N wind", 0.5, 1.0, True),
    ("0.65 kg", 0.65, 0.0, True),
    ("0.6 kg, 0.8 N", 0.6, 0.8, True),
    ("1.5 N wind", 0.5, 1.5, False),
    ("2 N wind", 0.5, 2.0, False),
]  # no heavier drone outside the range: 0.75 kg already needs 98% of the thrust limit to hover


# ---- classical baselines ------------------------------------------------------------------

class PositionPID:
    """Cascaded: position error -> desired acceleration -> tilt and total thrust -> PD on tilt.
    Gains from tune_pid (grid search on other seeds, over all conditions)."""

    def __init__(self, kp=1.2, kd=1.8, ki=0.0, k_phi=0.5, k_omega=0.25, tilt=0.35):
        self.kp, self.kd, self.ki, self.k_phi, self.k_omega = kp, kd, ki, k_phi, k_omega
        self.tilt, self.integral = tilt, np.zeros(2)

    def __call__(self, obs, history=None):
        px, pz, vx, vz, phi, omega = obs
        err = TARGET - np.array([px, pz])
        # integrate only while nearly still (no wind-up during the approach, but it does
        # integrate when a steady force holds the drone off target); the limit allows
        # cancelling ~3 N of steady force on the nominal drone
        still = np.abs([vx, vz]) < 0.3
        self.integral = np.clip(self.integral + still * err * DT, -6.0, 6.0)
        ax = self.kp * err[0] - self.kd * vx + self.ki * self.integral[0]
        az = self.kp * err[1] - self.kd * vz + self.ki * self.integral[1]
        phi_ref = np.clip(-ax / G, -self.tilt, self.tilt)
        total = MASS * (G + az) / max(np.cos(phi), 0.5)
        diff = -self.k_phi * (phi - phi_ref) - self.k_omega * omega
        return np.clip(np.array([total - diff, total + diff]) / 2, THRUST_LOW, THRUST_HIGH)


def tune_pid(integral, seeds=(500, 501)):
    """Grid search for the classical baselines: lowest mean hold error over every condition
    (a crash counts as 3 m), on seeds the evaluation does not use."""
    best = None
    grid = [(k_phi, k_omega, kp, kd, ki, tilt)
            for k_phi, k_omega in ((0.5, 0.25), (1.5, 0.35), (2.5, 0.5), (4.0, 0.7))
            for kp in (1.2, 2.5, 4.0, 6.0, 8.0) for kd in (2.5, 3.5, 5.0)
            for ki in ((1.0, 2.5, 5.0) if integral else (0.0,)) for tilt in (0.35, 0.6)]
    for k_phi, k_omega, kp, kd, ki, tilt in grid:
        gains = dict(kp=kp, kd=kd, ki=ki, k_phi=k_phi, k_omega=k_omega, tilt=tilt)
        errs = []
        for _, mass, wind, _ in CONDITIONS:
            for sd in seeds:
                hold, _, _ = metrics(*episode(PositionPID(**gains), mass, wind, sd))
                errs.append(3.0 if np.isnan(hold) else hold)
        if best is None or np.mean(errs) < best[0]:
            best = (np.mean(errs), gains)
    return best[1]


# ---- the true dynamics in torch, for the oracle -------------------------------------------

class TrueDynamics(torch.nn.Module):
    """The simulator's RK4 step with the true mass and wind, batched (the oracle's model)."""

    def __init__(self, mass, wind_x):
        super().__init__()
        self.mass, self.wind = mass, wind_x
        self.history_len, self.context_dim = 0, 0

    def f(self, x, u):
        total = u[..., 0] + u[..., 1]
        ax = (-total * torch.sin(x[..., 4]) + self.wind) / self.mass
        az = total * torch.cos(x[..., 4]) / self.mass - G
        alpha = (u[..., 1] - u[..., 0]) * ARM / INERTIA
        return torch.stack([x[..., 2], x[..., 3], ax, az, x[..., 5], alpha], -1)

    def forward(self, x, u, context=None):
        k1 = self.f(x, u)
        k2 = self.f(x + DT / 2 * k1, u)
        k3 = self.f(x + DT / 2 * k2, u)
        k4 = self.f(x + DT * k3, u)
        return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ---- CEM-MPC ------------------------------------------------------------------------------

def stage_cost(x, u, u_prev):
    """No cost on tilt or on thrust away from hover: holding position against wind or extra
    mass needs both, so such terms make a perfect model settle off target. Instead: smooth
    thrusts, and a soft limit on tilt beyond 0.6 rad (the models saw little beyond)."""
    pos = (x[..., 0] - TARGET[0]) ** 2 + (x[..., 1] - TARGET[1]) ** 2
    tilt = torch.relu(x[..., 4].abs() - 0.6)
    return (10 * pos + 0.5 * (x[..., 2] ** 2 + x[..., 3] ** 2) + 0.1 * x[..., 5] ** 2
            + 50 * tilt ** 2 + 0.2 * ((u - u_prev) ** 2).sum(-1))


class CEMController:
    def __init__(self, model, unc_weight=0.0, seed=0):
        self.model, self.unc_weight = model.eval(), unc_weight
        self.K = getattr(model, "history_len", 0)
        self.ensemble = hasattr(model, "predict_with_uncertainty")
        self.gen = torch.Generator().manual_seed(seed)
        self.mean = torch.full((HORIZON, 2), HOVER)
        self.u_last = torch.full((2,), HOVER)

    def context(self, history):
        if not self.K:
            return None
        S, A = history
        if len(A) < self.K:
            return self.model.default_context[None]
        hs = torch.tensor(np.array(S[-self.K - 1:]), dtype=torch.float32)[None]
        ha = torch.tensor(np.array(A[-self.K:]), dtype=torch.float32)[None]
        return self.model.make_context(hs, ha)

    @torch.no_grad()
    def __call__(self, obs, history):
        ctx = self.context(history)
        std = torch.full((HORIZON, 2), SPREAD)
        mean = self.mean
        x0 = torch.tensor(obs, dtype=torch.float32)
        for _ in range(ITERS):
            U = (mean + std * torch.randn(SAMPLES, HORIZON, 2, generator=self.gen))
            U = U.clamp(THRUST_LOW, THRUST_HIGH)
            U[0] = mean.clamp(THRUST_LOW, THRUST_HIGH)  # always keep the current plan as a candidate
            cost = self.rollout_cost(x0, U, ctx)
            elite = U[cost.argsort()[:ELITE]]
            mean = 0.2 * mean + 0.8 * elite.mean(0)
            std = 0.2 * std + 0.8 * elite.std(0) + 0.01
        self.mean = torch.cat([mean[1:], mean[-1:]])  # warm start: shift the plan by one step
        self.u_last = mean[0].clamp(THRUST_LOW, THRUST_HIGH)
        return self.u_last.numpy().astype(float)

    def rollout_cost(self, x0, U, ctx):
        x = x0.expand(len(U), 6)
        c = None if ctx is None else ctx.expand(len(U), -1)
        cost = torch.zeros(len(U))
        u_prev = self.u_last.expand(len(U), 2)
        for t in range(HORIZON):
            if self.ensemble and self.unc_weight:
                x, unc = self.model.predict_with_uncertainty(x, U[:, t], c)
                cost = cost + self.unc_weight * unc
            else:
                x = self.model(x, U[:, t], c)
            cost = cost + stage_cost(x, U[:, t], u_prev) * (5.0 if t == HORIZON - 1 else 1.0)
            u_prev = U[:, t]
        return torch.nan_to_num(cost, nan=1e9)


# ---- episodes -----------------------------------------------------------------------------

def episode(controller, mass, wind_x, seed):
    rng = np.random.default_rng(seed)
    x = np.array([0.0, 5.0, *rng.uniform(-0.1, 0.1, 2), *rng.uniform(-0.05, 0.05, 2)])
    S_obs, A, truth = [], [], [x]
    noise = rng.normal(0.0, SENSOR_NOISE, (STEPS + 1, 6))
    for t in range(STEPS):
        S_obs.append(x + noise[t])
        u = controller(S_obs[-1], (S_obs, A))
        A.append(u)
        x = step(x, u, mass=mass, wind=(wind_x, 0.0))
        truth.append(x)
        if abs(x[4]) > 1.0 or x[1] < 0:
            return np.array(truth), True
    return np.array(truth), False


def metrics(traj, crashed):
    d = np.linalg.norm(traj[:, :2] - TARGET, axis=1)
    if crashed:
        return np.nan, np.nan, d
    hold = float(np.sqrt(np.mean(d[HOLD_FROM:] ** 2)))
    outside = np.nonzero(d > 0.10)[0]
    settle = (outside[-1] + 1) * DT if len(outside) else 0.0
    return hold, (settle if settle < STEPS * DT else np.nan), d


def controllers(args):
    ens, _, _ = load_dir(Path(args.ensemble))
    hyb, _, _ = load_dir(Path(args.hybrid))
    plain, _, _ = load_dir(Path(args.plain))
    pd, pid = tune_pid(False), tune_pid(True)
    print(f"tuned PD {pd}\ntuned PID {pid}", flush=True)
    out = {
        "PD": lambda c: PositionPID(**pd),
        "PID": lambda c: PositionPID(**pid),
        "MPC: physics prior": lambda c: CEMController(PhysicsDynamics()),
        "MPC: plain MLP": lambda c: CEMController(plain),
        "MPC: adaptive hybrid": lambda c: CEMController(hyb),
        "MPC: ensemble + uncertainty": lambda c: CEMController(ens, unc_weight=args.unc_weight),
        "MPC: true model (oracle)": lambda c: CEMController(TrueDynamics(c[1], c[2])),
    }
    return out


def run(args):
    ctrl = controllers(args)
    conds = CONDITIONS[:3] if args.quick else CONDITIONS
    rows, dists = [], {}
    for cond in conds:
        label, mass, wind, inside = cond
        for name, make in ctrl.items():
            t0 = time.time()
            res = [metrics(*episode(make(cond), mass, wind, seed=1000 + e)) for e in range(args.episodes)]
            hold = np.array([r[0] for r in res])
            settle = np.array([r[1] for r in res])
            crashes = int(np.isnan(hold).sum())
            dists[(label, name)] = res[0][2]
            rows.append(dict(cond=label, inside=inside, ctrl=name, crashes=crashes,
                             hold=np.nanmean(hold) if crashes < len(res) else np.nan,
                             settle=np.nanmean(settle) if np.isfinite(settle).any() else np.nan,
                             unsettled=int(np.sum(~np.isfinite(settle)) - crashes)))
            r = rows[-1]
            print(f"{label:15s} {name:28s} hold {r['hold'] * 100:6.2f} cm  settle {r['settle']:.2f} s  "
                  f"crashes {crashes}  ({time.time() - t0:.0f} s)", flush=True)
    return rows, dists


def report(rows, dists, args):
    names = list(dict.fromkeys(r["ctrl"] for r in rows))
    conds = list(dict.fromkeys(r["cond"] for r in rows))
    inside = {r["cond"]: r["inside"] for r in rows}
    cell = {(r["cond"], r["ctrl"]): r for r in rows}

    def fmt(r):
        if r["crashes"] == args.episodes:
            return "crash"
        s = f"{r['hold'] * 100:.1f}"
        if r["crashes"]:
            s += f" ({r['crashes']} crash)"
        return s

    lines = ["# Model-predictive control with the learned models", "",
             "Generated by `python -m src.mpc`. Fly from hover at (0, 5) m to (1, 5.5) m and hold, "
             "noisy sensors, true mass and wind unknown to every controller except the oracle. "
             f"{args.episodes} episodes per cell (same starts and noise for every controller).", "",
             "**Hold error**: RMS distance to the target over the last 2 s, in cm (lower is better).", "",
             "| controller | " + " | ".join(c + ("" if inside[c] else " (outside training)") for c in conds) + " |",
             "|---|" + "---|" * len(conds)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(fmt(cell[(c, n)]) for c in conds) + " |")
    lines += ["", "**Settle time**: seconds until the drone stays within 10 cm of the target "
              "(- = never within the 5 s).", "",
              "| controller | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for n in names:
        vals = [cell[(c, n)]["settle"] for c in conds]
        lines.append(f"| {n} | " + " | ".join("-" if not np.isfinite(v) else f"{v:.2f}" for v in vals) + " |")
    lines.append("")
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    show = [c for c in ("1 N wind", "1.5 N wind") if c in conds] or conds[:1]
    fig, axes = plt.subplots(1, len(show), figsize=(6 * len(show), 4), squeeze=False)
    for ax, c in zip(axes[0], show):
        for n in names:
            d = dists[(c, n)]
            ax.semilogy(np.arange(len(d)) * DT, np.maximum(d, 1e-3) * 100, label=n,
                        ls="--" if "oracle" in n else ("-." if n in ("PD", "PID") else "-"))
        ax.axhline(10, color="0.6", lw=0.8)
        ax.set(title=f"{c} (episode 1)", xlabel="time (s)", ylabel="distance to target (cm)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=110)
    print(f"saved {args.out}, {args.plot}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="first 3 conditions only")
    p.add_argument("--ensemble", default="models/ensemble")
    p.add_argument("--hybrid", default="models/hybrid")
    p.add_argument("--plain", default="models/mixed-mass-wind",
                   help="plain MLP trained on the same data as the hybrid (mixed-mass-wind-s0)")
    p.add_argument("--unc-weight", type=float, default=50.0)
    p.add_argument("--out", default="results/mpc.md")
    p.add_argument("--plot", default="results/mpc.png")
    args = p.parse_args()
    torch.set_num_threads(4)
    rows, dists = run(args)
    report(rows, dists, args)


if __name__ == "__main__":
    main()
