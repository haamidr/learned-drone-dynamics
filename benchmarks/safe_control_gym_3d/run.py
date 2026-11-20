"""Every controller under every condition on the 3D task, scored by the benchmark's own code.

    python -m benchmarks.safe_control_gym_3d.run --episodes 10      # -> results/safe_control_gym_3d.md

As the 2D run (benchmarks/safe_control_gym/run.py): each controller runs through
safe-control-gym's BaseExperiment.run_evaluation on the same seeds (same random initial states);
`rmse` is the RMS of the x-y-z position error against the reference over the episode (its
info['mse']), and an episode that leaves the flight area ends early (a failure here).

The benchmark's controllers use their example configs for the 3D tracking task unchanged:
PID (the Crazyflie's cascaded PID), LQR (linearised at hover), Linear MPC (horizon 20, qrqp) and
MPC (nonlinear, horizon 20, ipopt). They know the nominal Crazyflie model (27 g, no force) and
nothing about the condition. The benchmark's iLQR is left out: it is an offline trajectory
optimiser that improves one control sequence over repeated runs of the episode itself (on the
true simulator, from one start), not a feedback controller for unseen random starts.

Ours (.ours.LearnedMPC3D: box-constrained iLQR in C++, the benchmark MPC's cost and horizon):
physics only, and the adaptive hybrid trained by .train.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from benchmarks.safe_control_gym.common import EXAMPLES
from benchmarks.safe_control_gym_3d.common import CONDITIONS, WEIGHT, env_func

ALGO_CONFIGS = {
    "LQR": ("lqr", EXAMPLES / "lqr/config_overrides/quadrotor_3D/lqr_quadrotor_3D_track.yaml"),
    "Linear MPC": ("linear_mpc", EXAMPLES / "mpc/config_overrides/quadrotor_3D/linear_mpc_quadrotor_3D_track.yaml"),
    "MPC (nonlinear)": ("mpc", EXAMPLES / "mpc/config_overrides/quadrotor_3D/mpc_quadrotor_3D_track.yaml"),
}
OURS = {"Ours: iLQR-MPC, physics only": False, "Ours: iLQR-MPC, adaptive hybrid": True}
CONTROLLERS = ["PID", *ALGO_CONFIGS, *OURS]


def make_controller(name, f, model_dir):
    from safe_control_gym.utils.registration import make
    if name == "PID":
        return make("pid", f)
    if name in ALGO_CONFIGS:
        algo, path = ALGO_CONFIGS[name]
        return make(algo, f, **yaml.safe_load(Path(path).read_text())["algo_config"])
    if name in OURS:
        from benchmarks.safe_control_gym_3d.ours import LearnedMPC3D
        return LearnedMPC3D(f, model_dir=model_dir if OURS[name] else None)
    raise ValueError(name)


def evaluate(name, force, mass, episodes, model_dir):
    from safe_control_gym.experiments.base_experiment import BaseExperiment
    f = env_func(force=force, mass=mass)
    env, ctrl = f(), make_controller(name, f, model_dir)
    exp = BaseExperiment(env=env, ctrl=ctrl)
    t0 = time.time()
    data, metrics = exp.run_evaluation(n_episodes=episodes, seeds=list(range(episodes)), verbose=False)
    steps = int(env.CTRL_FREQ * env.EPISODE_LEN_SEC)
    lengths = [len(a) for a in data["action"]]
    plan_ms = np.array(getattr(ctrl, "plan_times", [])) * 1000
    ctrl.close()
    env.close()
    rmse = np.atleast_1d(metrics["rmse"]).astype(float)
    failed = [n < steps for n in lengths]
    ok = [r for r, fl in zip(rmse, failed) if not fl]
    return {"controller": name, "rmse_all": rmse.tolist(), "failures": int(sum(failed)),
            "rmse": float(np.mean(ok)) if ok else None, "rmse_std": float(np.std(ok)) if ok else None,
            "seconds_per_episode": (time.time() - t0) / episodes,
            **({"plan_ms_median": float(np.median(plan_ms)), "plan_ms_p99": float(np.percentile(plan_ms, 99)),
                "plan_within_20ms": float(np.mean(plan_ms < 20))} if len(plan_ms) else {})}


NOTES = """How to read it:
- An episode fails when the drone leaves the flight area (the benchmark ends it). Averages are
  over the episodes that did not fail: compare failures first.
- The RMSE includes the start: initial states are up to 1 m off the path in each axis.
- Forces are constant horizontal forces from the first step (the benchmark's step disturbance).
  The figure-8 is tilted out of the x-z plane, so a force along y pushes partly across it.
- Their controllers: the benchmark's example configs for the 3D tracking task, unchanged, with
  the nominal model (27 g, no force), as "physics only".
  The linear MPC's QP solver (qrqp) reports failures on some steps (169 over these runs); the
  benchmark's controller carries on with its fallback, and its episodes count as they end.
- Ours: box-constrained iLQR in C++ (ilqr_cpp, Planner3D) with the benchmark MPC's cost and
  horizon. "Physics only" is the 3D prior with the nominal constants (Euler steps at 50 Hz).
  "Adaptive hybrid" is the same prior plus a learned residual that infers the conditions from
  the last 10 steps, the repo's hybrid_residual config unchanged, trained on 800 episodes of the
  benchmark's 3D simulator flown by its PID with random mass (22-32 g), horizontal force (up to
  0.06 N, any direction) and reference; never told the mass or the force. The plan is predicted
  by the model; the derivatives come from the prior (automatic differentiation).
- No planner setting was tuned for 3D: horizon, iterations, line search and cost are the 2D
  planner's, which were tuned on nominal 2D conditions only.
- The benchmark's own iLQR is not in the table: it learns one control sequence from repeated
  runs of the episode (iterative learning on the true system, one start), a different setting
  from feedback control of unseen starts and conditions.
- RL baselines are not run in 3D (retraining PPO and SAC per variant takes hours; see the 2D
  results for how they compare there).
"""


def report(results, episodes, out_md):
    conds = [c[0] for c in CONDITIONS]
    inside = {c[0]: c[3] for c in CONDITIONS}
    cell = {(r["condition"], r["controller"]): r for r in results}
    names = [n for n in CONTROLLERS if any((c, n) in cell for c in conds)]

    def fmt(r):
        if r is None:
            return "-"
        if r["rmse"] is None:
            return f"all {r['failures']} failed"
        s = f"{r['rmse'] * 100:.1f} ± {r['rmse_std'] * 100:.1f}"
        return s + (f" ({r['failures']} failed)" if r["failures"] else "")

    lines = ["# safe-control-gym, 3D quadrotor figure-8 tracking", "",
             "Generated by `python -m benchmarks.safe_control_gym_3d.run`. Task: the benchmark's official "
             "`quadrotor_3D_track` config (0.75 m figure-8 tilted out of the x-z plane, 6 s, 50 Hz control, "
             f"PyBullet 1000 Hz, random initial states). {episodes} episodes per cell, seeds 0-{episodes - 1} for "
             "every controller. Position RMSE in cm (mean ± std over episodes that did not fail), computed by "
             f"the benchmark's own BaseExperiment. Forces are constant horizontal forces; the drone weighs "
             f"{WEIGHT:.3f} N.", "",
             "| controller | " + " | ".join(c + ("" if inside[c] else " (outside training)") for c in conds) + " |",
             "|---|" + "---|" * len(conds)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(fmt(cell.get((c, n))) for c in conds) + " |")
    lines += ["", "Seconds per episode (6 s of flight, including the simulation): " + ", ".join(
        f"{n} {np.mean([cell[(c, n)]['seconds_per_episode'] for c in conds if (c, n) in cell]):.1f}"
        for n in names), ""]
    timed = [r for r in results if "plan_ms_median" in r]
    if timed:
        lines += ["Planning time per control step (budget 20 ms at 50 Hz), one CPU thread:", "",
                  "| controller | condition | median ms | 99th percentile ms | steps within 20 ms |",
                  "|---|---|---|---|---|"]
        lines += [f"| {r['controller']} | {r['condition']} | {r['plan_ms_median']:.2f} | {r['plan_ms_p99']:.2f} | "
                  f"{r['plan_within_20ms'] * 100:.1f}% |" for r in timed]
        lines.append("")
    lines.append(NOTES)
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--model-dir", default="models/scg3d-hybrid")
    p.add_argument("--controllers", nargs="+", default=CONTROLLERS)
    p.add_argument("--conditions", nargs="+", default=None, help="labels, default all")
    p.add_argument("--results", default="data/scg3d/results.json")
    p.add_argument("--out", default="results/safe_control_gym_3d.md")
    args = p.parse_args()
    import torch
    torch.set_num_threads(1)  # every controller single-threaded, as on a flight computer core
    path = Path(args.results)
    results = json.loads(path.read_text()) if path.exists() else []
    done = {(r["condition"], r["controller"]) for r in results}
    for label, force, mass, _ in CONDITIONS:
        if args.conditions and label not in args.conditions:
            continue
        for name in args.controllers:
            if (label, name) in done:
                continue
            r = {"condition": label, **evaluate(name, force, mass, args.episodes, args.model_dir)}
            results.append(r)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results, indent=1))  # resumable
            rm = "-" if r["rmse"] is None else f"{r['rmse'] * 100:.1f} cm"
            print(f"{label:28s} {name:32s} rmse {rm}  failed {r['failures']}  "
                  f"({r['seconds_per_episode']:.1f} s/episode)", flush=True)
    report(results, args.episodes, args.out)


if __name__ == "__main__":
    main()
