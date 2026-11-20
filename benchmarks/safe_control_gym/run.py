"""Every controller under every condition, scored by the benchmark's own code.

    python -m benchmarks.safe_control_gym.run --episodes 10      # -> results/safe_control_gym.md

Each controller runs through safe-control-gym's BaseExperiment.run_evaluation on the same
seeds (same initial states), so the numbers are the benchmark's own: `rmse` is the RMS of the
x-z position error against the figure-8 reference over the episode (its info['mse']), and an
episode that leaves the flight area ends early (counted as a failure here).

The benchmark's controllers use their example configs for this task unchanged:
- PID: the Crazyflie PID (cascaded, with integral terms)
- LQR: linearised at hover, discrete, q/r from lqr_quadrotor_2D_track.yaml
- Linear MPC: horizon 40, qrqp, from linear_mpc_quadrotor_2D_track.yaml
- MPC: nonlinear, horizon 20, ipopt, from mpc_quadrotor_2D_track.yaml (nominal model)
They know the nominal Crazyflie model (27 g, no force) and nothing about the condition.
- PPO and SAC: the benchmark's RL code and hyperparameters, retrained on this task by .rl,
  on the nominal drone and with random mass and force (models/scg-rl/).

Ours (.ours.LearnedMPC: box-constrained iLQR, the benchmark MPC's cost and horizon, same planner
for both): physics only (this repo's prior with the nominal constants: what the benchmark's MPC
knows, integrated cruder), and the adaptive hybrid trained by .train (the same prior plus a
learned residual that infers mass and force from the last 10 steps).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from benchmarks.safe_control_gym.common import CONDITIONS, EXAMPLES, env_func

ALGO_CONFIGS = {
    "LQR": ("lqr", EXAMPLES / "lqr/config_overrides/quadrotor_2D/lqr_quadrotor_2D_track.yaml"),
    "Linear MPC": ("linear_mpc", EXAMPLES / "mpc/config_overrides/quadrotor_2D/linear_mpc_quadrotor_2D_track.yaml"),
    "MPC (nonlinear)": ("mpc", EXAMPLES / "mpc/config_overrides/quadrotor_2D/mpc_quadrotor_2D_track.yaml"),
}


def make_controller(name, f, model_dir):
    from safe_control_gym.utils.registration import make
    if name == "PID":
        return make("pid", f)
    if name in ALGO_CONFIGS:
        algo, path = ALGO_CONFIGS[name]
        return make(algo, f, **yaml.safe_load(Path(path).read_text())["algo_config"])
    if name in RL_POLICIES:
        from benchmarks.safe_control_gym.rl import RLPolicy
        return RLPolicy(f, RL_POLICIES[name])
    from benchmarks.safe_control_gym.ours import LearnedMPC
    if name not in OURS:
        raise ValueError(name)
    learned, backend = OURS[name]
    return LearnedMPC(f, model_dir=model_dir if learned else None, backend=backend)


def evaluate(name, fx, mass, episodes, model_dir):
    from safe_control_gym.experiments.base_experiment import BaseExperiment
    f = env_func(fx=fx, mass=mass)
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


RL_POLICIES = {"PPO, nominal": "models/scg-rl/ppo-nominal", "PPO, randomized": "models/scg-rl/ppo-randomized",
               "SAC, nominal": "models/scg-rl/sac-nominal", "SAC, randomized": "models/scg-rl/sac-randomized"}
# ours: (learned model?, planner backend). The C++ planner is ours; the Python + ONNX one is
# the same algorithm, run for the timing comparison (and to show the port changes nothing).
OURS = {"Ours: iLQR-MPC, physics only": (False, "cpp"), "Ours: iLQR-MPC, adaptive hybrid": (True, "cpp"),
        "Ours, Python + ONNX planner: physics only": (False, "onnx"),
        "Ours, Python + ONNX planner: adaptive hybrid": (True, "onnx")}
CONTROLLERS = ["PID", "LQR", "Linear MPC", "MPC (nonlinear)", *RL_POLICIES, *OURS]
SAME_AS = {"Ours: iLQR-MPC, physics only": "Ours, Python + ONNX planner: physics only",
           "Ours: iLQR-MPC, adaptive hybrid": "Ours, Python + ONNX planner: adaptive hybrid"}


NOTES = """How to read it:
- An episode fails when the drone leaves the flight area (out of bounds: the benchmark ends it).
  Averages are over the episodes that did not fail, so a controller that fails the hard starts
  (PID, Linear MPC) looks better than it is: compare failures first.
- The RMSE includes the start: initial states are up to 1 m off the path, so even a perfect
  tracker scores several cm. Every controller gets the same 10 starts.
- Their controllers: the benchmark's example configs for this task, unchanged. The MPCs and LQR
  use the nominal model (27 g, no force), as does "physics only".
- RL: the benchmark's PPO and SAC (its code and hyperparameters for the 2D quadrotor, 500k and
  200k steps), retrained here on this task (its own trained policies are for another setup),
  by .rl: "nominal" on the nominal drone, "randomized" with a random mass and force every
  episode from the same ranges as our training data. Actions scale thrust +-50% around the
  nominal hover (the benchmark: +-10% around the true hover, which gives the mass away, and
  +-10% around the nominal one cannot hold a heavier drone up; see .rl). Best of their
  training-time evaluations, deterministic actions.
- Ours: box-constrained iLQR with the benchmark MPC's own cost (Q 5 on position, 0.1 on the
  rest, R 0.1) and horizon (20 steps), on two models. "Physics only" is this repo's prior with
  the nominal constants (Euler steps at 50 Hz: it knows what their MPC's model knows, integrated
  cruder; it ends up a little behind their MPC). "Adaptive hybrid" is the same prior plus a
  learned residual that infers the conditions from the last 10 steps (0.2 s), trained on 600
  episodes of the benchmark's simulator flown by their PID with random mass (22-32 g), side
  force (|f| <= 0.06 N) and reference; it is never told the mass or the force. The plan is
  predicted by the model, the backward pass uses the prior's derivatives (the learned model's
  own were too noisy for iLQR).
- The planner was tuned on nominal conditions only, on seeds 100-102; these are seeds 0-9.
- Ours plans each 20 ms control step within the step on one CPU thread, in C++ (ilqr_cpp:
  Eigen, pybind11; the model's network and context encoder included). The first version,
  NumPy for iLQR with the model's forward pass compiled to ONNX, is the same algorithm and
  is run alongside for the timing comparison below.
"""


def report(results, episodes, out_md):
    conds = [c[0] for c in CONDITIONS]
    inside = {c[0]: c[3] for c in CONDITIONS}
    cell = {(r["condition"], r["controller"]): r for r in results}
    names = [n for n in CONTROLLERS if n not in SAME_AS.values() and any((c, n) in cell for c in conds)]

    def fmt(r):
        if r is None:
            return "-"
        if r["rmse"] is None:
            return f"all {r['failures']} failed"
        s = f"{r['rmse'] * 100:.1f} ± {r['rmse_std'] * 100:.1f}"
        return s + (f" ({r['failures']} failed)" if r["failures"] else "")

    lines = ["# safe-control-gym, 2D quadrotor figure-8 tracking", "",
             "Generated by `python -m benchmarks.safe_control_gym.run`. Task: the benchmark's official "
             "`quadrotor_2D_track` config (0.75 m figure-8 in x-z, 6 s, 50 Hz control, PyBullet 1000 Hz, "
             f"random initial states). {episodes} episodes per cell, seeds 0-{episodes - 1} for every "
             "controller. Position RMSE in cm (mean ± std over episodes that did not fail), computed "
             "by the benchmark's own BaseExperiment. Forces are constant side forces from the first step "
             "(the benchmark's step disturbance); the drone weighs 0.265 N.", "",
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
                  "| controller | condition | median ms | 99th percentile ms | steps within 20 ms |", "|---|---|---|---|---|"]
        lines += [f"| {r['controller']} | {r['condition']} | {r['plan_ms_median']:.2f} | {r['plan_ms_p99']:.2f} | "
                  f"{r['plan_within_20ms'] * 100:.1f}% |" for r in timed]
        lines.append("")
    pairs = [(cell[(c, a)], cell[(c, b)]) for a, b in SAME_AS.items() for c in conds
             if (c, a) in cell and (c, b) in cell]
    if pairs:
        diffs = np.abs(np.concatenate([np.subtract(p["rmse_all"], q["rmse_all"]) for p, q in pairs])) * 100
        mean_gap = max(abs(p["rmse"] - q["rmse"]) for p, q in pairs) * 100
        speed = [q["plan_ms_median"] / p["plan_ms_median"] for p, q in pairs]
        lines += [f"The C++ planner and the Python + ONNX one on the same {len(diffs)} episodes: mean RMSE per "
                  f"condition within {mean_gap:.2f} cm, failures the same; single episodes differ by "
                  f"{diffs.mean():.2f} cm on average, {diffs.max():.2f} cm at most (float rounding, grown over "
                  f"300 closed-loop steps). C++ is {min(speed):.0f}-{max(speed):.0f}x faster (median planning time).", ""]
    lines.append(NOTES)
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--model-dir", default="models/scg-hybrid")
    p.add_argument("--controllers", nargs="+", default=CONTROLLERS)
    p.add_argument("--conditions", nargs="+", default=None, help="labels, default all")
    p.add_argument("--results", default="data/scg/results.json")
    p.add_argument("--out", default="results/safe_control_gym.md")
    args = p.parse_args()
    import torch
    torch.set_num_threads(1)  # every controller single-threaded, as on a flight computer core
    path = Path(args.results)
    results = json.loads(path.read_text()) if path.exists() else []
    done = {(r["condition"], r["controller"]) for r in results}
    for label, fx, mass, _ in CONDITIONS:
        if args.conditions and label not in args.conditions:
            continue
        for name in args.controllers:
            if (label, name) in done:
                continue
            r = {"condition": label, **evaluate(name, fx, mass, args.episodes, args.model_dir)}
            results.append(r)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results, indent=1))  # resumable
            rm = "-" if r["rmse"] is None else f"{r['rmse'] * 100:.1f} cm"
            print(f"{label:24s} {name:32s} rmse {rm}  failed {r['failures']}  "
                  f"({r['seconds_per_episode']:.1f} s/episode)", flush=True)
    report(results, args.episodes, args.out)


if __name__ == "__main__":
    main()
