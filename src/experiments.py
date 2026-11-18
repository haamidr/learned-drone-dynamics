"""Every experiment in this project, reproducible from the repo, over several seeds.

    python -m src.experiments list                       # what exists
    python -m src.experiments run all --seeds 0 1 2      # generate data + train (skips finished runs)
    python -m src.experiments run history --seeds 0 1 2  # just one experiment
    python -m src.experiments summary --seeds 0 1 2      # evaluate + table -> results/experiments.md

Datasets are generated with fixed seeds, so they are identical on every machine; the run
seed changes the train/val split, weight init and batch order. Runs are named
"<experiment>-s<seed>" in MLflow. All runs are evaluated on the same test flights (10-step
warmup, so history models can observe; others ignore it) and summarised as mean +- std
over seeds.

Final numbers use their own test flights (TEST_SEED). The flights every training run logs
(evaluate.VAL_SEED) were used to make design choices such as multistep_weight, so they
are validation data, not a test set.
"""
import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import mlflow
import numpy as np

from src.evaluate import rollout, rollout_metrics
from src.model import build_model
from src.simulator import DT
from src.train import EXPERIMENT, load_model

DATASETS = {
    "nominal":        ("data/nominal.npz", []),
    "wind_mixed":     ("data/wind_mixed.npz", ["--wind-max", "1.0", "0.0"]),
    "wind_mixed_1k":  ("data/wind_mixed_1k.npz", ["--n-traj", "1000", "--wind-max", "1.0", "0.0"]),
    "wind_0.5_small": ("data/wind_0.5_small.npz",
                       ["--n", "0", "--n-traj", "20", "--wind", "0.5", "0.0", "--seed", "7"]),
    "mass_wind_noisy": ("data/mass_wind_noisy.npz",
                        ["--n", "0", "--n-traj", "2000", "--mass-range", "0.4", "0.7",
                         "--wind-max", "1.0", "0.0", "--sensor-noise", "--seed", "3"]),
}

# name: (kind, data, config or base experiment, description)
EXPERIMENTS = {
    "nominal":       ("train", "nominal", "configs/experiments/nominal.json",
                      "no wind in training data"),
    "linear":        ("baseline", "nominal", "configs/experiments/nominal.json",
                      "least-squares linear model, nominal data"),
    "mixed-wind":    ("train", "wind_mixed", "configs/experiments/nominal.json",
                      "random wind in data, model not told the wind"),
    "wind-input":    ("train", "wind_mixed_1k", "configs/experiments/wind_input.json",
                      "random wind in data, true wind given as input"),
    "history":       ("train", "wind_mixed_1k", "configs/experiments/history.json",
                      "random wind in data, wind inferred from last 10 steps"),
    "finetune-0.5N": ("finetune", "wind_0.5_small", "nominal",
                      "nominal model fine-tuned on 20 flights at 0.5 N"),
    "scratch-0.5N":  ("train", "wind_0.5_small", "configs/experiments/scratch_small.json",
                      "trained from scratch on the same 20 flights"),
    "mixed-mass-wind": ("train", "mass_wind_noisy", "configs/experiments/nominal.json",
                        "random mass 0.4-0.7 kg and wind, noisy sensors, model not told either"),
    "adaptive":      ("train", "mass_wind_noisy", "configs/experiments/history.json",
                      "random mass and wind, noisy sensors, both inferred from last 10 steps"),
    "physics":       ("physics", None, None,
                      "simplified physics alone (Euler step, nominal mass, no wind); no training"),
    "hybrid":        ("train", "mass_wind_noisy", "configs/experiments/hybrid.json",
                      "physics + learned residual, mass and wind inferred from last 10 steps"),
    "hybrid-residual": ("train", "mass_wind_noisy", "configs/experiments/hybrid_residual.json",
                        "as hybrid, but the history encoder sees what the physics got wrong"),
    "ensemble":      ("ensemble", None, "hybrid-residual",
                      "mean of the hybrid-residual runs with seeds 0-4"),
}
ENSEMBLE_SEEDS = (0, 1, 2, 3, 4)  # members of an ensemble experiment (fixed, not --seeds)

TEST_SEED = 2027  # never used for any design choice
# test conditions: column label -> rollout settings
CONDITIONS = {
    "0 N": dict(),
    "0.5 N": dict(wind=0.5),
    "1 N": dict(wind=1.0),
    "0.3 N, 0.6 kg": dict(wind=0.3, mass=0.6),               # where the drift stream ends
    "0 N, wide starts": dict(start="wide"),                   # training-range starts + noise
    "1.5 N": dict(wind=1.5),                                  # outside every training range
}
HORIZONS = (20, 50)
WARMUP = 10


def run_name(exp, seed):
    return f"{exp}-s{seed}"


def find_run(name):
    """Latest finished run with this name, or None."""
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string=f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'",
                              order_by=["start_time DESC"])
    return runs.run_id.iloc[0] if len(runs) else None


def ensure_data(key):
    path, args = DATASETS[key]
    if not Path(path).exists():
        print(f"generating {path}")
        subprocess.run([sys.executable, "-m", "src.generate_data", *args, "--out", path], check=True)
    return path


def run_one(exp, seed):
    if EXPERIMENTS[exp][0] == "physics":
        return  # nothing to train
    if EXPERIMENTS[exp][0] == "ensemble":
        for s in ENSEMBLE_SEEDS:  # an ensemble is only its members
            run_one(EXPERIMENTS[exp][2], s)
        return
    name = run_name(exp, seed)
    if find_run(name):
        print(f"skip {name} (already finished)")
        return
    kind, data_key, cfg, _ = EXPERIMENTS[exp]
    data = ensure_data(data_key)
    py = [sys.executable, "-m"]
    if kind == "train":
        cmd = py + ["src.train", "--config", cfg, "--data", data, "--seed", str(seed)]
    elif kind == "baseline":
        cmd = py + ["src.baseline", "--config", cfg, "--data", data, "--seed", str(seed)]
    elif kind == "finetune":
        run_one(cfg, seed)  # the base experiment, same seed
        base = find_run(run_name(cfg, seed))
        cmd = py + ["src.finetune", "--base-run", base, "--data", data, "--seed", str(seed),
                    "--epochs", "200", "--lr", "1e-4"]
    print(f"run  {name}: {' '.join(cmd[2:])}", flush=True)
    subprocess.run(cmd + ["--run-name", name], check=True,
                   stdout=subprocess.DEVNULL if not VERBOSE else None)


def evaluate_run(run_id):
    return evaluate_model(load_model(run_id)[0])


def evaluate_model(model):
    """Position error (m) at each wind and horizon on the shared test flights."""
    out = {}
    for name, c in CONDITIONS.items():
        sim = {k: v for k, v in c.items() if k != "wind"}
        pos, _ = rollout_metrics(*rollout(model, wind=(c.get("wind", 0.0), 0.0), warmup=WARMUP,
                                          seed=TEST_SEED, **sim))
        for h in HORIZONS:
            out[(name, h)] = float(pos[h])
    return out


def fmt(vals):
    vals = np.asarray(vals) * 100  # cm
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{vals.mean():.2f} ± {vals.std(ddof=1):.2f}"


def summary(exps, seeds, out_path):
    cols = [(name, h) for name in CONDITIONS for h in HORIZONS]
    label = lambda name, h: f"{name} @ {h * DT:g} s"
    lines = [
        f"# Experiment results ({date.today().isoformat()})",
        "",
        f"Position error in **cm**, mean ± std over seeds {list(seeds)} (n = runs found).",
        f"Same 50 test flights for every model (seed {TEST_SEED}, not used for any design",
        f"choice), {WARMUP}-step warmup. Columns: true sideways wind (mass 0.5 kg unless given)",
        "/ prediction horizon. *Wide starts*: start states and thrust noise as wide as in the",
        "training flights (the other columns start near hover). *1.5 N*: stronger wind than",
        "any training data. Regenerate with `python -m src.experiments summary`.",
        "",
        "| experiment | n | " + " | ".join(label(*c) for c in cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    per_seed = {}
    for exp in exps:
        results = []
        kind = EXPERIMENTS[exp][0]
        if kind == "physics":  # deterministic and untrained: one evaluation
            results.append(evaluate_model(build_model({"model_type": "physics"})))
        elif kind == "ensemble":  # one model built from fixed member seeds
            from src.ensemble import from_experiment
            try:
                results.append(evaluate_model(from_experiment(EXPERIMENTS[exp][2], ENSEMBLE_SEEDS)[0]))
            except SystemExit as e:
                print(f"skip {exp}: {e}")
                continue
        for s in seeds if not results else []:
            rid = find_run(run_name(exp, s))
            if rid:
                print(f"evaluating {run_name(exp, s)}", flush=True)
                results.append(evaluate_run(rid))
        if not results:
            continue
        per_seed[exp] = results
        cells = [fmt([r[c] for r in results]) for c in cols]
        lines.append(f"| {exp} | {len(results)} | " + " | ".join(cells) + " |")
    lines += ["", "Per-seed values (cm), for checking how much single runs vary:", ""]
    for exp, results in per_seed.items():
        vals = "; ".join(f"{label(*c)}: " + ", ".join(f"{r[c] * 100:.2f}" for r in results)
                         for c in cols)
        lines.append(f"- **{exp}**: {vals}")
    lines += ["", "Experiments:", ""] + [f"- **{e}**: {EXPERIMENTS[e][3]}" for e in per_seed]
    text = "\n".join(lines) + "\n"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(text, encoding="utf-8")
    print("\n" + text)


VERBOSE = False


def main():
    global VERBOSE
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("action", choices=["list", "run", "summary"])
    p.add_argument("experiments", nargs="*", default=["all"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default="results/experiments.md")
    p.add_argument("--verbose", action="store_true", help="show training output")
    args = p.parse_args()
    VERBOSE = args.verbose
    mlflow.set_experiment(EXPERIMENT)

    exps = list(EXPERIMENTS) if args.experiments in ([], ["all"]) else args.experiments
    unknown = set(exps) - set(EXPERIMENTS)
    if unknown:
        p.error(f"unknown experiments {sorted(unknown)}; choose from {list(EXPERIMENTS)}")

    if args.action == "list":
        for e, (kind, data, cfg, desc) in EXPERIMENTS.items():
            print(f"{e:15s} {kind:9s} data={str(data):15s} {desc}")
    elif args.action == "run":
        for s in args.seeds:
            for e in exps:
                run_one(e, s)
    else:
        summary(exps, args.seeds, args.out)


if __name__ == "__main__":
    main()
