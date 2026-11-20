"""Train this repo's adaptive hybrid model on the 3D benchmark's data, export it for the planner.

    python -m benchmarks.safe_control_gym_3d.train --data data/scg3d/train.npz --out models/scg3d-hybrid

The model config is configs/experiments/hybrid_residual.json, the same as everywhere in the
repo, with "system": "quadrotor3d" and the benchmark drone's nominal constants for the 3D
physics prior. Training is src.train unchanged; runs go to their own MLflow store
(data/scg3d/mlflow.db). Nothing in the model is told the mass or the force of any episode.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from benchmarks.safe_control_gym_3d.common import env_func, physics_of


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", default="data/scg3d/train.npz")
    p.add_argument("--base-config", default="configs/experiments/hybrid_residual.json")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="models/scg3d-hybrid")
    args = p.parse_args()

    env = env_func()()
    physics = physics_of(env)
    env.close()
    cfg = {**json.loads(Path(args.base_config).read_text()), "system": "quadrotor3d", "physics": physics,
           "seed": args.seed}
    if args.epochs:
        cfg["epochs"] = args.epochs
    cfg_path = Path(args.data).with_name("hybrid_residual_scg3d.json")
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"physics prior: {physics}", flush=True)

    env_vars = {**os.environ, "MLFLOW_TRACKING_URI": f"sqlite:///{Path(args.data).parent / 'mlflow.db'}"}
    name = f"scg3d-hybrid-residual-s{args.seed}"
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], check=True, env=env_vars)
    run("src.train", "--config", str(cfg_path), "--data", args.data, "--run-name", name)
    run("src.export_model", name, "--out", args.out)


if __name__ == "__main__":
    main()
