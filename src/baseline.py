"""Linear least-squares baseline, evaluated and logged exactly like the MLP."""
import argparse
import json

import mlflow

from src.evaluate import log_evaluation
from src.model import LinearDynamics
from src.train import EXPERIMENT, load_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json", help="only seed/val_frac are used")
    parser.add_argument("--data", default="data/nominal.npz")
    parser.add_argument("--run-name", default="linear-baseline")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    (Xtr, Utr, Ytr), (Xva, Uva, Yva), _ = load_data(
        args.data, cfg["val_frac"], cfg["seed"], cfg.get("use_trajectories", True)
    )
    model = LinearDynamics().fit(Xtr, Utr, Ytr)

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({"data": args.data, "model": "linear", "seed": cfg["seed"]})
        results = log_evaluation(model, Xva, Uva, Yva)
        print(f"one-step val MSE: {results['val_one_step_mse']:.3e}")


if __name__ == "__main__":
    main()
