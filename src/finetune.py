"""Fine-tune a trained model (from an MLflow run) on a small new dataset, e.g. windy flights.

The base model's normalizers are kept, so the network starts from exactly what it knew and
only its weights move. Uses the base run's training settings except epochs/learning rate.
"""
import argparse

import mlflow

from src.evaluate import log_evaluation
from src.train import EXPERIMENT, data_fingerprint, fit, load_data, load_model, save_model, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", required=True, help="MLflow run id of the model to start from")
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=None, help="default: the base run's seed")
    args = parser.parse_args()

    mlflow.set_experiment(EXPERIMENT)
    model, base_cfg = load_model(args.base_run)
    cfg = {**base_cfg, "epochs": args.epochs, "learning_rate": args.lr}
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    train, val, traj = load_data(args.data, cfg["val_frac"], cfg["seed"], cfg["use_trajectories"])

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(cfg)
        mlflow.log_params({"data": args.data, "data_sha256": data_fingerprint(args.data),
                           "model": "mlp-finetuned", "base_run": args.base_run,
                           "n_train": len(train[0])})
        fit(model, train, val, traj, cfg)
        log_evaluation(model, val)
        save_model(model, cfg)


if __name__ == "__main__":
    main()
