"""Evaluate several saved models on identical test flights and print a comparison table.

Every model gets the same `--warmup` steps of flight before predicting, so a history model
can observe them and all models start predicting from the same states.

    python -m src.compare W0-nominal W2-mixed-wind+input H1-history --warmup 10
"""
import argparse

import mlflow

from src.evaluate import HORIZONS, WIND_SWEEP, rollout, rollout_metrics
from src.simulator import DT
from src.train import EXPERIMENT, load_model


def resolve(run):
    """Accept an MLflow run id or a run name (latest run with that name)."""
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string=f"tags.mlflow.runName = '{run}'",
                              order_by=["start_time DESC"])
    return (runs.run_id.iloc[0], run) if len(runs) else (run, run[:8])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="MLflow run names or ids")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 50])
    args = parser.parse_args()

    winds = (0.0, *WIND_SWEEP)
    header = [f"{w:g} N @ {h * DT:g}s" for w in winds for h in args.horizons]
    print("| model | " + " | ".join(header) + " |")
    print("|---|" + "---|" * len(header))
    for run in args.runs:
        run_id, label = resolve(run)
        model, _ = load_model(run_id)
        cells = []
        for w in winds:
            true, pred = rollout(model, wind=(w, 0.0), warmup=args.warmup)
            pos_err, _ = rollout_metrics(true, pred)
            cells += [f"{pos_err[h] * 100:.2f} cm" for h in args.horizons]
        print(f"| {label} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
