"""Build an ensemble from finished training runs and save it as a model folder for serving.

    python -m src.ensemble hybrid-residual --seeds 0 1 2 3 4 --out models/ensemble [--register]

Members are the runs "<experiment>-s<seed>" (src.experiments). The folder has the usual
model.pt / config.json / meta.json, so the API, the drift monitor and the retrainer load it
like any model; the API then also returns an uncertainty with every prediction.

meta.json also gets `uncertainty_threshold` for the API's "unfamiliar conditions" alarm,
calibrated over flights across the members' training range (src.uncertainty.calibrate).

The ensemble is also logged as an MLflow run of its own (weights, config, and the threshold
in model/meta.json), so it can be registered and exported like any trained model;
`--register` adds it to the Model Registry (src.registry), `--alias champion` too.
"""
import argparse
import json

import mlflow

from src.drift import promote
from src.model import EnsembleDynamics
from src.train import EXPERIMENT, load_model, save_model


def build(run_ids):
    """(ensemble, config) from MLflow run ids."""
    loaded = [load_model(r) for r in run_ids]
    model = EnsembleDynamics([m for m, _ in loaded]).eval()
    return model, {"model_type": "ensemble", "members": [c for _, c in loaded]}


def from_experiment(exp, seeds):
    from src.experiments import find_run, run_name
    ids = [find_run(run_name(exp, s)) for s in seeds]
    missing = [run_name(exp, s) for s, i in zip(seeds, ids) if i is None]
    if missing:
        raise SystemExit(f"no finished runs {missing}; train them with src.experiments run")
    return build(ids)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("experiment", help="experiment whose seeds become the members")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default="models/ensemble")
    p.add_argument("--mass-range", type=float, nargs=2, default=(0.4, 0.7),
                   help="training range of the members, for calibrating the uncertainty alarm")
    p.add_argument("--wind-max", type=float, default=1.0)
    p.add_argument("--register", action="store_true", help="add it to the Model Registry")
    p.add_argument("--alias", help="registry alias to point at it (implies --register)")
    args = p.parse_args()
    mlflow.set_experiment(EXPERIMENT)
    model, cfg = from_experiment(args.experiment, args.seeds)
    name = f"ensemble-{args.experiment}-s{'-'.join(map(str, args.seeds))}"
    from src.uncertainty import calibrate
    thr = calibrate(model, mass_range=args.mass_range, wind_max=args.wind_max)
    extra = {"members": len(args.seeds), "uncertainty_threshold": thr}
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({"model_type": "ensemble", "experiment": args.experiment,
                           "seeds": " ".join(map(str, args.seeds)),
                           "mass_range": " ".join(map(str, args.mass_range)),
                           "wind_max": args.wind_max})
        mlflow.log_metric("uncertainty_threshold", thr)
        save_model(model, cfg)
        mlflow.log_dict(extra, "model/meta.json")
    promote(model, cfg, args.out, {"run_id": run.info.run_id, "run_name": name, **extra})
    print(f"saved {name} ({len(args.seeds)} members, uncertainty threshold {thr:.4f}) to {args.out}")
    if args.register or args.alias:
        from src import registry
        v = registry.register(run.info.run_id, args.alias, tags={"model_type": "ensemble"})
        print(f"registered as {registry.NAME} version {v}" + (f" (@{args.alias})" if args.alias else ""))


if __name__ == "__main__":
    main()
