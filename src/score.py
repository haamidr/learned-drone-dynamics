"""Test-flight metrics of a model folder, as JSON: the evaluate stage of the DVC pipeline.

    python -m src.score models/dvc/hybrid-residual --out results/metrics.json

Position error in cm of open-loop predictions on the shared test flights (seed 2027, never
used for a design choice), per condition and horizon, as in results/experiments.md
(src.experiments.evaluate_model). `dvc metrics show` and `dvc metrics diff` read the file.
"""
import argparse
import json
from pathlib import Path

from src.drift import load_dir
from src.experiments import HORIZONS, TEST_SEED, WARMUP, evaluate_model
from src.simulator import DT


def score(model_dir):
    model, _, meta = load_dir(Path(model_dir))
    errors = evaluate_model(model)
    pos = {}
    for (cond, h), err in errors.items():
        pos.setdefault(cond, {})[f"{h * DT:g}s"] = round(err * 100, 4)
    return {"model": meta.get("run_name"), "test_seed": TEST_SEED, "warmup_steps": WARMUP,
            "horizons_s": [h * DT for h in HORIZONS], "position_error_cm": pos}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model_dir")
    p.add_argument("--out", default="results/metrics.json")
    args = p.parse_args()
    metrics = score(args.model_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(metrics, indent=2) + "\n")
    for cond, v in metrics["position_error_cm"].items():
        print(f"{cond:18s} " + "  ".join(f"{h}: {e:7.2f} cm" for h, e in v.items()))


if __name__ == "__main__":
    main()
