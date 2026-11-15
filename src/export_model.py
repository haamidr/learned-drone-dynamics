"""Copy a trained model out of MLflow into a plain folder the API (or Docker image) can load.

    python -m src.export_model W0-nominal --out models/current

The folder gets model.pt, config.json and meta.json (which run it came from). Writing to a
temporary folder first and swapping it in means a running API never sees a half-written model.
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import mlflow

from src.train import EXPERIMENT


def resolve_run(run):
    """Accept an MLflow run id or a run name (latest run with that name). Returns (id, name)."""
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string=f"tags.mlflow.runName = '{run}'",
                              order_by=["start_time DESC"])
    if len(runs):
        return runs.run_id.iloc[0], run
    name = mlflow.get_run(run).info.run_name  # raises if the id does not exist
    return run, name


def export(run, out="models/current"):
    run_id, run_name = resolve_run(run)
    src = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model"))
    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in ("model.pt", "config.json"):
        shutil.copy2(src / f, tmp / f)
    meta = {"run_id": run_id, "run_name": run_name,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="MLflow run name or id")
    parser.add_argument("--out", default="models/current")
    args = parser.parse_args()
    meta = export(args.run, args.out)
    print(f"exported {meta['run_name']} ({meta['run_id']}) to {args.out}")


if __name__ == "__main__":
    main()
