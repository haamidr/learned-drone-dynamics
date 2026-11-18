"""Copy a trained model out of MLflow into a plain folder the API (or Docker image) can load.

    python -m src.export_model nominal-s0 --out models/current
    python -m src.export_model @champion              # from the Model Registry (src.registry)
    python -m src.export_model models:/drone-dynamics/3

The folder gets model.pt, config.json and meta.json (which run it came from, and the
registry version if exported from the registry). Anything the run logged in
model/meta.json (an ensemble's uncertainty threshold) is carried over. It is written to a
temporary folder and swapped in (src.model_store), so a running API never reads a
half-written model or finds none.
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import mlflow

from src.model_store import staging_dir, swap_in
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
    from src import registry
    reg = {}
    if registry.is_registry_ref(run):
        run_id, version, alias = registry.resolve(run)
        run_name = mlflow.get_run(run_id).info.run_name
        reg = {"registry": {"name": registry.NAME, "version": version,
                            **({"alias": alias} if alias else {})}}
    else:
        run_id, run_name = resolve_run(run)
    src = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model"))
    tmp = staging_dir(out)
    for f in ("model.pt", "config.json"):
        shutil.copy2(src / f, tmp / f)
    from src.model import build_model, load_weights
    from src.onnx_export import write_onnx
    cfg = json.loads((tmp / "config.json").read_text())
    write_onnx(load_weights(build_model(cfg), tmp / "model.pt"), tmp)
    extra = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    meta = {**extra, "run_id": run_id, "run_name": run_name, **reg,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    swap_in(tmp, out)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="MLflow run name or id, or a registry ref (@champion, models:/...)")
    parser.add_argument("--out", default="models/current")
    args = parser.parse_args()
    meta = export(args.run, args.out)
    print(f"exported {meta['run_name']} ({meta['run_id']}) to {args.out}")


if __name__ == "__main__":
    main()
