"""MLflow Model Registry: named, versioned models with aliases, instead of run names.

    python -m src.registry register hybrid-residual-s0 --alias champion
    python -m src.registry alias champion 3          # point an alias at another version
    python -m src.registry list
    python -m src.export_model @champion             # what the Docker image is built from

Every model lives in one registered model, "drone-dynamics"; a version is one training run
(or ensemble run, or live retrain). Aliases name the roles:

- champion: the model to ship (src.export_model @champion writes models/current)
- live: what the live loop is serving right now (src.autoretrain --register moves it on
  every promotion and switch, so the registry records what was served and when)

Versions point at the run's own `model/` artifacts (model.pt, config.json), so registering
copies nothing. The model is not an MLflow-format model (no MLmodel file, no pyfunc), so
versions are created with MlflowClient.create_model_version and a source URI rather than
mlflow.register_model, which insists on one.
"""
import argparse

import mlflow

from src.train import EXPERIMENT

NAME = "drone-dynamics"


def client():
    return mlflow.MlflowClient()


def ensure_registered(name=NAME):
    c = client()
    try:
        c.get_registered_model(name)
    except mlflow.exceptions.MlflowException:
        c.create_registered_model(
            name, description="Learned 2D quadrotor dynamics (src.model); see the repo README.")


def register(run_id, alias=None, name=NAME, tags=None):
    """New version from a run's model/ artifacts; optionally point `alias` at it. -> version str."""
    ensure_registered(name)
    run = mlflow.get_run(run_id)
    tags = {"run_name": run.info.run_name, **(tags or {})}
    v = client().create_model_version(name, source=f"{run.info.artifact_uri}/model",
                                      run_id=run_id, tags={k: str(t) for k, t in tags.items()})
    if alias:
        set_alias(alias, v.version, name)
    return str(v.version)


def version_of_run(run_id, name=NAME):
    """The newest version registered from `run_id`, or None."""
    try:
        vs = client().search_model_versions(f"name='{name}' and run_id='{run_id}'")
    except mlflow.exceptions.MlflowException:
        return None
    return max((str(v.version) for v in vs), key=int, default=None)


def set_alias(alias, version, name=NAME):
    client().set_registered_model_alias(name, alias, str(version))


def resolve(ref, name=NAME):
    """'@alias' or 'models:/name@alias' or 'models:/name/3' -> (run_id, version, alias or None)."""
    if ref.startswith("@"):
        ref = f"models:/{name}{ref}"
    body = ref[len("models:/"):]
    if "@" in body:
        name, alias = body.split("@", 1)
        v = client().get_model_version_by_alias(name, alias)
        return v.run_id, str(v.version), alias
    name, version = body.rsplit("/", 1)
    return client().get_model_version(name, version).run_id, str(version), None


def is_registry_ref(ref):
    return ref.startswith("@") or ref.startswith("models:/")


def list_versions(name=NAME):
    c = client()
    try:
        aliases = c.get_registered_model(name).aliases  # {alias: version}
    except mlflow.exceptions.MlflowException:
        return []
    by_version = {}
    for a, v in aliases.items():
        by_version.setdefault(str(v), []).append(a)
    vs = sorted(c.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    return [{"version": str(v.version), "run_name": v.tags.get("run_name"), "run_id": v.run_id,
             "aliases": sorted(by_version.get(str(v.version), [])),
             "tags": {k: t for k, t in v.tags.items() if k != "run_name"}} for v in vs]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="register a training run's model")
    r.add_argument("run", help="MLflow run name or id")
    r.add_argument("--alias", help="e.g. champion")
    a = sub.add_parser("alias", help="point an alias at a version")
    a.add_argument("alias")
    a.add_argument("version")
    sub.add_parser("list", help="versions and aliases")
    args = p.parse_args()
    mlflow.set_experiment(EXPERIMENT)
    if args.cmd == "register":
        from src.export_model import resolve_run
        run_id, run_name = resolve_run(args.run)
        v = register(run_id, args.alias)
        print(f"registered {run_name} as {NAME} version {v}"
              + (f" (@{args.alias})" if args.alias else ""))
    elif args.cmd == "alias":
        set_alias(args.alias, args.version)
        print(f"{NAME}@{args.alias} -> version {args.version}")
    else:
        rows = list_versions()
        if not rows:
            print(f"nothing registered under {NAME}")
        for row in rows:
            al = " ".join("@" + a for a in row["aliases"])
            tags = ", ".join(f"{k}={t}" for k, t in row["tags"].items())
            print(f"v{row['version']:>3}  {row['run_name'] or '?':32s} {al:22s} {tags}")


if __name__ == "__main__":
    main()
