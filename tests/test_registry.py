"""Model Registry: register runs, aliases, export from the registry, @live in the retrainer."""
import json

import mlflow
import numpy as np
import torch

from src import registry
from src.autoretrain import Retrainer
from src.drift import promote
from src.export_model import export
from src.generate_data import generate_trajectories
from src.model import build_model, predict_flight
from src.train import EXPERIMENT, save_model

CFG = {"hidden_size": 16, "num_layers": 2, "history_len": 0, "learning_rate": 1e-3, "epochs": 1,
       "batch_size": 32, "multistep_horizon": 3, "multistep_weight": 0.0}


def trained_run(name, seed=0, extra_meta=None):
    torch.manual_seed(seed)
    m = build_model(CFG)
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(2, 10, np.random.default_rng(0)))
    m.fit_normalizers(S[:, :-1].reshape(-1, 6), A.reshape(-1, 2), S[:, 1:].reshape(-1, 6))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        save_model(m, CFG)
        if extra_meta:
            mlflow.log_dict(extra_meta, "model/meta.json")
    return run.info.run_id, m.eval()


def test_register_alias_and_export_from_the_registry(tmp_path):
    a, _ = trained_run("a")
    b, model_b = trained_run("b", seed=1, extra_meta={"uncertainty_threshold": 0.01})
    assert registry.register(a, alias="champion") == "1"
    assert registry.register(b) == "2"
    assert registry.resolve("@champion")[:2] == (a, "1")
    registry.set_alias("champion", 2)
    assert registry.resolve("models:/drone-dynamics@champion") == (b, "2", "champion")
    assert registry.resolve("models:/drone-dynamics/1")[0] == a
    assert registry.version_of_run(b) == "2" and registry.version_of_run("nope") is None

    meta = export("@champion", tmp_path / "out")
    assert meta["run_name"] == "b" and meta["registry"] == {
        "name": "drone-dynamics", "version": "2", "alias": "champion"}
    on_disk = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert on_disk["uncertainty_threshold"] == 0.01  # logged with the run, carried over
    sd = torch.load(tmp_path / "out" / "model.pt")
    torch.testing.assert_close(sd["net.0.weight"], model_b.state_dict()["net.0.weight"])

    rows = registry.list_versions()
    assert [(r["version"], r["run_name"], r["aliases"]) for r in rows] == [
        ("1", "a", []), ("2", "b", ["champion"])]


def test_retrainer_keeps_live_alias_on_the_served_model(tmp_path):
    run_id, model = trained_run("served")
    promote(model, CFG, tmp_path / "live", {"run_id": run_id, "run_name": "served"})

    class Tail:
        last_n = 0

        def poll(self):
            pass

    logs = []
    r = Retrainer(tmp_path / "live", Tail(), register=True, log=logs.append)
    assert registry.resolve("@live")[0] == run_id
    # a second start does not register the same run again
    Retrainer(tmp_path / "live", Tail(), register=True, log=logs.append)
    assert len(registry.list_versions()) == 1

    other, m2 = trained_run("retrained", seed=1)
    entry = {"version": 1, "model": m2, "cfg": CFG, "dir": tmp_path / "live-pool" / "v1",
             "meta": {"run_id": other, "run_name": "retrained", "version": 1}}
    r._serve(entry, 0.1, "test")
    assert registry.resolve("@live")[0] == other
    r._serve(r.pool[0], 0.1, "switch back")
    assert registry.resolve("@live")[0] == run_id and len(registry.list_versions()) == 2


def test_retrainer_without_register_leaves_the_registry_alone(tmp_path):
    run_id, model = trained_run("served")
    promote(model, CFG, tmp_path / "live", {"run_id": run_id, "run_name": "served"})

    class Tail:
        last_n = 0

        def poll(self):
            pass

    Retrainer(tmp_path / "live", Tail(), log=lambda m: None)
    assert registry.list_versions() == []
