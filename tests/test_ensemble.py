"""Ensembles: mean prediction, member disagreement as uncertainty, serving and monitoring."""
import copy
import json

import mlflow
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src import api
from src.drift import finetune, load_dir, promote, simulate_flight, uncertainty_meta
from src.generate_data import generate_trajectories
from src.model import EnsembleDynamics, build_model, predict_flight
from src.monitor import LiveMonitor

MCFG = {"hidden_size": 16, "num_layers": 2, "history_len": 4, "latent_dim": 2,
        "physics_prior": True, "residual_history": True, "learning_rate": 1e-3, "epochs": 2,
        "batch_size": 32, "multistep_horizon": 3, "multistep_weight": 0.01}


def member(seed):
    torch.manual_seed(seed)
    m = build_model(MCFG)
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(3, 20, np.random.default_rng(0)))
    m.fit_normalizers(S, A)
    m.fit_default_context(S, A)
    return m.eval()


def ensemble(n=3):
    members = [member(s) for s in range(n)]
    return EnsembleDynamics(members).eval(), {"model_type": "ensemble", "members": [MCFG] * n}


def flight(seed=1):
    return simulate_flight(np.random.default_rng(seed), 0.55, 0.2)


def test_prediction_is_member_mean_with_their_own_contexts():
    ens, _ = ensemble()
    S, A = flight()
    want = torch.stack([predict_flight(m, S, A) for m in ens.members]).mean(0)
    torch.testing.assert_close(predict_flight(ens, S, A), want)
    pred, unc = predict_flight(ens, S, A, with_uncertainty=True)
    torch.testing.assert_close(pred, want)
    assert unc.shape == (len(A),) and torch.all(unc > 0)


def test_identical_members_have_zero_uncertainty():
    m = member(0)
    ens = EnsembleDynamics([m, copy.deepcopy(m)]).eval()
    _, unc = predict_flight(ens, *flight(), with_uncertainty=True)
    assert unc.abs().max() < 1e-6


def test_members_must_agree_on_history_length():
    with pytest.raises(ValueError):
        EnsembleDynamics([member(0), build_model({**MCFG, "history_len": 3})])


def test_ensemble_folder_roundtrip_and_finetune_keeps_members_apart(tmp_path):
    ens, cfg = ensemble(2)
    promote(ens, cfg, tmp_path / "e", {"run_name": "ens"})
    loaded, cfg2, meta = load_dir(tmp_path / "e")
    S, A = flight()
    torch.testing.assert_close(predict_flight(loaded, S, A), predict_flight(ens, S, A))
    flights = [simulate_flight(np.random.default_rng(s), 0.6, 0.3) for s in range(3)]
    finetune(loaded, flights[:2], flights[2:], {**cfg2, "epochs": 2})
    a, b = (dict(m.named_parameters()) for m in loaded.members)
    assert not torch.equal(a["dyn.net.0.weight"], b["dyn.net.0.weight"])
    _, unc = predict_flight(loaded, S, A, with_uncertainty=True)
    assert unc.mean() > 0


def test_api_returns_uncertainty_and_monitors_it(tmp_path, monkeypatch):
    ens, cfg = ensemble(2)
    promote(ens, cfg, tmp_path / "e", {"run_name": "ens"})
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "e"))
    monkeypatch.setenv("MONITOR_BLOCK", "10")
    monkeypatch.setenv("MONITOR_REF_BLOCKS", "2")
    S, A = flight()
    _, want = predict_flight(ens, S, A, with_uncertainty=True)
    with TestClient(api.app) as c:
        assert c.get("/health").json()["ensemble"] is True
        got = [c.post("/predict", json={"state": S[t].tolist(), "thrusts": A[t].tolist(),
                                        "flight_id": "f"}).json()["uncertainty"]
               for t in range(len(A))]
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-4, atol=1e-6)
        # also without a flight_id: uncertainty needs no observed outcome
        body = c.post("/predict", json={"state": S[0].tolist(), "thrusts": A[0].tolist()}).json()
        assert body["uncertainty"] > 0
        unc = c.get("/monitor").json()["uncertainty"]
        assert unc["status"] == "ok" and unc["threshold"] > 0
        assert "drone_prediction_uncertainty" in c.get("/metrics").text


def test_plain_models_report_no_uncertainty(tmp_path, monkeypatch):
    promote(member(0), MCFG, tmp_path / "m", {"run_name": "one"})
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    with TestClient(api.app) as c:
        body = c.post("/predict", json={"state": [0, 5, 0, 0, 0, 0], "thrusts": [2.45, 2.45]}).json()
        assert body["uncertainty"] is None
        assert c.get("/monitor").json()["uncertainty"] is None


def test_monitor_uncertainty_alarm():
    mon = LiveMonitor(block=10, ref_blocks=3, k_std=4.0, patience=2)
    mon.set_model("e", [1.0] * 6)
    rng = np.random.default_rng(0)

    def blocks(n, level):
        for _ in range(n * 10):
            mon.record(None, [0.0] * 6, [2.4, 2.4], None, [0.0] * 6, 0.0,
                       uncertainty=level + 0.01 * rng.random())

    blocks(3, 0.1)
    assert mon.unc_threshold is not None and not mon.unfamiliar
    blocks(1, 1.0)
    assert not mon.unfamiliar  # patience 2
    blocks(1, 1.0)
    assert mon.unfamiliar and mon.unc_alarms == 1 and mon.unc_alarm_at == 50
    blocks(2, 0.1)
    assert not mon.unfamiliar
    snap = mon.snapshot()["uncertainty"]
    assert snap["alarms"] == 1 and len(snap["recent_blocks"]) == 7
    # the drift alarm is separate: no flight_id, nothing scored
    assert mon.alarms == 0 and mon.n_observed == 0


def test_parallel_member_finetune_logs_to_the_callers_run():
    ens, cfg = ensemble(2)
    flights = [simulate_flight(np.random.default_rng(s), 0.6, 0.3) for s in range(3)]
    with mlflow.start_run() as run:
        finetune(ens, flights[:2], flights[2:], {**cfg, "epochs": 2})
    keys = mlflow.get_run(run.info.run_id).data.metrics
    assert any(k.startswith("member0_") for k in keys) and any(k.startswith("member1_") for k in keys)
    # threads must not open runs of their own (MLflow's active run is per thread)
    assert len(mlflow.search_runs(search_all_experiments=True)) == 1


def test_finetuned_ensemble_gets_its_own_uncertainty_threshold():
    ens, _ = ensemble(2)
    flights = [flight(s) for s in range(3)]
    new = uncertainty_meta(ens, {}, flights)["uncertainty_threshold"]
    assert new > 0
    # never below the model it came from, never below the flights it was tuned on
    assert uncertainty_meta(ens, {"uncertainty_threshold": 1e-9}, flights)["uncertainty_threshold"] == new
    assert uncertainty_meta(ens, {"uncertainty_threshold": 10.0}, flights)["uncertainty_threshold"] == 10.0
    assert uncertainty_meta(member(0), {"uncertainty_threshold": 1.0}, flights) == {}


def test_reload_replaces_the_uncertainty_threshold():
    mon = LiveMonitor(block=10, ref_blocks=3)
    mon.set_model("a", [1.0] * 6, unc_threshold=0.5)
    mon.set_model("b", [1.0] * 6, reload=True, unc_threshold=0.8)
    assert mon.unc_threshold == 0.8
    mon.set_model("c", [1.0] * 6, reload=True)  # no threshold of its own: calibrate afresh
    assert mon.unc_threshold is None
