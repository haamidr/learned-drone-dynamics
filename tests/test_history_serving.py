"""Serving history models: one prediction rule shared by the API, the monitor and retraining."""
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src import api
from src.autoretrain import read_log, score_records
from src.drift import finetune, flight_score, load_dir, simulate_flight
from src.generate_data import generate_trajectories, sample_mass
from src.model import build_model, load_weights, predict_flight

HCFG = {"hidden_size": 16, "num_layers": 2, "history_len": 4, "latent_dim": 2,
        "learning_rate": 1e-3, "epochs": 2, "batch_size": 32, "multistep_horizon": 3,
        "multistep_weight": 0.01}


def history_model():
    torch.manual_seed(0)
    model = build_model(HCFG)
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(3, 20, np.random.default_rng(0)))
    model.fit_normalizers(S, A)
    model.fit_default_context(S, A)
    return model.eval()


def flight(seed=1, mass=0.55, wind=0.2):
    return simulate_flight(np.random.default_rng(seed), mass, wind)


def test_default_context_is_mean_latent():
    model = history_model()
    assert model.default_context.abs().sum() > 0
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(1, 4, np.random.default_rng(5)))
    model.fit_default_context(S, A)  # exactly one window
    torch.testing.assert_close(model.default_context, model.make_context(S, A)[0])


def test_predict_flight_uses_history_after_k_steps():
    model, (S, A) = history_model(), flight()
    pred = predict_flight(model, S, A)
    S_t, A_t = torch.tensor(S, dtype=torch.float32), torch.tensor(A, dtype=torch.float32)
    K = model.history_len
    for t in (0, K - 1):  # not enough history yet: default context
        torch.testing.assert_close(pred[t], model(S_t[t:t + 1], A_t[t:t + 1], model.default_context[None])[0])
    for t in (K, 37):
        ctx = model.make_context(S_t[None, t - K:t + 1], A_t[None, t - K:t])
        torch.testing.assert_close(pred[t], model(S_t[t:t + 1], A_t[t:t + 1], ctx)[0])


def test_load_weights_accepts_old_history_models(tmp_path):
    model = history_model()
    sd = {k: v for k, v in model.state_dict().items() if k != "default_context"}
    torch.save(sd, tmp_path / "old.pt")
    loaded = load_weights(build_model(HCFG), tmp_path / "old.pt")
    assert torch.all(loaded.default_context == 0)
    torch.save({**sd, "bogus": torch.zeros(1)}, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):
        load_weights(build_model(HCFG), tmp_path / "bad.pt")


def test_sample_mass():
    rng = np.random.default_rng(0)
    assert np.all(sample_mass(3, rng, 0.6) == 0.6)
    m = sample_mass(1000, rng, mass_range=(0.4, 0.7))
    assert m.min() >= 0.4 and m.max() <= 0.7 and m.std() > 0.05


@pytest.fixture
def hclient(tmp_path, monkeypatch):
    model = history_model()
    d = tmp_path / "h"
    d.mkdir()
    torch.save(model.state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps(HCFG))
    (d / "meta.json").write_text(json.dumps({"run_name": "hist"}))
    monkeypatch.setenv("MODEL_DIR", str(d))
    monkeypatch.setenv("MONITOR_BLOCK", "10")
    monkeypatch.setenv("TRAFFIC_LOG", str(tmp_path / "log.jsonl"))
    with TestClient(api.app) as c:
        c.model, c.dir, c.log = model, d, tmp_path / "log.jsonl"
        yield c


def test_api_serves_history_model_like_predict_flight(hclient):
    S, A = flight()
    assert hclient.get("/health").json()["history_len"] == HCFG["history_len"]
    preds, used = [], []
    for t in range(len(A)):
        body = hclient.post("/predict", json={"state": S[t].tolist(), "thrusts": A[t].tolist(),
                                              "flight_id": "f"}).json()
        preds.append(body["next_state"])
        used.append(body["history_steps"])
        if t == 20:  # another flight in between does not disturb this one's history
            hclient.post("/predict", json={"state": S[0].tolist(), "thrusts": A[0].tolist(),
                                           "flight_id": "other"})
    K = HCFG["history_len"]
    assert used == [0] * K + [K] * (len(A) - K)
    torch.testing.assert_close(torch.tensor(preds), predict_flight(hclient.model, S, A),
                               rtol=1e-5, atol=1e-5)

    # without a flight_id: default context
    body = hclient.post("/predict", json={"state": S[50].tolist(), "thrusts": A[50].tolist()}).json()
    assert body["history_steps"] == 0

    # the retrainer's score of the served model is the score the API logged
    hclient.app.state.monitor.log.flush()
    recs = [r for r in read_log(hclient.log) if r["flight_id"] == "f"]
    assert len(recs) == len(A) - 1
    assert score_records(hclient.model, recs) == pytest.approx(np.mean([r["score"] for r in recs]), rel=1e-4)
    assert score_records(hclient.model, recs, after=recs[49]["n"]) == pytest.approx(
        np.mean([r["score"] for r in recs[50:]]), rel=1e-4)


def test_history_kept_across_reload(hclient):
    S, A = flight()
    K = HCFG["history_len"]
    for t in range(K):
        hclient.post("/predict", json={"state": S[t].tolist(), "thrusts": A[t].tolist(), "flight_id": "f"})
    assert hclient.post("/reload").status_code == 200
    body = hclient.post("/predict", json={"state": S[K].tolist(), "thrusts": A[K].tolist(),
                                          "flight_id": "f"}).json()
    assert body["history_steps"] == K


def test_drift_tools_fine_tune_history_models(hclient):
    model, cfg, _ = load_dir(hclient.dir)
    assert model.history_len == HCFG["history_len"]
    flights = [flight(s, mass=0.6, wind=0.3) for s in range(4)]
    before = np.mean([flight_score(model, *f) for f in flights[2:]])
    finetune(model, flights[:2], flights[2:], {**cfg, "epochs": 30})
    after = np.mean([flight_score(model, *f) for f in flights[2:]])
    assert after < before
