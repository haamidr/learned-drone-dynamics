"""Hybrid models: simplified physics + a learned residual."""
import json

import numpy as np
import torch
from fastapi.testclient import TestClient

from src import api
from src.drift import simulate_flight
from src.generate_data import generate_trajectories
from src.model import build_model, load_weights, physics_step, predict_flight
from src.simulator import DT, dynamics

HCFG = {"hidden_size": 16, "num_layers": 2, "history_len": 4, "latent_dim": 2,
        "physics_prior": True}


def test_physics_step_is_euler_step_of_the_nominal_simulator():
    rng = np.random.default_rng(0)
    for _ in range(5):
        x, u = rng.normal(size=6), rng.uniform(1.5, 3.5, 2)
        want = x + DT * dynamics(x, u)
        got = physics_step(torch.tensor(x), torch.tensor(u)).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-10)


def hybrid():
    torch.manual_seed(0)
    model = build_model(HCFG)
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(3, 20, np.random.default_rng(0)))
    model.fit_normalizers(S, A)
    model.fit_default_context(S, A)
    return model.eval(), S, A


def test_hybrid_outputs_physics_plus_residual_and_loss_units_match():
    model, S, A = hybrid()
    x, u = S[:, :-1].reshape(-1, 6), A.reshape(-1, 2)
    ctx = model.default_context.expand(len(x), -1)
    with torch.no_grad():
        model.dyn.net[-1].weight.zero_()
        model.dyn.net[-1].bias.zero_()  # network output 0 -> residual = its training mean
        torch.testing.assert_close(model(x, u, ctx),
                                   physics_step(x, u) + model.dyn.res_norm.mean)
    for p in model.parameters():  # random network again
        torch.nn.init.normal_(p, std=0.3)
    with torch.no_grad():  # the training loss sees the same prediction, in delta-std units
        torch.testing.assert_close(model.forward_normalized(x, u, ctx),
                                   model.out_norm.normalize(model(x, u, ctx) - x))
    # out_norm keeps the scale of the whole delta, so scores compare across model types
    torch.testing.assert_close(model.out_norm.std, (S[:, 1:] - S[:, :-1]).reshape(-1, 6).std(0))


def test_hybrid_saves_loads_and_is_served(tmp_path, monkeypatch):
    model, _, _ = hybrid()
    d = tmp_path / "h"
    d.mkdir()
    torch.save(model.state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps(HCFG))
    loaded = load_weights(build_model(HCFG), d / "model.pt").eval()
    S, A = simulate_flight(np.random.default_rng(1), 0.55, 0.2)
    torch.testing.assert_close(predict_flight(loaded, S, A), predict_flight(model, S, A))

    monkeypatch.setenv("MODEL_DIR", str(d))
    monkeypatch.setenv("TRAFFIC_LOG", str(tmp_path / "log.jsonl"))
    with TestClient(api.app) as c:
        preds = [c.post("/predict", json={"state": S[t].tolist(), "thrusts": A[t].tolist(),
                                          "flight_id": "f"}).json()["next_state"]
                 for t in range(len(A))]
    torch.testing.assert_close(torch.tensor(preds), predict_flight(model, S, A),
                               rtol=1e-5, atol=1e-5)


def test_physics_baseline_needs_no_training():
    model = build_model({"model_type": "physics"})
    x, u = torch.zeros(3, 6), torch.full((3, 2), 2.4525)  # hover thrust
    torch.testing.assert_close(model(x, u), physics_step(x, u))
    assert model.history_len == 0 and model.context_dim == 0


def test_residual_history_features_are_zero_when_physics_is_right():
    from src.model import history_features
    x, states, thrusts = torch.zeros(6), [], torch.full((10, 2), 2.5)
    x[1] = 5.0
    for u in thrusts:  # a history that follows the physics prior exactly
        states.append(x)
        x = physics_step(x, u)
    S = torch.stack(states + [x])[None]
    feats = history_features(S, thrusts[None], physics_residual=True)
    torch.testing.assert_close(feats[..., -4:], torch.zeros(1, 10, 4))
    raw = history_features(S, thrusts[None])
    assert raw[..., -4:].abs().max() > 1e-3  # the plain change is not zero (it climbs)
    model = build_model({**HCFG, "residual_history": True})
    assert model.residual_history
