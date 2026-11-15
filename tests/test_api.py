import json

import pytest
import torch
from fastapi.testclient import TestClient

from src import api
from src.model import build_model

CFG = {"hidden_size": 16, "num_layers": 2}


def write_model(path, cfg, run_name="test-run"):
    torch.manual_seed(0)
    model = build_model(cfg)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "meta.json").write_text(json.dumps({"run_name": run_name}))
    return model.eval()


@pytest.fixture
def client(tmp_path, monkeypatch):
    model = write_model(tmp_path / "m", CFG)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    with TestClient(api.app) as c:
        c.model, c.model_path = model, tmp_path / "m"
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model"]["run_name"] == "test-run"


def test_predict_matches_model(client):
    state, thrusts = [0.1, 5.0, 0.2, -0.1, 0.05, 0.0], [2.4, 2.5]
    r = client.post("/predict", json={"state": state, "thrusts": thrusts})
    assert r.status_code == 200
    body = r.json()
    expected = client.model(torch.tensor([state]), torch.tensor([thrusts]))[0]
    torch.testing.assert_close(torch.tensor(body["next_state"]), expected)
    assert body["state_names"][0] == "px" and body["model_run"] == "test-run"


@pytest.mark.parametrize("payload", [
    {"state": [0.0] * 5, "thrusts": [2.4, 2.4]},          # state too short
    {"state": [0.0] * 6, "thrusts": [2.4]},               # thrusts too short
    {"state": [0.0] * 6},                                 # thrusts missing
    {"state": [0.0] * 5 + ["nan"], "thrusts": [2.4, 2.4]},  # NaN
])
def test_predict_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_wind_model_requires_wind(tmp_path, monkeypatch):
    write_model(tmp_path / "w", {**CFG, "use_wind_input": True})
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "w"))
    with TestClient(api.app) as c:
        body = {"state": [0.0] * 6, "thrusts": [2.4, 2.4]}
        assert c.post("/predict", json=body).status_code == 422
        assert c.post("/predict", json={**body, "wind": [0.5, 0.0]}).status_code == 200


def test_reload_picks_up_new_model(client):
    write_model(client.model_path, CFG, run_name="retrained")
    r = client.post("/reload")
    assert r.status_code == 200 and r.json()["model"]["run_name"] == "retrained"
