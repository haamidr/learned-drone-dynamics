"""ONNX export and the onnxruntime backend: same answers as torch for every model type."""
import subprocess
import sys

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src import api
from src.drift import promote, simulate_flight
from src.generate_data import generate_trajectories
from src.model import EnsembleDynamics, LinearDynamics, build_model
from src.serving import OnnxBackend, TorchBackend, load_backend

BASE = {"hidden_size": 16, "num_layers": 2, "learning_rate": 1e-3, "epochs": 1, "batch_size": 32,
        "multistep_horizon": 3, "multistep_weight": 0.0}
HIST = {**BASE, "history_len": 4, "latent_dim": 2}
CASES = {
    "mlp": BASE,
    "hybrid": {**BASE, "physics_prior": True},
    "wind-input": {**BASE, "use_wind_input": True},
    "history": HIST,
    "hybrid-residual-history": {**HIST, "physics_prior": True, "residual_history": True},
    "physics": {"model_type": "physics"},
    "linear": {"model_type": "linear"},
}


def fitted(cfg, seed=0):
    torch.manual_seed(seed)
    m = build_model(cfg)
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(3, 20, np.random.default_rng(seed)))
    X, U, Y = S[:, :-1].reshape(-1, 6), A.reshape(-1, 2), S[:, 1:].reshape(-1, 6)
    if isinstance(m, LinearDynamics):
        m.fit(X, U, Y)
    elif m.history_len:
        m.fit_normalizers(S, A)
        m.fit_default_context(S, A)
    elif hasattr(m, "fit_normalizers"):
        ctx = torch.randn(len(X), 2) if m.context_dim else None
        m.fit_normalizers(X, U, Y, ctx)
    with torch.no_grad():  # random but not tiny weights, so differences would show
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return m.eval()


def ensemble_case():
    members = [fitted({**HIST, "physics_prior": True, "residual_history": True}, s) for s in range(3)]
    cfg = {"model_type": "ensemble",
           "members": [{**HIST, "physics_prior": True, "residual_history": True}] * 3}
    return EnsembleDynamics(members).eval(), cfg


def both_backends(tmp_path, model, cfg):
    promote(model, cfg, tmp_path / "m", {"run_name": "x"})
    return OnnxBackend(tmp_path / "m"), TorchBackend(tmp_path / "m")


def inputs(rng, b=5, c=0, k=0):
    f = lambda *s: rng.normal(size=s).astype(np.float32)
    out = {"state": f(b, 6), "thrusts": (2.45 + f(b, 2)), "context": f(b, c) if c else None}
    if k:
        out["hs"], out["ha"] = f(b, k + 1, 6), 2.45 + f(b, k, 2)
    return out


@pytest.mark.parametrize("name", [*CASES, "ensemble"])
def test_onnx_matches_torch(tmp_path, name):
    model, cfg = ensemble_case() if name == "ensemble" else (fitted(CASES[name]), CASES[name])
    onnx_b, torch_b = both_backends(tmp_path, model, cfg)
    assert onnx_b.info == {**torch_b.info, **{k: onnx_b.info[k] for k in
                                              ("format", "opset", "inputs", "outputs", "model_pt_sha256")}}
    rng = np.random.default_rng(1)
    x = inputs(rng, b=1, c=model.context_dim, k=model.history_len)
    if model.history_len:
        np.testing.assert_allclose(onnx_b.context(x["hs"], x["ha"]), torch_b.context(x["hs"], x["ha"]),
                                   rtol=1e-4, atol=1e-5)
        x["context"] = torch_b.context(x["hs"], x["ha"])
    (a, ua), (b, ub) = (be.step(x["state"], x["thrusts"], x["context"]) for be in (onnx_b, torch_b))
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
    assert (ua is None) == (ub is None) == (name != "ensemble")
    if ua is not None:
        assert ua == pytest.approx(ub, rel=1e-3, abs=1e-6)


def test_onnx_graphs_take_any_batch_size(tmp_path):
    model, cfg = ensemble_case()
    onnx_b, _ = both_backends(tmp_path, model, cfg)
    x = inputs(np.random.default_rng(0), b=7, c=model.context_dim, k=model.history_len)
    assert onnx_b.context(x["hs"], x["ha"]).shape == (7, model.context_dim)
    out = onnx_b.step_session.run(None, {"state": x["state"], "thrusts": x["thrusts"],
                                         "context": x["context"]})
    assert out[0].shape == (7, 6) and out[1].shape == (7,)


def test_stale_export_is_refused_and_auto_falls_back_to_torch(tmp_path):
    promote(fitted(BASE), BASE, tmp_path / "m", {"run_name": "x"})
    assert load_backend(tmp_path / "m").kind == "onnx"
    torch.save(fitted(BASE, seed=5).state_dict(), tmp_path / "m" / "model.pt")  # weights changed
    with pytest.raises(RuntimeError, match="different model.pt"):
        OnnxBackend(tmp_path / "m")
    assert load_backend(tmp_path / "m").kind == "torch"
    with pytest.raises(RuntimeError):
        load_backend(tmp_path / "m", "onnx")


def test_api_gives_the_same_answers_on_both_backends(tmp_path, monkeypatch):
    model, cfg = ensemble_case()
    promote(model, cfg, tmp_path / "e", {"run_name": "ens"})
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "e"))
    S, A = simulate_flight(np.random.default_rng(3), 0.55, 0.4)
    results = {}
    for kind in ("onnx", "torch"):
        monkeypatch.setenv("MODEL_BACKEND", kind)
        with TestClient(api.app) as c:
            assert c.get("/health").json()["backend"] == kind
            results[kind] = [c.post("/predict", json={"state": S[t].tolist(), "thrusts": A[t].tolist(),
                                                      "flight_id": "f"}).json() for t in range(12)]
    for a, b in zip(results["onnx"], results["torch"]):
        assert a["history_steps"] == b["history_steps"]
        np.testing.assert_allclose(a["next_state"], b["next_state"], rtol=1e-4, atol=1e-5)
        assert a["uncertainty"] == pytest.approx(b["uncertainty"], rel=1e-3, abs=1e-6)
    assert results["onnx"][-1]["history_steps"] == 4  # history was used, not only the default


def test_api_runs_without_torch(tmp_path):
    """What the Docker image relies on: serving imports neither torch nor MLflow."""
    promote(fitted(HIST), HIST, tmp_path / "m", {"run_name": "x"})
    code = f"""
import sys
sys.modules["torch"] = None   # any 'import torch' now fails
sys.modules["mlflow"] = None
import os
os.environ["MODEL_DIR"] = {str(tmp_path / "m")!r}
from fastapi.testclient import TestClient
from src import api
with TestClient(api.app) as c:
    assert c.get("/health").json()["backend"] == "onnx"
    r = c.post("/predict", json={{"state": [0, 5, 0, 0, 0, 0], "thrusts": [2.45, 2.45]}})
    assert r.status_code == 200, r.text
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-2000:]
