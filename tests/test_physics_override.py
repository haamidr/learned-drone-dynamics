"""The physics prior's constants come from the model config when given (another drone)."""
import numpy as np
import pytest
import torch

from src.drift import load_dir, promote
from src.model import PHYSICS, build_model, physics_step
from src.serving import OnnxBackend

CRAZYFLIE = {"mass": 0.027, "inertia": 1.4e-5, "arm": 0.028, "dt": 0.02, "g": 9.8}
HIST = {"hidden_size": 8, "num_layers": 1, "history_len": 3, "latent_dim": 2,
        "physics_prior": True, "residual_history": True}


def test_physics_step_uses_given_constants():
    x = torch.tensor([[0.0, 1.0, 0.1, 0.0, 0.05, 0.0]])
    u = torch.tensor([[0.13, 0.14]])
    p = CRAZYFLIE
    total = 0.27
    want_vx = 0.1 + p["dt"] * (-total * np.sin(0.05) / p["mass"])
    want_omega = p["dt"] * 0.01 * p["arm"] / p["inertia"]
    got = physics_step(x, u, p)[0]
    assert got[2].item() == pytest.approx(want_vx, rel=1e-5)
    assert got[5].item() == pytest.approx(want_omega, rel=1e-5)
    assert torch.equal(physics_step(x, u), physics_step(x, u, PHYSICS))  # default unchanged


def test_models_built_with_physics_use_it_everywhere(tmp_path):
    torch.manual_seed(0)
    cfg = {**HIST, "physics": CRAZYFLIE}
    m = build_model(cfg).eval()
    assert m.physics == CRAZYFLIE and m.dyn.physics == CRAZYFLIE
    assert build_model(HIST).physics == PHYSICS
    with pytest.raises(ValueError):
        build_model({**HIST, "physics": {"mas": 1.0}})  # typo caught
    # the prior's prediction: with zero residual output, next state = physics_step(.., CRAZYFLIE)
    with torch.no_grad():
        m.dyn.net[-1].weight.zero_()
        m.dyn.net[-1].bias.zero_()
    x, u = torch.tensor([[0.0, 1.0, 0.1, 0.0, 0.05, 0.0]]), torch.tensor([[0.13, 0.14]])
    ctx = torch.zeros(1, 2)
    torch.testing.assert_close(m(x, u, ctx), physics_step(x, u, CRAZYFLIE))
    # saved and served: the constants travel in config.json, and the ONNX export agrees
    promote(m, cfg, tmp_path / "m", {"run_name": "cf"})
    loaded, cfg2, _ = load_dir(tmp_path / "m")
    assert cfg2["physics"] == CRAZYFLIE and loaded.physics == CRAZYFLIE
    out, _ = OnnxBackend(tmp_path / "m").step(x.numpy(), u.numpy(), ctx.numpy())
    np.testing.assert_allclose(out, physics_step(x, u, CRAZYFLIE)[0].numpy(), rtol=1e-5, atol=1e-6)
