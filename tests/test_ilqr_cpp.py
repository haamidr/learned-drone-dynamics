"""The C++ planner (ilqr_cpp) against its Python reference (src.ilqr, src.model).

Skipped where the extension is not built (cd ilqr_cpp && python setup.py build_ext --inplace),
unless REQUIRE_ILQR_CPP=1 (CI), which makes a missing build a failure instead."""
import os

import numpy as np
import pytest
import torch

if os.environ.get("REQUIRE_ILQR_CPP") == "1":
    import ilqr_cpp
else:
    ilqr_cpp = pytest.importorskip("ilqr_cpp", exc_type=ImportError)

from src.ilqr import box_qp, forward_pass_module, plan, prior_jacobians  # noqa: E402
from src.model import DynamicsMLP, HistoryDynamics, PhysicsDynamics  # noqa: E402

CRAZYFLIE = {"mass": 0.027, "inertia": 1.4e-5, "arm": 0.028, "dt": 0.02, "g": 9.8}
HOVER = CRAZYFLIE["mass"] * CRAZYFLIE["g"] / 2
LO, HI = np.array([0.03, 0.03]), np.array([0.35, 0.35])


def randomize(model, seed, res_scale=0.01):
    """Random weights and normalizers, so every part of the model matters (a trained model
    would do; this keeps the test self-contained). The residual is kept small, as trained."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, t in model.named_buffers():
            if name.endswith("mean"):
                t.copy_(torch.randn(t.shape, generator=g) * 0.3)
            elif name.endswith("std"):
                t.copy_(torch.rand(t.shape, generator=g) + 0.5)
            elif name == "default_context":
                t.copy_(torch.randn(t.shape, generator=g))
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) / np.sqrt(p.shape[-1]))
        mlp = model.dyn if isinstance(model, HistoryDynamics) else model
        norm = mlp.res_norm if mlp.physics_prior else mlp.out_norm
        norm.std.mul_(res_scale)
        norm.mean.mul_(res_scale)
    return model.eval()


MODELS = {
    "physics": lambda: PhysicsDynamics(physics=CRAZYFLIE),
    "mlp": lambda: randomize(DynamicsMLP(hidden_size=32, physics=CRAZYFLIE), 1),
    "hybrid": lambda: randomize(DynamicsMLP(hidden_size=32, physics_prior=True, physics=CRAZYFLIE), 2),
    "history-hybrid": lambda: randomize(HistoryDynamics(history_len=10, latent_dim=4, hidden_size=32,
                                                        physics_prior=True, residual_history=True,
                                                        physics=CRAZYFLIE), 3),
    "history": lambda: randomize(HistoryDynamics(history_len=5, latent_dim=3, hidden_size=32, num_layers=2,
                                                 physics=CRAZYFLIE), 4),
}


def states(rng, n):
    x = rng.normal(size=(n, 6)) * [0.5, 0.5, 0.3, 0.3, 0.2, 1.0]
    x[:, 1] += 1.0
    return x


def context_of(model, rng):
    if not getattr(model, "history_len", 0):
        return None
    return model.default_context[None] + 0.1 * torch.randn(1, model.context_dim)


def test_closed_form_pieces_match_python():
    rng = np.random.default_rng(0)
    p = ilqr_cpp.physics(CRAZYFLIE)
    for _ in range(200):
        M = rng.normal(size=(2, 2))
        H, g = M @ M.T + 0.1 * np.eye(2), rng.normal(size=2) * 3
        lo, hi = -rng.uniform(0, 2, 2), rng.uniform(0, 2, 2)
        d, free = ilqr_cpp.box_qp(H, g, lo, hi)
        d_ref, free_ref = box_qp(H, g, lo, hi)
        np.testing.assert_allclose(d, d_ref, rtol=1e-12, atol=1e-12)
        assert list(free) == list(free_ref)
    X, U = states(rng, 5), rng.uniform(0.05, 0.3, (5, 2))
    A_ref, B_ref = prior_jacobians(X, U, CRAZYFLIE)
    for k in range(5):
        A, B = ilqr_cpp.prior_jacobian(p, X[k], U[k])
        np.testing.assert_allclose(A, A_ref[k], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(B, B_ref[k], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("name", MODELS)
def test_one_step_prediction_matches_torch(name):
    model, rng = MODELS[name](), np.random.default_rng(1)
    dyn = ilqr_cpp.dynamics_from_torch(model)
    X, U = states(rng, 20), rng.uniform(0.05, 0.3, (20, 2))
    ctx = context_of(model, rng)
    with torch.no_grad():
        c = None if ctx is None else ctx.expand(20, -1)
        ref = model(torch.tensor(X, dtype=torch.float32), torch.tensor(U, dtype=torch.float32), c).double().numpy()
    c = np.zeros(0, np.float32) if ctx is None else ctx[0].numpy()
    got = np.array([dyn.predict(X[i], U[i], c) for i in range(20)])
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", ["history-hybrid", "history"])
def test_context_matches_torch(name):
    model, rng = MODELS[name](), np.random.default_rng(2)
    K = model.history_len
    dyn = ilqr_cpp.dynamics_from_torch(model)
    for _ in range(5):
        hs, ha = states(rng, K + 1), rng.uniform(0.05, 0.3, (K, 2))
        with torch.no_grad():
            ref = model.make_context(torch.tensor(hs, dtype=torch.float32)[None],
                                     torch.tensor(ha, dtype=torch.float32)[None])[0].numpy()
        np.testing.assert_allclose(dyn.context(hs, ha), ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dyn.default_context, model.default_context.numpy())


@pytest.mark.parametrize("name", ["physics", "hybrid", "history-hybrid"])
def test_plan_matches_python_ilqr(name):
    """Whole iLQR plans, from several starts, against src.ilqr.plan with the torch forward pass."""
    model, rng = MODELS[name](), np.random.default_rng(3)
    H = 20
    uses_ctx = bool(getattr(model, "history_len", 0))
    fp = forward_pass_module(model, H, HOVER, uses_ctx)
    lo, hi = torch.tensor(LO, dtype=torch.float32), torch.tensor(HI, dtype=torch.float32)
    planner = ilqr_cpp.Planner(ilqr_cpp.dynamics_from_torch(model), ilqr_cpp.physics(CRAZYFLIE), H, 2, HOVER, LO, HI)
    t = np.arange(1, H + 1) * CRAZYFLIE["dt"]
    for trial in range(5):
        x0 = states(rng, 1)[0] * 0.3 + [0, 0, 0, 0, 0, 0]
        ref = np.zeros((H, 6))
        ref[:, 0], ref[:, 1] = 0.3 * np.sin(2 * t + trial), 1.0 + 0.2 * np.cos(2 * t)
        U0 = np.full((H, 2), HOVER) + rng.normal(size=(H, 2)) * 0.01
        ctx = context_of(model, rng)
        c = torch.zeros(1, 1) if ctx is None else ctx

        def forward_pass(x0_, X, U, K, d, ref_, ctx_):
            return fp(x0_, X, U, K, d, ref_, c, lo, hi)

        with torch.no_grad():
            U_ref = plan(forward_pass, CRAZYFLIE, torch.tensor(x0, dtype=torch.float32),
                         torch.tensor(U0, dtype=torch.float32), torch.tensor(ref, dtype=torch.float32),
                         c, HOVER, LO, HI, iters=2).double().numpy()
        U = planner.plan(x0, U0.astype(np.float32).astype(np.float64), ref,
                         np.zeros(0, np.float32) if ctx is None else ctx[0].numpy())
        assert U.shape == (H, 2) and np.all(U >= LO - 1e-12) and np.all(U <= HI + 1e-12)
        np.testing.assert_allclose(U, U_ref, rtol=1e-3, atol=1e-5)  # float32 vs double states


def test_rejects_bad_shapes():
    planner = ilqr_cpp.Planner(ilqr_cpp.Dynamics(ilqr_cpp.physics(CRAZYFLIE)), ilqr_cpp.physics(CRAZYFLIE),
                               20, 2, HOVER, LO, HI)
    with pytest.raises(ValueError):
        planner.plan(np.zeros(6), np.zeros((19, 2)), np.zeros((20, 6)), np.zeros(0, np.float32))
    hybrid = ilqr_cpp.dynamics_from_torch(MODELS["history-hybrid"]())
    with pytest.raises(ValueError):
        hybrid.predict(np.zeros(6), np.zeros(2), np.zeros(3, np.float32))  # context_dim is 4


# --- 3D quadrotor: the same checks for Dynamics3D / Planner3D -----------------------------------

from src.ilqr import box_qp_newton, prior_jacobians_3d  # noqa: E402
from src.model import PHYSICS_3D, physics_step_3d  # noqa: E402

HOVER_3D = PHYSICS_3D["mass"] * PHYSICS_3D["g"] / 4
LO_3D, HI_3D = np.full(4, 0.028), np.full(4, 0.148)

MODELS_3D = {
    "physics": lambda: PhysicsDynamics(system="quadrotor3d"),
    "hybrid": lambda: randomize(DynamicsMLP(hidden_size=32, physics_prior=True, system="quadrotor3d"), 5),
    "history-hybrid": lambda: randomize(HistoryDynamics(history_len=10, latent_dim=4, hidden_size=32,
                                                        physics_prior=True, residual_history=True,
                                                        system="quadrotor3d"), 6),
    "history": lambda: randomize(HistoryDynamics(history_len=5, latent_dim=3, hidden_size=32, num_layers=2,
                                                 system="quadrotor3d"), 7),
}


def states_3d(rng, n):
    x = rng.normal(size=(n, 12)) * [0.5, 0.5, 0.3, 0.3, 0.3, 0.3, 0.15, 0.15, 0.3, 0.5, 0.5, 0.5]
    x[:, 2] += 1.0
    return x


def test_3d_physics_jacobians_and_qp_match_python():
    rng = np.random.default_rng(10)
    p = ilqr_cpp.physics3d(PHYSICS_3D)
    X, U = states_3d(rng, 8), rng.uniform(0.03, 0.12, (8, 4))
    A_ref, B_ref = prior_jacobians_3d(X, U, PHYSICS_3D)
    for k in range(8):
        nxt = physics_step_3d(torch.tensor(X[k]), torch.tensor(U[k]), PHYSICS_3D).numpy()
        np.testing.assert_allclose(ilqr_cpp.physics_step_3d(p, X[k], U[k]), nxt, rtol=1e-13, atol=1e-13)
        A, B = ilqr_cpp.prior_jacobian_3d(p, X[k], U[k])
        np.testing.assert_allclose(A, A_ref[k], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(B, B_ref[k], rtol=1e-11, atol=1e-11)
    for _ in range(200):
        M = rng.normal(size=(4, 4))
        H, g = M @ M.T + 0.1 * np.eye(4), rng.normal(size=4) * 3
        lo, hi = -rng.uniform(0, 2, 4), rng.uniform(0, 2, 4)
        d, free = ilqr_cpp.box_qp_3d(H, g, lo, hi)
        d_ref, free_ref = box_qp_newton(H, g, lo, hi)
        np.testing.assert_allclose(d, d_ref, rtol=1e-9, atol=1e-10)
        assert list(free) == list(free_ref)


@pytest.mark.parametrize("name", MODELS_3D)
def test_3d_prediction_and_context_match_torch(name):
    model, rng = MODELS_3D[name](), np.random.default_rng(11)
    dyn = ilqr_cpp.dynamics_from_torch(model)
    assert isinstance(dyn, ilqr_cpp.Dynamics3D)
    X, U = states_3d(rng, 20), rng.uniform(0.03, 0.12, (20, 4))
    ctx = context_of(model, rng)
    with torch.no_grad():
        c = None if ctx is None else ctx.expand(20, -1)
        ref = model(torch.tensor(X, dtype=torch.float32), torch.tensor(U, dtype=torch.float32), c).double().numpy()
    c = np.zeros(0, np.float32) if ctx is None else ctx[0].numpy()
    got = np.array([dyn.predict(X[i], U[i], c) for i in range(20)])
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    if getattr(model, "history_len", 0):
        K = model.history_len
        hs, ha = states_3d(rng, K + 1), rng.uniform(0.03, 0.12, (K, 4))
        with torch.no_grad():
            ref_c = model.make_context(torch.tensor(hs, dtype=torch.float32)[None],
                                       torch.tensor(ha, dtype=torch.float32)[None])[0].numpy()
        np.testing.assert_allclose(dyn.context(hs, ha), ref_c, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["physics", "hybrid", "history-hybrid"])
def test_3d_plan_matches_python_ilqr(name):
    model, rng = MODELS_3D[name](), np.random.default_rng(12)
    H = 20
    uses_ctx = bool(getattr(model, "history_len", 0))
    fp = forward_pass_module(model, H, HOVER_3D, uses_ctx, system="quadrotor3d")
    lo, hi = torch.tensor(LO_3D, dtype=torch.float32), torch.tensor(HI_3D, dtype=torch.float32)
    _, planner = ilqr_cpp.planner_for(model, PHYSICS_3D, H, 2, HOVER_3D, LO_3D, HI_3D)
    t = np.arange(1, H + 1) * 0.02
    moved = 0.0
    for trial in range(4):
        x0 = states_3d(rng, 1)[0] * 0.3
        x0[2] += 0.7
        ref = np.zeros((H, 12))
        ref[:, 0], ref[:, 1], ref[:, 2] = 0.2 * np.sin(2 * t + trial), 0.1 * np.cos(t), 1.0 + 0.1 * np.cos(2 * t)
        U0 = (np.full((H, 4), HOVER_3D) + rng.normal(size=(H, 4)) * 0.002).astype(np.float32).astype(np.float64)
        ctx = context_of(model, rng)
        c = torch.zeros(1, 1) if ctx is None else ctx

        def forward_pass(x0_, X, U, K, d, ref_, ctx_):
            return fp(x0_, X, U, K, d, ref_, c, lo, hi)

        with torch.no_grad():
            U_ref = plan(forward_pass, PHYSICS_3D, torch.tensor(x0, dtype=torch.float32),
                         torch.tensor(U0, dtype=torch.float32), torch.tensor(ref, dtype=torch.float32),
                         c, HOVER_3D, LO_3D, HI_3D, iters=2, system="quadrotor3d").double().numpy()
        U = planner.plan(x0, U0, ref, np.zeros(0, np.float32) if ctx is None else ctx[0].numpy())
        assert U.shape == (H, 4) and np.all(U >= LO_3D - 1e-12) and np.all(U <= HI_3D + 1e-12)
        np.testing.assert_allclose(U, U_ref, rtol=1e-3, atol=1e-5)
        moved = max(moved, np.abs(U - U0).max())
    assert moved > 1e-3  # the plans really changed (the test is not trivially satisfied)
