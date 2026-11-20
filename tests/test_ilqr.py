"""The planner's closed-form pieces: prior Jacobians and the two-thrust box QP."""
import numpy as np
import torch

from src.ilqr import box_qp, prior_jacobians
from src.model import physics_step

CRAZYFLIE = {"mass": 0.027, "inertia": 1.4e-5, "arm": 0.028, "dt": 0.02, "g": 9.8}


def test_prior_jacobians_match_autograd():
    rng = np.random.default_rng(0)
    X, U = rng.normal(size=(7, 6)), rng.uniform(0.06, 0.29, (7, 2))
    A, B = prior_jacobians(X, U, CRAZYFLIE)
    Aa, Ba = torch.autograd.functional.jacobian(
        lambda x, u: physics_step(x, u, CRAZYFLIE).sum(0), (torch.tensor(X), torch.tensor(U)))
    np.testing.assert_allclose(A, Aa.permute(1, 0, 2).numpy(), atol=1e-12)
    np.testing.assert_allclose(B, Ba.permute(1, 0, 2).numpy(), atol=1e-12)


def test_box_qp_is_optimal_and_reports_free_thrusts():
    rng = np.random.default_rng(1)
    for _ in range(300):
        M = rng.normal(size=(2, 2))
        H, g = M @ M.T + 0.1 * np.eye(2), rng.normal(size=2) * 3
        lo, hi = -rng.uniform(0, 2, 2), rng.uniform(0, 2, 2)
        d, free = box_qp(H, g, lo, hi)
        assert np.all(d >= lo - 1e-12) and np.all(d <= hi + 1e-12)
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 101), np.linspace(lo[1], hi[1], 101))
        P = np.stack([gx.ravel(), gy.ravel()], 1)
        brute = (0.5 * np.einsum("ni,ij,nj->n", P, H, P) + P @ g).min()
        assert 0.5 * d @ H @ d + g @ d <= brute + 1e-9
        np.testing.assert_array_equal(free, (d > lo) & (d < hi))
    # inside the box: the unconstrained optimum, both thrusts free
    d, free = box_qp(np.eye(2), np.array([0.1, -0.2]), -np.ones(2), np.ones(2))
    np.testing.assert_allclose(d, [-0.1, 0.2])
    assert free.all()


def test_box_qp_newton_satisfies_kkt_and_matches_the_closed_form():
    """Projected Newton (any size): optimality conditions on random 4-variable problems, and the
    same answer as the closed form on 2-variable ones."""
    from src.ilqr import box_qp_newton
    rng = np.random.default_rng(2)
    for _ in range(300):
        M = rng.normal(size=(4, 4))
        H, g = M @ M.T + 0.1 * np.eye(4), rng.normal(size=4) * 3
        lo, hi = -rng.uniform(0, 2, 4), rng.uniform(0, 2, 4)
        d, free = box_qp_newton(H, g, lo, hi)
        grad = g + H @ d
        assert np.all(d >= lo - 1e-12) and np.all(d <= hi + 1e-12)
        np.testing.assert_allclose(grad[free], 0, atol=1e-8)                  # free: stationary
        assert np.all(grad[~free & (d <= lo)] >= -1e-8)                       # at lower bound: pushes out
        assert np.all(grad[~free & (d >= hi)] <= 1e-8)                        # at upper bound: pushes out
    for _ in range(200):
        M = rng.normal(size=(2, 2))
        H, g = M @ M.T + 0.1 * np.eye(2), rng.normal(size=2) * 3
        lo, hi = -rng.uniform(0, 2, 2), rng.uniform(0, 2, 2)
        np.testing.assert_allclose(box_qp_newton(H, g, lo, hi)[0], box_qp(H, g, lo, hi)[0], atol=1e-8)


def test_3d_physics_signs_and_jacobians():
    from src.ilqr import prior_jacobians_3d
    from src.model import PHYSICS_3D, physics_step_3d
    p = PHYSICS_3D
    hover = np.full(4, p["mass"] * p["g"] / 4)
    x = np.zeros(12)
    x[:3] = [0.3, -0.2, 1.0]
    nxt = physics_step_3d(torch.tensor(x), torch.tensor(hover), p).numpy()
    np.testing.assert_allclose(nxt, x, atol=1e-12)  # level, hover thrust: stays put
    roll = physics_step_3d(torch.tensor(x), torch.tensor(hover * [1.1, 1.1, 0.9, 0.9]), p).numpy()
    pitch = physics_step_3d(torch.tensor(x), torch.tensor(hover * [0.9, 1.1, 1.1, 0.9]), p).numpy()
    assert roll[9] > 0 and abs(roll[10]) < 1e-12 and pitch[10] > 0 and abs(pitch[9]) < 1e-12
    tilted = x.copy()
    tilted[7] = 0.2  # pitched forward: thrust tips the drone along +x
    assert physics_step_3d(torch.tensor(tilted), torch.tensor(hover), p).numpy()[3] > 0

    rng = np.random.default_rng(3)
    X, U = rng.normal(size=(5, 12)) * 0.3, rng.uniform(0.04, 0.1, (5, 4))
    A, B = prior_jacobians_3d(X, U, p)
    eps = 1e-6
    for k in range(5):
        f = lambda x, u: physics_step_3d(torch.tensor(x), torch.tensor(u), p).numpy()
        Afd = np.stack([(f(X[k] + eps * e, U[k]) - f(X[k] - eps * e, U[k])) / (2 * eps) for e in np.eye(12)], 1)
        Bfd = np.stack([(f(X[k], U[k] + eps * e) - f(X[k], U[k] - eps * e)) / (2 * eps) for e in np.eye(4)], 1)
        np.testing.assert_allclose(A[k], Afd, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(B[k], Bfd, rtol=1e-6, atol=1e-7)


def test_3d_models_shapes_and_translation_invariance():
    from src.model import build_model
    cfg = {"hidden_size": 16, "num_layers": 2, "history_len": 4, "latent_dim": 3, "physics_prior": True,
           "residual_history": True, "system": "quadrotor3d"}
    model = build_model(cfg).eval()
    assert model.N_FEAT == 22 and model.dyn.in_norm.mean.shape == (9 + 4 + 3,)
    x, u = torch.randn(7, 12) * 0.1, torch.full((7, 4), 0.066)
    ctx = model.make_context(torch.randn(7, 5, 12) * 0.1, torch.full((7, 4, 4), 0.066))
    shift = torch.zeros(12)
    shift[:3] = torch.tensor([1.0, -2.0, 0.5])
    with torch.no_grad():
        y, y_shift = model(x, u, ctx), model(x + shift, u, ctx)
    assert y.shape == (7, 12) and torch.allclose(y_shift - y, shift.expand(7, -1), atol=1e-5)
    assert build_model({"model_type": "physics", "system": "quadrotor3d"})(x, u).shape == (7, 12)
