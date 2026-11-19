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
