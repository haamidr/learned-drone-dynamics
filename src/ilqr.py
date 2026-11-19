"""Building blocks of the iLQR planner (benchmarks/safe_control_gym/ours.py), in NumPy.

- box_qp: the per-step thrust update under thrust bounds (box-constrained iLQR, Tassa et al. 2014)
- prior_jacobians: derivatives of the physics prior (src.model.physics_step) in closed form
"""
import numpy as np


def box_qp(H, g, lo, hi):
    """min 0.5 d'Hd + g'd subject to lo <= d <= hi, for two variables (thrusts), in closed form.
    Returns d and the mask of variables not held at a bound."""
    # unconstrained optimum; if it is inside the box, done
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    d = np.array([H[1, 1] * -g[0] + H[0, 1] * g[1], H[1, 0] * g[0] - H[0, 0] * g[1]]) / det
    if np.all((d >= lo) & (d <= hi)):
        return d, np.array([True, True])
    # otherwise the optimum is on an edge (one variable at a bound) or a corner
    best, best_d, best_free = np.inf, None, None
    for i in (0, 1):
        j = 1 - i
        for bound in (lo[i], hi[i]):
            e = np.empty(2)
            e[i] = bound
            e[j] = np.clip(-(g[j] + H[j, i] * bound) / H[j, j], lo[j], hi[j])
            val = 0.5 * e @ H @ e + g @ e
            if val < best:
                free = np.array([False, False])
                free[j] = lo[j] < e[j] < hi[j]
                best, best_d, best_free = val, e, free
    return best_d, best_free


def prior_jacobians(X, U, p):
    """d x_k+1 / d x_k and d x_k+1 / d u_k of src.model.physics_step, in closed form. X (H, 6), U (H, 2)."""
    H, dt, m = len(U), p["dt"], p["mass"]
    phi, total = X[:, 4], U.sum(1)
    A = np.tile(np.eye(6), (H, 1, 1))
    A[:, 0, 2] = A[:, 1, 3] = A[:, 4, 5] = dt
    A[:, 2, 4] = -dt * total * np.cos(phi) / m
    A[:, 3, 4] = -dt * total * np.sin(phi) / m
    B = np.zeros((H, 6, 2))
    B[:, 2, :] = (-dt * np.sin(phi) / m)[:, None]
    B[:, 3, :] = (dt * np.cos(phi) / m)[:, None]
    B[:, 5, 0], B[:, 5, 1] = -dt * p["arm"] / p["inertia"], dt * p["arm"] / p["inertia"]
    return A, B
