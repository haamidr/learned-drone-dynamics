"""The iLQR planner of benchmarks/safe_control_gym/ours.py, in Python (the reference for the
C++ version in ilqr_cpp/).

- box_qp: the per-step thrust update under thrust bounds (box-constrained iLQR, Tassa et al. 2014)
- prior_jacobians: derivatives of the physics prior (src.model.physics_step) in closed form
- backward_pass, plan: the iLQR iterations (NumPy backward pass)
- forward_pass_module: the model's rollout for every line-search step size, as one torch graph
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


# The cost of the benchmark's MPC for the 2D quadrotor: Q on the error to the reference
# (our state order: px, pz, vx, vz, phi, omega), R on thrust away from hover.
Q = np.array([5.0, 5.0, 0.1, 0.1, 0.1, 0.1])
R = 0.1
STEP_SIZES = (1.0, 0.5, 0.25, 0.1, 0.0)  # line search, all evaluated in one forward pass


def backward_pass(X, U, ref, physics, hover, lo, hi):
    """iLQR backward pass with thrust bounds, linearised with the prior's derivatives along the
    predicted plan X (H+1, 6), U (H, 2); ref (H, 6) is the reference for X[1:].
    Returns the gains K (H, 2, 6) and the open-loop steps d (H, 2)."""
    H = len(U)
    A, B = prior_jacobians(X[:-1], U, physics)
    err = X[1:] - ref
    Qxx_cost, Ruu = np.diag(2 * Q), 2 * R * np.eye(2)
    Vx, Vxx = 2 * Q * err[-1], Qxx_cost.copy()
    K, d = np.zeros((H, 2, 6)), np.zeros((H, 2))
    for k in reversed(range(H)):
        a, b = A[k], B[k]
        Vxx_a, Vxx_b = Vxx @ a, Vxx @ b
        Qx, Qu = a.T @ Vx, 2 * R * (U[k] - hover) + b.T @ Vx
        Qxx, Qux, Quu = a.T @ Vxx_a, b.T @ Vxx_a, Ruu + b.T @ Vxx_b
        d[k], free = box_qp(Quu, Qu, lo - U[k], hi - U[k])
        if free.all():  # feedback only on thrusts not held at a bound
            K[k] = -np.linalg.solve(Quu, Qux)
        elif free.any():
            f = int(np.argmax(free))
            K[k, f] = -Qux[f] / Quu[f, f]
        KQuu = K[k].T @ Quu
        Vx = Qx + KQuu @ d[k] + K[k].T @ Qu + Qux.T @ d[k]
        Vxx = Qxx + KQuu @ K[k] + K[k].T @ Qux + Qux.T @ K[k]
        if k > 0:
            Vx, Vxx = Vx + 2 * Q * err[k - 1], Vxx + Qxx_cost
        Vxx = 0.5 * (Vxx + Vxx.T)
    return K, d


def plan(forward_pass, physics, x0, U, ref, ctx, hover, lo, hi, iters=2):
    """iLQR from the warm start U (H, 2): `iters` backward passes, each followed by the forward
    pass (the model's rollout under the new gains, cheapest step size kept).
    forward_pass(x0, X, U, K, d, ref, ctx) -> (X, U) as float32 tensors (ForwardPass, or its
    compiled version). Returns the new plan U (H, 2)."""
    import torch
    H = len(U)
    zeros = (torch.zeros(H, 2, 6), torch.zeros(H, 2))
    X = forward_pass(x0, torch.zeros(H + 1, 6), U, *zeros, torch.zeros(H, 6), ctx)[0]  # rollout of U
    r, lo, hi = ref.double().numpy(), np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    for _ in range(iters):
        K, d = backward_pass(X.double().numpy(), U.double().numpy(), r, physics, hover, lo, hi)
        X, U = forward_pass(x0, X, U, torch.from_numpy(K).float(), torch.from_numpy(d).float(), ref, ctx)
    return U


def forward_pass_module(model, horizon, hover, uses_context):
    """iLQR's forward pass for every step size at once as one torch module: x0, plan (X, U),
    gains (K, d), ref, ctx -> the cheapest new plan. One graph for the whole horizon, so it can
    be compiled (ONNX); lo and hi are inputs too."""
    import torch

    class ForwardPass(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.H, self.hover, self.uses_context = model, horizon, hover, uses_context
            self.register_buffer("q", torch.tensor(Q, dtype=torch.float32))
            self.register_buffer("alphas", torch.tensor(STEP_SIZES)[:, None])

        def forward(self, x0, X, U, K, d, ref, ctx, lo, hi):
            n = self.alphas.shape[0]
            x = x0.expand(n, 6)
            c = ctx.expand(n, ctx.shape[-1]) if self.uses_context else None
            cost, xs, us = torch.zeros(n), [x], []
            for k in range(self.H):
                u = U[k] + self.alphas * d[k] + (x - X[k]) @ K[k].T
                u = torch.maximum(torch.minimum(u, hi), lo)
                x = self.model(x, u, c)
                cost = cost + (self.q * (x - ref[k]) ** 2).sum(-1) + R * ((u - self.hover) ** 2).sum(-1)
                xs.append(x)
                us.append(u)
            cost = torch.where(torch.isnan(cost), torch.full_like(cost, 1e30), cost)
            best = torch.argmin(cost, dim=0, keepdim=True)
            return torch.stack(xs, 1).index_select(0, best)[0], torch.stack(us, 1).index_select(0, best)[0]

    return ForwardPass().eval()
