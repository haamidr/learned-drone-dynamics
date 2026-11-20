"""The iLQR planner of benchmarks/safe_control_gym/ours.py, in Python (the reference for the
C++ version in ilqr_cpp/).

- box_qp: the per-step thrust update under thrust bounds (box-constrained iLQR, Tassa et al. 2014)
- prior_jacobians: derivatives of the planar physics prior (src.model.physics_step) in closed form;
  prior_jacobians_3d: of the 3D one (autograd)
- box_qp_newton: the same QP for any number of thrusts (projected Newton), for the 3D quadrotor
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


def prior_jacobians_3d(X, U, p):
    """d x_k+1 / d x_k and d x_k+1 / d u_k of src.model.physics_step_3d (autograd: the reference
    for the C++ planner's automatic differentiation). X (H, 12), U (H, 4)."""
    import torch

    from src.model import physics_step_3d
    f = lambda x, u: physics_step_3d(x, u, p)
    A, B = torch.vmap(torch.func.jacrev(f, argnums=(0, 1)))(torch.as_tensor(X, dtype=torch.float64),
                                                            torch.as_tensor(U, dtype=torch.float64))
    return A.numpy(), B.numpy()


def box_qp_newton(H, g, lo, hi, iters=50):
    """min 0.5 d'Hd + g'd subject to lo <= d <= hi, any size: projected Newton (Tassa et al.
    2014, boxQP), from d = 0 clipped into the box. Each iteration takes a Newton step on the
    variables not held at a bound (clamped: at a bound with the gradient pushing outwards), then
    an Armijo line search along the projected path. Returns d and the mask of free variables."""
    n = len(g)
    f = lambda x: 0.5 * x @ H @ x + g @ x
    x = np.clip(np.zeros(n), lo, hi)
    for _ in range(iters):
        grad = g + H @ x
        clamped = ((x <= lo) & (grad > 0)) | ((x >= hi) & (grad < 0))
        free = ~clamped
        if not free.any():
            break
        step = np.zeros(n)
        step[free] = -np.linalg.solve(H[np.ix_(free, free)], grad[free])
        if np.abs(step).max() < 1e-12:
            break
        val, alpha = f(x), 1.0
        while True:  # projected Armijo line search
            xn = np.clip(x + alpha * step, lo, hi)
            if f(xn) - val <= 0.1 * grad @ (xn - x) or alpha < 1e-6:
                break
            alpha *= 0.5
        done = abs(val - f(xn)) <= 1e-14 * (1 + abs(val))
        x = xn
        if done:
            break
    grad = g + H @ x
    free = ~(((x <= lo) & (grad > 0)) | ((x >= hi) & (grad < 0)))
    return x, free


# The cost of the benchmark's MPC for each task: Q on the error to the reference (our state
# order), R on thrust away from hover.
#   planar: px, pz, vx, vz, phi, omega (quadrotor_2D_track)
#   quadrotor3d: px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r (quadrotor_3D_track)
COSTS = {"planar": np.array([5.0, 5.0, 0.1, 0.1, 0.1, 0.1]),
         "quadrotor3d": np.array([5.0, 5.0, 5.0] + [0.1] * 9)}
Q = COSTS["planar"]
R = 0.1
STEP_SIZES = (1.0, 0.5, 0.25, 0.1, 0.0)  # line search, all evaluated in one forward pass


def backward_pass(X, U, ref, physics, hover, lo, hi, system="planar"):
    """iLQR backward pass with thrust bounds, linearised with the prior's derivatives along the
    predicted plan X (H+1, nx), U (H, nu); ref (H, nx) is the reference for X[1:].
    Returns the gains K (H, nu, nx) and the open-loop steps d (H, nu)."""
    H, nu, nx = U.shape[0], U.shape[1], X.shape[1]
    q = COSTS[system]
    if system == "planar":
        A, B = prior_jacobians(X[:-1], U, physics)
        qp = box_qp
    else:
        A, B = prior_jacobians_3d(X[:-1], U, physics)
        qp = box_qp_newton
    err = X[1:] - ref
    Qxx_cost, Ruu = np.diag(2 * q), 2 * R * np.eye(nu)
    Vx, Vxx = 2 * q * err[-1], Qxx_cost.copy()
    K, d = np.zeros((H, nu, nx)), np.zeros((H, nu))
    for k in reversed(range(H)):
        a, b = A[k], B[k]
        Vxx_a, Vxx_b = Vxx @ a, Vxx @ b
        Qx, Qu = a.T @ Vx, 2 * R * (U[k] - hover) + b.T @ Vx
        Qxx, Qux, Quu = a.T @ Vxx_a, b.T @ Vxx_a, Ruu + b.T @ Vxx_b
        d[k], free = qp(Quu, Qu, lo - U[k], hi - U[k])
        if free.any():  # feedback only on thrusts not held at a bound
            K[k][free] = -np.linalg.solve(Quu[np.ix_(free, free)], Qux[free])
        KQuu = K[k].T @ Quu
        Vx = Qx + KQuu @ d[k] + K[k].T @ Qu + Qux.T @ d[k]
        Vxx = Qxx + KQuu @ K[k] + K[k].T @ Qux + Qux.T @ K[k]
        if k > 0:
            Vx, Vxx = Vx + 2 * q * err[k - 1], Vxx + Qxx_cost
        Vxx = 0.5 * (Vxx + Vxx.T)
    return K, d


def plan(forward_pass, physics, x0, U, ref, ctx, hover, lo, hi, iters=2, system="planar"):
    """iLQR from the warm start U (H, nu): `iters` backward passes, each followed by the forward
    pass (the model's rollout under the new gains, cheapest step size kept).
    forward_pass(x0, X, U, K, d, ref, ctx) -> (X, U) as float32 tensors (ForwardPass, or its
    compiled version). Returns the new plan U (H, nu)."""
    import torch
    (H, nu), nx = U.shape, ref.shape[1]
    zeros = (torch.zeros(H, nu, nx), torch.zeros(H, nu))
    X = forward_pass(x0, torch.zeros(H + 1, nx), U, *zeros, torch.zeros(H, nx), ctx)[0]  # rollout of U
    r, lo, hi = ref.double().numpy(), np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    for _ in range(iters):
        K, d = backward_pass(X.double().numpy(), U.double().numpy(), r, physics, hover, lo, hi, system)
        X, U = forward_pass(x0, X, U, torch.from_numpy(K).float(), torch.from_numpy(d).float(), ref, ctx)
    return U


def forward_pass_module(model, horizon, hover, uses_context, system="planar"):
    """iLQR's forward pass for every step size at once as one torch module: x0, plan (X, U),
    gains (K, d), ref, ctx -> the cheapest new plan. One graph for the whole horizon, so it can
    be compiled (ONNX); lo and hi are inputs too."""
    import torch
    q = COSTS[system]

    class ForwardPass(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.H, self.hover, self.uses_context = model, horizon, hover, uses_context
            self.register_buffer("q", torch.tensor(q, dtype=torch.float32))
            self.register_buffer("alphas", torch.tensor(STEP_SIZES)[:, None])

        def forward(self, x0, X, U, K, d, ref, ctx, lo, hi):
            n = self.alphas.shape[0]
            x = x0.expand(n, x0.shape[-1])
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
