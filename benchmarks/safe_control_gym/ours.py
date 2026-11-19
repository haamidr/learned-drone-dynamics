"""This repo's dynamics models as a safe-control-gym controller: iLQR-MPC over the model.

Receding-horizon iLQR with thrust bounds (box-constrained, Tassa et al. 2014), warm-started
from the previous plan. The model predicts the plan (where the drone goes, in the forward pass
and the line search); the derivatives for the backward pass come from the physics prior along
that prediction. A learned model's own Jacobians are noisy even where its predictions are good
(on held-out episodes the hybrid predicts 0.4 s ahead 6-13x better than the prior, yet iLQR on
its Jacobians tracked worse than on the prior's), and the prior's are smooth and close enough. The cost is the benchmark's own MPC cost for this
task: Q = 5 on position, 0.1 on velocity, tilt and tilt rate (error to the reference) and
R = 0.1 on thrust away from hover. Horizon 20 steps (0.4 s), as the benchmark's MPC.

Models: a model folder (the adaptive hybrid trained by .train), or physics only: this repo's
prior (Euler steps of the rigid-body equations at the control rate) with the nominal
Crazyflie constants, which knows the same as the benchmark's MPC model but integrates cruder.
"""
from pathlib import Path

import numpy as np
import torch
from safe_control_gym.controllers.base_controller import BaseController

from benchmarks.safe_control_gym.common import NOMINAL_MASS, physics_of, thrusts_from_ours, to_ours
from src.drift import load_dir
from src.model import PhysicsDynamics

Q = torch.tensor([5.0, 5.0, 0.1, 0.1, 0.1, 0.1], dtype=torch.float64)  # ours: px, pz, vx, vz, phi, omega
R = 0.1
STEP_SIZES = torch.tensor([1.0, 0.5, 0.25, 0.1, 0.0])  # line search, one batched rollout


def box_qp(H, g, lo, hi, iters=10):
    """min 0.5 d'Hd + g'd subject to lo <= d <= hi (projected Newton, for a handful of variables).
    Returns d and the mask of variables not held at a bound."""
    d = torch.clamp(-torch.linalg.solve(H, g), lo, hi)
    free = torch.ones_like(g, dtype=torch.bool)
    for _ in range(iters):
        grad = g + H @ d
        free = ~(((d <= lo + 1e-12) & (grad > 0)) | ((d >= hi - 1e-12) & (grad < 0)))
        if not free.any():
            break
        f = free.nonzero()[:, 0]
        new = d.clone()
        new[f] = -torch.linalg.solve(H[f][:, f], g[f] + H[f][:, ~free] @ d[~free])
        new = torch.clamp(new, lo, hi)
        if torch.allclose(new, d, atol=1e-10):
            break
        d = new
    return d, free


class LearnedMPC(BaseController):
    def __init__(self, env_func, model_dir=None, horizon=20, iters=2, **kwargs):
        super().__init__(env_func, **kwargs)
        self.ref_env = env_func()
        self.ref = torch.tensor(to_ours(self.ref_env.X_GOAL), dtype=torch.float32)
        self.lo, self.hi = (torch.tensor(b[::-1].copy()) for b in self.ref_env.physical_action_bounds)
        # the nominal drone, never the condition's mass (the env passed in carries it)
        nominal = {**physics_of(self.ref_env), "mass": NOMINAL_MASS}
        self.hover = nominal["mass"] * nominal["g"] / 2
        self.prior = PhysicsDynamics(physics=nominal)
        self.model = self.prior if model_dir is None else load_dir(Path(model_dir))[0]
        self.model.eval().requires_grad_(False)
        self.K = getattr(self.model, "history_len", 0)
        self.H, self.iters = horizon, iters
        self.reset()

    def reset(self):
        self.t, self.S, self.A = 0, [], []
        self.plan = torch.full((self.H, 2), self.hover)

    def reset_before_run(self, obs=None, info=None, env=None):
        self.reset()

    def close(self):
        self.ref_env.close()

    @torch.no_grad()
    def context(self):
        """The model's estimate of the conditions (mass, force) from the last K steps."""
        if not self.K:
            return None
        if len(self.A) < self.K:
            return self.model.default_context[None]
        hs = torch.tensor(np.array(self.S[-self.K - 1:]), dtype=torch.float32)[None]
        ha = torch.tensor(np.array(self.A[-self.K:]), dtype=torch.float32)[None]
        return self.model.make_context(hs, ha)

    def select_action(self, obs, info=None):
        s = to_ours(obs)
        self.S.append(s)
        ref = self.ref[torch.clamp(torch.arange(self.t + 1, self.t + 1 + self.H), max=len(self.ref) - 1)]
        U = self.ilqr(torch.tensor(s, dtype=torch.float32), ref, self.context())
        self.plan = torch.cat([U[1:], U[-1:]])  # warm start for the next step
        u = U[0].numpy().astype(np.float64)
        self.A.append(u)
        self.t += 1
        return thrusts_from_ours(u)

    def step(self, x, u, ctx):
        return self.model(x, u, None if ctx is None else ctx.expand(len(x), -1))

    def ilqr(self, x0, ref, ctx):
        H, U = self.H, self.plan.clone()
        X = self.rollout(x0, U[None], ctx)[0]
        for _ in range(self.iters):
            # linearise along the model's predicted plan, with the prior's derivatives
            A, B = torch.autograd.functional.jacobian(
                lambda x, u: self.prior(x, u).sum(0), (X[:-1].clone(), U.clone()))
            A, B = A.permute(1, 0, 2).double(), B.permute(1, 0, 2).double()
            err = (X[1:] - ref).double()
            # backward pass
            Vx, Vxx = 2 * Q * err[-1], torch.diag(2 * Q)
            K, d = torch.zeros(H, 2, 6, dtype=torch.float64), torch.zeros(H, 2, dtype=torch.float64)
            for k in reversed(range(H)):
                a, b = A[k], B[k]
                Qx, Qu = a.T @ Vx, 2 * R * (U[k].double() - self.hover) + b.T @ Vx
                Qxx, Qux = a.T @ Vxx @ a, b.T @ Vxx @ a
                Quu = 2 * R * torch.eye(2, dtype=torch.float64) + b.T @ Vxx @ b
                d[k], free = box_qp(Quu, Qu, (self.lo - U[k]).double(), (self.hi - U[k]).double())
                if free.any():  # feedback only on thrusts not held at a bound
                    f = free.nonzero()[:, 0]
                    K[k][f] = -torch.linalg.solve(Quu[f][:, f], Qux[f])
                Vx = Qx + K[k].T @ Quu @ d[k] + K[k].T @ Qu + Qux.T @ d[k]
                Vxx = Qxx + K[k].T @ Quu @ K[k] + K[k].T @ Qux + Qux.T @ K[k]
                if k > 0:
                    Vx, Vxx = Vx + 2 * Q * err[k - 1], Vxx + torch.diag(2 * Q)
                Vxx = 0.5 * (Vxx + Vxx.T)
            # forward pass for several step sizes at once, keep the cheapest
            X, U = self.forward_pass(x0, X, U, K.float(), d.float(), ref, ctx)
        return U

    @torch.no_grad()
    def forward_pass(self, x0, X, U, K, d, ref, ctx):
        n = len(STEP_SIZES)
        x, cost, xs, us = x0.expand(n, 6), torch.zeros(n), [x0.expand(n, 6)], []
        for k in range(self.H):
            u = U[k] + STEP_SIZES[:, None] * d[k] + (x - X[k]) @ K[k].T
            u = torch.maximum(torch.minimum(u, self.hi), self.lo)
            x = self.step(x, u, ctx)
            cost = cost + (Q.float() * (x - ref[k]) ** 2).sum(-1) + R * ((u - self.hover) ** 2).sum(-1)
            xs.append(x)
            us.append(u)
        best = int(torch.nan_to_num(cost, nan=float("inf")).argmin())
        return torch.stack(xs, 1)[best], torch.stack(us, 1)[best]

    @torch.no_grad()
    def rollout(self, x0, U, ctx):
        x, xs = x0.expand(len(U), 6), [x0.expand(len(U), 6)]
        for k in range(U.shape[1]):
            x = self.step(x, U[:, k], ctx)
            xs.append(x)
        return torch.stack(xs, 1)
