"""This repo's dynamics models as a safe-control-gym controller: iLQR-MPC over the model.

Receding-horizon iLQR with thrust bounds (box-constrained, Tassa et al. 2014), warm-started
from the previous plan. The model predicts the plan (where the drone goes, in the forward pass
and the line search); the derivatives for the backward pass come from the physics prior along
that prediction. A learned model's own Jacobians are noisy even where its predictions are good
(on held-out episodes the hybrid predicts 0.4 s ahead 6-13x better than the prior, yet iLQR on
its Jacobians tracked worse than on the prior's), and the prior's are smooth and close enough.

Real time on one CPU thread (5.9 ms median per 20 ms control step with the hybrid): the
backward pass is NumPy with closed-form pieces (src.ilqr), and the model's forward pass over the
horizon, for all line-search step sizes at once, is compiled to one ONNX graph when the
controller starts (backend="torch" runs the same pass in PyTorch, 30-40 ms per step).

The cost is the benchmark's own MPC cost for this task: Q = 5 on position, 0.1 on velocity,
tilt and tilt rate (error to the reference) and R = 0.1 on thrust away from hover. Horizon 20
steps (0.4 s), as the benchmark's MPC.

Models: a model folder (the adaptive hybrid trained by .train), or physics only: this repo's
prior (Euler steps of the rigid-body equations at the control rate) with the nominal
Crazyflie constants, which knows the same as the benchmark's MPC model but integrates cruder.
"""
import time
from pathlib import Path

import numpy as np
import torch
from safe_control_gym.controllers.base_controller import BaseController

from benchmarks.safe_control_gym.common import NOMINAL_MASS, physics_of, thrusts_from_ours, to_ours
from src.drift import load_dir
from src.ilqr import box_qp, prior_jacobians
from src.model import PhysicsDynamics

Q = torch.tensor([5.0, 5.0, 0.1, 0.1, 0.1, 0.1], dtype=torch.float64)  # ours: px, pz, vx, vz, phi, omega
R = 0.1
STEP_SIZES = torch.tensor([1.0, 0.5, 0.25, 0.1, 0.0])  # line search, one batched rollout


class ForwardPass(torch.nn.Module):
    """iLQR's forward pass for every line-search step size at once: x0, plan (X, U), gains (K, d)
    -> the cheapest new plan. One graph for the whole horizon, so it can be compiled (ONNX)."""

    def __init__(self, model, horizon, hover, uses_context):
        super().__init__()
        self.model, self.H, self.hover, self.uses_context = model, horizon, hover, uses_context
        self.register_buffer("q", Q.float())
        self.register_buffer("alphas", STEP_SIZES[:, None].clone())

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


class LearnedMPC(BaseController):
    def __init__(self, env_func, model_dir=None, horizon=20, iters=2, backend="onnx", **kwargs):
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
        self.ctx_dim = max(getattr(self.model, "context_dim", 0), 1)
        self.fp = ForwardPass(self.model, horizon, self.hover, self.K > 0).eval()
        self.session = self.compile() if backend == "onnx" else None
        self.plan_times = []  # seconds per select_action, for the real-time check
        self.reset()

    def compile(self):
        """Export the forward pass to ONNX and load it in onnxruntime (single thread)."""
        import tempfile
        import warnings

        import onnxruntime as ort
        H = self.H
        args = (torch.zeros(6), torch.zeros(H + 1, 6), torch.full((H, 2), self.hover), torch.zeros(H, 2, 6),
                torch.zeros(H, 2), torch.zeros(H, 6), torch.zeros(1, self.ctx_dim), self.lo, self.hi)
        self.inputs = ["x0", "X", "U", "K", "d", "ref", "ctx", "lo", "hi"]
        path = Path(tempfile.mkdtemp()) / "forward_pass.onnx"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(self.fp, args, str(path), input_names=self.inputs, output_names=["X_new", "U_new"],
                              opset_version=17, dynamo=False)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.graph_inputs = {i.name for i in session.get_inputs()}  # unused ones (ctx) are dropped
        return session

    def reset(self):
        self.t, self.S, self.A = 0, [], []  # plan_times persists over episodes (timing stats)
        self.plan = torch.full((self.H, 2), self.hover)

    def reset_before_run(self, obs=None, info=None, env=None):
        self.reset()

    def close(self):
        self.ref_env.close()
        self.session = None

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
        t0 = time.perf_counter()
        u = self.plan_step(obs)
        self.plan_times.append(time.perf_counter() - t0)
        return u

    @torch.inference_mode()
    def plan_step(self, obs):
        s = to_ours(obs)
        self.S.append(s)
        ref = self.ref[torch.clamp(torch.arange(self.t + 1, self.t + 1 + self.H), max=len(self.ref) - 1)]
        U = self.ilqr(torch.tensor(s, dtype=torch.float32), ref, self.context())
        self.plan = torch.cat([U[1:], U[-1:]])  # warm start for the next step
        u = U[0].numpy().astype(np.float64)
        self.A.append(u)
        self.t += 1
        return thrusts_from_ours(u)

    def ilqr(self, x0, ref, ctx):
        H, U = self.H, self.plan.clone()
        X = self.rollout(x0, U, ctx)
        q, lo, hi = Q.numpy(), self.lo.double().numpy(), self.hi.double().numpy()
        r = ref.double().numpy()
        Qxx_cost, Ruu = np.diag(2 * q), 2 * R * np.eye(2)
        for _ in range(self.iters):
            # linearise along the model's predicted plan, with the prior's derivatives
            Xn, Un = X.double().numpy(), U.double().numpy()
            A, B = prior_jacobians(Xn[:-1], Un, self.prior.physics)
            err = Xn[1:] - r
            # backward pass
            Vx, Vxx = 2 * q * err[-1], Qxx_cost.copy()
            K, d = np.zeros((H, 2, 6)), np.zeros((H, 2))
            for k in reversed(range(H)):
                a, b = A[k], B[k]
                Vxx_a, Vxx_b = Vxx @ a, Vxx @ b
                Qx, Qu = a.T @ Vx, 2 * R * (Un[k] - self.hover) + b.T @ Vx
                Qxx, Qux, Quu = a.T @ Vxx_a, b.T @ Vxx_a, Ruu + b.T @ Vxx_b
                d[k], free = box_qp(Quu, Qu, lo - Un[k], hi - Un[k])
                if free.all():  # feedback only on thrusts not held at a bound
                    K[k] = -np.linalg.solve(Quu, Qux)
                elif free.any():
                    f = int(np.argmax(free))
                    K[k, f] = -Qux[f] / Quu[f, f]
                KQuu = K[k].T @ Quu
                Vx = Qx + KQuu @ d[k] + K[k].T @ Qu + Qux.T @ d[k]
                Vxx = Qxx + KQuu @ K[k] + K[k].T @ Qux + Qux.T @ K[k]
                if k > 0:
                    Vx, Vxx = Vx + 2 * q * err[k - 1], Vxx + Qxx_cost
                Vxx = 0.5 * (Vxx + Vxx.T)
            # forward pass for several step sizes at once, keep the cheapest
            X, U = self.forward_pass(x0, X, U, torch.from_numpy(K).float(), torch.from_numpy(d).float(), ref, ctx)
        return U

    def forward_pass(self, x0, X, U, K, d, ref, ctx):
        ctx = torch.zeros(1, self.ctx_dim) if ctx is None else ctx
        args = (x0, X, U, K, d, ref, ctx, self.lo, self.hi)
        if self.session is None:
            return self.fp(*args)
        out = self.session.run(None, {n: a.detach().float().numpy() for n, a in zip(self.inputs, args)
                                      if n in self.graph_inputs})
        return torch.from_numpy(out[0]), torch.from_numpy(out[1])

    def rollout(self, x0, U, ctx):
        """The plan U as the model predicts it (a forward pass with no feedback)."""
        H = self.H
        return self.forward_pass(x0, torch.zeros(H + 1, 6), U, torch.zeros(H, 2, 6), torch.zeros(H, 2), torch.zeros(H, 6), ctx)[0]
