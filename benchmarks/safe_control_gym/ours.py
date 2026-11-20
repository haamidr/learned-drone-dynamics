"""This repo's dynamics models as a safe-control-gym controller: iLQR-MPC over the model.

Receding-horizon iLQR with thrust bounds (box-constrained, Tassa et al. 2014), warm-started
from the previous plan. The model predicts the plan (where the drone goes, in the forward pass
and the line search); the derivatives for the backward pass come from the physics prior along
that prediction. A learned model's own Jacobians are noisy even where its predictions are good
(on held-out episodes the hybrid predicts 0.4 s ahead 6-13x better than the prior, yet iLQR on
its Jacobians tracked worse than on the prior's), and the prior's are smooth and close enough.

Backends, all the same algorithm (src.ilqr is the reference):
- "cpp" (default): the whole control step in C++ (ilqr_cpp: Eigen, pybind11), the model's
  network and context encoder included;
- "onnx": NumPy backward pass, the model's forward pass over the horizon for all line-search
  step sizes compiled to one ONNX graph (6.4-6.6 ms median per 20 ms step with the hybrid,
  against 0.82-0.87 ms for "cpp");
- "torch": the same in PyTorch (30-40 ms per step).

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
from src.ilqr import forward_pass_module, plan
from src.model import PhysicsDynamics


class LearnedMPC(BaseController):
    def __init__(self, env_func, model_dir=None, horizon=20, iters=2, backend="cpp", **kwargs):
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
        self.H, self.iters, self.backend = horizon, iters, backend
        self.ctx_dim = max(getattr(self.model, "context_dim", 0), 1)
        if backend == "cpp":
            import ilqr_cpp
            self.dyn = ilqr_cpp.dynamics_from_torch(self.model)
            self.cpp = ilqr_cpp.Planner(self.dyn, ilqr_cpp.physics(self.prior.physics), horizon, iters,
                                        self.hover, self.lo.double().numpy(), self.hi.double().numpy())
        else:
            self.fp = forward_pass_module(self.model, horizon, self.hover, self.K > 0)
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
        if self.backend == "cpp":
            return self.dyn.context(np.array(self.S[-self.K - 1:]), np.array(self.A[-self.K:]))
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
        ctx = self.context()
        if self.backend == "cpp":
            c = np.zeros(0, np.float32) if ctx is None else np.asarray(ctx, np.float32).reshape(-1)
            U = torch.from_numpy(self.cpp.plan(s, self.plan.double().numpy(), ref.double().numpy(), c))
        else:
            U = plan(self.forward_pass, self.prior.physics, torch.tensor(s, dtype=torch.float32), self.plan.clone(),
                     ref, ctx, self.hover, self.lo, self.hi, self.iters)
        self.plan = torch.cat([U[1:], U[-1:]]).float()  # warm start for the next step
        u = U[0].numpy().astype(np.float64)
        self.A.append(u)
        self.t += 1
        return thrusts_from_ours(u)

    def forward_pass(self, x0, X, U, K, d, ref, ctx):
        ctx = torch.zeros(1, self.ctx_dim) if ctx is None else ctx
        args = (x0, X, U, K, d, ref, ctx, self.lo, self.hi)
        if self.session is None:
            return self.fp(*args)
        out = self.session.run(None, {n: a.detach().float().numpy() for n, a in zip(self.inputs, args)
                                      if n in self.graph_inputs})
        return torch.from_numpy(out[0]), torch.from_numpy(out[1])
