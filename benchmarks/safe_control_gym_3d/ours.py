"""This repo's dynamics models as a controller for the 3D task: iLQR-MPC over the model, in C++.

The 3D counterpart of benchmarks/safe_control_gym/ours.py, with the same planner (ilqr_cpp,
Planner3D): receding-horizon iLQR with thrust bounds, warm-started from the previous plan; the
model predicts the plan, the nominal physics prior supplies the derivatives (by automatic
differentiation), each step's 4-thrust QP is solved by projected Newton. The cost is the
benchmark's 3D MPC cost (Q = 5 on position, 0.1 on the rest; R = 0.1 on thrust away from
hover), horizon 20 steps (0.4 s), as its MPC.

Models: a model folder (the adaptive hybrid trained by .train), or physics only: the 3D prior
(Euler steps of the rigid-body equations at the control rate) with the nominal constants: what
the benchmark's MPC knows, integrated cruder.
"""
import time
from pathlib import Path

import numpy as np
from safe_control_gym.controllers.base_controller import BaseController

from benchmarks.safe_control_gym.common import NOMINAL_MASS
from benchmarks.safe_control_gym_3d.common import physics_of, to_ours
from src.drift import load_dir
from src.model import PhysicsDynamics


class LearnedMPC3D(BaseController):
    def __init__(self, env_func, model_dir=None, horizon=20, iters=2, **kwargs):
        import ilqr_cpp
        super().__init__(env_func, **kwargs)
        ref_env = env_func()
        self.ref = to_ours(ref_env.X_GOAL)
        lo, hi = ref_env.physical_action_bounds
        nominal = {**physics_of(ref_env), "mass": NOMINAL_MASS}  # never the condition's mass
        ref_env.close()
        self.hover = nominal["mass"] * nominal["g"] / 4
        prior = PhysicsDynamics(physics=nominal, system="quadrotor3d")
        self.model = prior if model_dir is None else load_dir(Path(model_dir))[0]
        if self.model.system.name != "quadrotor3d":
            raise ValueError(f"{model_dir} is not a 3D model")
        self.K, self.H = getattr(self.model, "history_len", 0), horizon
        self.dyn, self.planner = ilqr_cpp.planner_for(self.model, prior.physics, horizon, iters, self.hover, lo, hi)
        self.plan_times = []  # seconds per select_action, for the real-time check
        self.reset()

    def reset(self):
        self.t, self.S, self.A = 0, [], []
        self.plan = np.full((self.H, 4), self.hover)

    def reset_before_run(self, obs=None, info=None, env=None):
        self.reset()

    def close(self):
        pass

    def context(self):
        if not self.K:
            return np.zeros(0, np.float32)
        if len(self.A) < self.K:
            return np.asarray(self.dyn.default_context, np.float32)
        hs = np.array(self.S[-self.K - 1:])
        hs[:, 8] = np.unwrap(hs[:, 8])  # yaw continuous over the history, as in training
        return self.dyn.context(hs, np.array(self.A[-self.K:]))

    def select_action(self, obs, info=None):
        t0 = time.perf_counter()
        s = to_ours(obs)
        self.S.append(s)
        idx = np.minimum(np.arange(self.t + 1, self.t + 1 + self.H), len(self.ref) - 1)
        U = self.planner.plan(s, self.plan, self.ref[idx], self.context())
        self.plan = np.concatenate([U[1:], U[-1:]])  # warm start for the next step
        u = U[0].copy()
        self.A.append(u)
        self.t += 1
        self.plan_times.append(time.perf_counter() - t0)
        return u
