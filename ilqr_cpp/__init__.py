"""Box-constrained iLQR over the learned dynamics models, in C++ (Eigen, pybind11).

    cd ilqr_cpp && python setup.py build_ext --inplace      # C++17 compiler, Eigen 3, pybind11

Built in place, so `import ilqr_cpp` works from the repo root (where this folder would shadow
an installed copy anyway).

A port of src/ilqr.py (the reference, and what the tests compare against): the whole control
step of benchmarks/safe_control_gym/ours.py, the model's network and context encoder included.

    dyn = dynamics_from_torch(model)                         # src.model: physics, MLP or history model
    planner = Planner(dyn, physics(prior_constants), horizon=20, iters=2, hover=h, lo=lo, hi=hi)
    U = planner.plan(x0, U_warm, ref, dyn.context(hist_states, hist_thrusts))
"""
import numpy as np

from ._ilqr import (MLP, Dynamics, Dynamics3D, Physics, Physics3D, Planner, Planner3D, box_qp, box_qp_3d, physics,
                    physics3d, physics_step, physics_step_3d, prior_jacobian, prior_jacobian_3d)

__all__ = ["MLP", "Dynamics", "Dynamics3D", "Physics", "Physics3D", "Planner", "Planner3D", "box_qp", "box_qp_3d",
           "physics", "physics3d", "physics_step", "physics_step_3d", "prior_jacobian", "prior_jacobian_3d",
           "dynamics_from_torch", "planner_for"]

# per system: the C++ classes and the physics-constants converter
_CLASSES = {"planar": (Dynamics, Planner, physics), "quadrotor3d": (Dynamics3D, Planner3D, physics3d)}


def _f32(t):
    return np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)


def _mlp(seq):
    """torch.nn.Sequential of Linear and Tanh -> MLP."""
    import torch
    layers = [m for m in seq if isinstance(m, torch.nn.Linear)]
    others = [m for m in seq if not isinstance(m, (torch.nn.Linear, torch.nn.Tanh))]
    if others or len(layers) * 2 - 1 != len(seq):
        raise ValueError("only Linear/Tanh/Linear... networks are supported")
    return MLP([_f32(m.weight) for m in layers], [_f32(m.bias) for m in layers])


def dynamics_from_torch(model):
    """A src.model dynamics model as a C++ Dynamics (planar) or Dynamics3D: PhysicsDynamics,
    DynamicsMLP or HistoryDynamics (with or without the physics prior). Ensembles are not supported."""
    from src.model import DynamicsMLP, HistoryDynamics, PhysicsDynamics
    Dyn, _, phys = _CLASSES[model.system.name]
    if isinstance(model, PhysicsDynamics):
        return Dyn(phys(model.physics))
    hist = model if isinstance(model, HistoryDynamics) else None
    mlp = model.dyn if hist is not None else model
    if not isinstance(mlp, DynamicsMLP):
        raise TypeError(f"unsupported model type {type(model).__name__}")
    if mlp.context_dim and hist is None:
        raise ValueError("wind-input models (context given, not inferred) are not supported")
    out = mlp.res_norm if mlp.physics_prior else mlp.out_norm
    dyn = Dyn(phys(mlp.physics), _mlp(mlp.net), _f32(mlp.in_norm.mean), _f32(mlp.in_norm.std),
                   out.mean.double().numpy(), out.std.double().numpy(), mlp.physics_prior, mlp.context_dim)
    if hist is not None:
        dyn.set_history(hist.history_len, hist.residual_history, _mlp(hist.encoder), _f32(hist.hist_norm.mean),
                        _f32(hist.hist_norm.std), _f32(hist.default_context))
    return dyn


def planner_for(model, prior_physics, horizon, iters, hover, lo, hi):
    """A C++ planner (2D or 3D, by the model's system) over `model`, linearised with the physics
    prior with constants `prior_physics`. Returns (dynamics, planner)."""
    _, Pl, phys = _CLASSES[model.system.name]
    dyn = dynamics_from_torch(model)
    return dyn, Pl(dyn, phys(prior_physics), horizon, iters, hover, np.asarray(lo, np.float64),
                   np.asarray(hi, np.float64))
