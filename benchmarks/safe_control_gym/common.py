"""The benchmark task, its variations, and conversions between its conventions and ours.

Task: safe-control-gym's official 2D quadrotor tracking config (examples/mpc/config_overrides/
quadrotor_2D/quadrotor_2D_track.yaml): a 0.75 m figure-8 in the x-z plane, 6 s, control at
50 Hz, PyBullet at 1000 Hz, random initial states. The drone is a Crazyflie (27 g).

Conventions. The benchmark's state is [x, x_dot, z, z_dot, theta, theta_dot] with
x_ddot = +sin(theta) T / m and theta_ddot = l (T2 - T1) / (sqrt(2) Iyy); thrusts are [T1, T2].
Ours is [px, pz, vx, vz, phi, omega] with ax = -sin(phi) T / m and alpha = (u1 - u0) arm / I.
So phi = -theta, omega = -theta_dot, and our thrusts are [T2, T1], with arm = l / sqrt(2).
"""
import os
from functools import partial
from pathlib import Path

import numpy as np
import yaml

SCG = Path(os.environ.get("SCG_HOME", "/opt/safe-control-gym"))
EXAMPLES = SCG / "examples"
TRACK = EXAMPLES / "mpc/config_overrides/quadrotor_2D/quadrotor_2D_track.yaml"

NOMINAL_MASS = 0.027          # kg, the benchmark's Crazyflie
WEIGHT = NOMINAL_MASS * 9.8   # 0.265 N

# (label, side force fx in N, mass in kg or None for nominal, inside our training range).
# Forces in proportion to weight, as in this repo's own tests: 0.05 N = 19% of the weight
# (like 1 N on our 0.5 kg drone). Training covered mass 0.022-0.032 kg (the benchmark's own
# randomization range) and |fx| <= 0.06 N.
CONDITIONS = [
    ("nominal", 0.0, None, True),
    ("wind 0.05 N", 0.05, None, True),
    ("mass +15%", 0.0, 0.031, True),
    ("mass +15%, wind 0.03 N", 0.03, 0.031, True),
    ("wind 0.08 N", 0.08, None, False),
]


def task_config(fx=0.0, mass=None, seed=1337, task_info=None, base=TRACK):
    """The official tracking task config, with a constant side force and/or another mass."""
    cfg = yaml.safe_load(Path(base).read_text())["task_config"]
    cfg["seed"] = seed
    if fx:
        # a constant external force from the first step: the benchmark's "step" disturbance
        cfg["disturbances"] = {"dynamics": [{"disturbance_func": "step", "magnitude": [fx, 0.0],
                                              "step_offset": 0}]}
    if mass is not None:
        cfg["inertial_prop"] = {"M": mass}
    if task_info:
        cfg["task_info"] = {**cfg["task_info"], **task_info}
    return cfg


def env_func(**kw):
    from safe_control_gym.utils.registration import make
    return partial(make, "quadrotor", **task_config(**kw))


def physics_of(env):
    """Nominal constants for our physics prior (src.model.physics_step), from the benchmark."""
    return {"mass": float(env.MASS), "inertia": float(env.J[1, 1]),
            "arm": float(env.L / np.sqrt(2)), "dt": float(env.CTRL_TIMESTEP),
            "g": float(env.GRAVITY_ACC)}


def to_ours(x):
    x = np.asarray(x, dtype=np.float64)
    return np.stack([x[..., 0], x[..., 2], x[..., 1], x[..., 3], -x[..., 4], -x[..., 5]], axis=-1)


def thrusts_to_ours(u):
    return np.asarray(u, dtype=np.float64)[..., ::-1].copy()


thrusts_from_ours = thrusts_to_ours  # swapping twice is the identity
