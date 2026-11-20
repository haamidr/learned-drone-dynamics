"""The 3D benchmark task, its variations, and conversions between its conventions and ours.

Task: safe-control-gym's official 3D quadrotor tracking config (examples/mpc/config_overrides/
quadrotor_3D/quadrotor_3D_track.yaml): a 0.75 m figure-8 tilted out of the x-z plane (projected
onto the plane with normal [0, 1, 1]), 6 s, control at 50 Hz, PyBullet at 1000 Hz, random
initial states in all three axes and attitudes. The drone is a Crazyflie (27 g), four rotors.

Conventions. The benchmark's state is [x, x_dot, y, y_dot, z, z_dot, phi, theta, psi, p, q, r];
ours (src.model, system "quadrotor3d") puts the positions first: [px, py, pz, vx, vy, vz, phi,
theta, psi, p, q, r]. The thrusts [f1, f2, f3, f4] are the same in both.
"""
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from benchmarks.safe_control_gym.common import EXAMPLES, NOMINAL_MASS

TRACK = EXAMPLES / "mpc/config_overrides/quadrotor_3D/quadrotor_3D_track.yaml"
WEIGHT = NOMINAL_MASS * 9.8  # 0.265 N

# (label, side force [fx, fy] in N, mass in kg or None for nominal, inside our training range).
# Training covered mass 0.022-0.032 kg and horizontal forces up to 0.06 N in any direction.
CONDITIONS = [
    ("nominal", (0.0, 0.0), None, True),
    ("wind 0.05 N, x", (0.05, 0.0), None, True),
    ("wind 0.05 N, y", (0.0, 0.05), None, True),
    ("mass +15%", (0.0, 0.0), 0.031, True),
    ("mass +15%, wind 0.03 N, x", (0.03, 0.0), 0.031, True),
    ("wind 0.08 N, x", (0.08, 0.0), None, False),
]

TO_OURS = [0, 2, 4, 1, 3, 5, 6, 7, 8, 9, 10, 11]  # benchmark index of each of our states


def task_config(force=(0.0, 0.0), mass=None, seed=1337, task_info=None, base=TRACK):
    """The official 3D tracking task config, with a constant horizontal force and/or another mass."""
    cfg = yaml.safe_load(Path(base).read_text())["task_config"]
    cfg["seed"] = seed
    if any(force):
        # a constant external force from the first step: the benchmark's "step" disturbance
        cfg["disturbances"] = {"dynamics": [{"disturbance_func": "step",
                                              "magnitude": [float(force[0]), float(force[1]), 0.0],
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
    """Nominal constants for our 3D physics prior (src.model.physics_step_3d), from the benchmark."""
    return {"mass": float(env.MASS), "ixx": float(env.J[0, 0]), "iyy": float(env.J[1, 1]),
            "izz": float(env.J[2, 2]), "arm": float(env.L / np.sqrt(2)), "gamma": float(env.KM / env.KF),
            "dt": float(env.CTRL_TIMESTEP), "g": float(env.GRAVITY_ACC)}


def to_ours(x):
    return np.asarray(x, dtype=np.float64)[..., TO_OURS]
