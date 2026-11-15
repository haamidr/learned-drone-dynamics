"""Simple stabilizing controller used to fly realistic trajectories (for data and evaluation)."""
import numpy as np

from src.simulator import DT, HOVER, step

THRUST_LOW, THRUST_HIGH = 0.5 * HOVER, 1.5 * HOVER


def hover_controller(x, rng, noise=0.05):
    """PD controller that keeps the drone near level hover, plus Gaussian thrust noise.

    Without it, open-loop random thrusts tip the drone over within ~50 steps.
    """
    _, _, vx, vz, phi, omega = x
    phi_ref = np.clip(0.1 * vx, -0.3, 0.3)  # lean against horizontal drift
    total = 2 * HOVER - 0.5 * vz
    diff = -0.5 * (phi - phi_ref) - 0.25 * omega  # u_right - u_left
    u = np.array([total - diff, total + diff]) / 2 + rng.normal(0.0, noise, size=2)
    return np.clip(u, THRUST_LOW, THRUST_HIGH)


def fly(x0, horizon, rng, noise=0.05, dt=DT, **params):
    """Fly `horizon` steps under hover_controller. Returns states (H+1, 6) and thrusts (H, 2).

    Extra keyword arguments (e.g. wind=(wx, wz)) are passed to the simulator. The controller
    does not know about wind; it just reacts to the drift it causes.
    """
    states, thrusts = [np.asarray(x0, dtype=float)], []
    for _ in range(horizon):
        u = hover_controller(states[-1], rng, noise)
        thrusts.append(u)
        states.append(step(states[-1], u, dt=dt, **params))
    return np.array(states), np.array(thrusts)
