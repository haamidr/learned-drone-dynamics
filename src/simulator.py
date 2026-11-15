import numpy as np

def dynamics(x, u, mass=0.5, inertia=0.005, arm=0.1, wind=(0.0, 0.0), g=9.81):
    # state x = [px, pz, vx, vz, phi, omega], input u = [thrust_left, thrust_right]
    _, _, vx, vz, phi, omega = x
    total = u[0] + u[1]
    ax = (-total * np.sin(phi) + wind[0]) / mass
    az = (total * np.cos(phi) + wind[1]) / mass - g
    alpha = (u[1] - u[0]) * arm / inertia
    return np.array([vx, vz, ax, az, omega, alpha])

def step(x, u, dt=0.05, **params):
    # one RK4 step
    k1 = dynamics(x, u, **params)
    k2 = dynamics(x + dt / 2 * k1, u, **params)
    k3 = dynamics(x + dt / 2 * k2, u, **params)
    k4 = dynamics(x + dt * k3, u, **params)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)