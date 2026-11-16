import numpy as np

# physical parameters: the single source of truth for every other module
MASS = 0.5      # kg
INERTIA = 0.005 # kg m^2
ARM = 0.1       # m, motor distance from center
G = 9.81        # m/s^2
DT = 0.05       # s, simulation time step
HOVER = MASS * G / 2  # thrust per motor that balances gravity

STATE_NAMES = ["px", "pz", "vx", "vz", "phi", "omega"]

# sensor noise std on observed [px, pz, vx, vz, phi, omega] (drift stream, live traffic,
# and optionally training data)
SENSOR_NOISE = np.array([0.005, 0.005, 0.01, 0.01, 0.002, 0.01])


def dynamics(x, u, mass=MASS, inertia=INERTIA, arm=ARM, wind=(0.0, 0.0), g=G):
    # state x = [px, pz, vx, vz, phi, omega], input u = [thrust_left, thrust_right]
    _, _, vx, vz, phi, omega = x
    total = u[0] + u[1]
    ax = (-total * np.sin(phi) + wind[0]) / mass
    az = (total * np.cos(phi) + wind[1]) / mass - g
    alpha = (u[1] - u[0]) * arm / inertia
    return np.array([vx, vz, ax, az, omega, alpha])


def step(x, u, dt=DT, **params):
    # one RK4 step
    k1 = dynamics(x, u, **params)
    k2 = dynamics(x + dt / 2 * k1, u, **params)
    k3 = dynamics(x + dt / 2 * k2, u, **params)
    k4 = dynamics(x + dt * k3, u, **params)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
