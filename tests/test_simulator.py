import numpy as np

from src.controller import fly
from src.simulator import DT, G, HOVER, step


def test_hover_stays_still():
    """With each motor giving half the weight and zero tilt, the drone should not move."""
    x0 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    x = x0.copy()
    for _ in range(100):
        x = step(x, np.array([HOVER, HOVER]))
    np.testing.assert_allclose(x, x0, atol=1e-9)


def test_free_fall():
    """With zero thrust, vertical velocity after 1 s should be -g."""
    x = np.zeros(6)
    for _ in range(round(1.0 / DT)):
        x = step(x, np.zeros(2))
    np.testing.assert_allclose(x[3], -G, rtol=1e-9)


def test_controller_keeps_drone_level():
    """The hover controller should keep tilt small over 5 s despite thrust noise."""
    rng = np.random.default_rng(0)
    states, thrusts = fly([0, 5, 0.5, -0.5, 0.1, 0.1], horizon=100, rng=rng)
    assert states.shape == (101, 6) and thrusts.shape == (100, 2)
    assert np.abs(states[:, 4]).max() < 0.3


def test_wind_pushes_hovering_drone():
    """A horizontal wind force F on a level hovering drone gives acceleration F / m."""
    from src.simulator import MASS

    x = np.zeros(6)
    x = step(x, np.array([HOVER, HOVER]), wind=(0.5, 0.0))
    np.testing.assert_allclose(x[2], 0.5 / MASS * DT, rtol=1e-9)
    np.testing.assert_allclose(x[3], 0.0, atol=1e-12)
