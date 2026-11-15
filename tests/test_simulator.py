import numpy as np

from src.simulator import step

MASS, G = 0.5, 9.81


def test_hover_stays_still():
    """With each motor giving half the weight and zero tilt, the drone should not move."""
    x0 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    u = np.array([MASS * G / 2, MASS * G / 2])
    x = x0.copy()
    for _ in range(100):
        x = step(x, u)
    np.testing.assert_allclose(x, x0, atol=1e-9)


def test_free_fall():
    """With zero thrust, vertical velocity after 1 s should be -g."""
    x = np.zeros(6)
    for _ in range(20):  # 20 steps * 0.05 s = 1 s
        x = step(x, np.zeros(2))
    np.testing.assert_allclose(x[3], -G, rtol=1e-9)
