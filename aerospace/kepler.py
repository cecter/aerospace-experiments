"""How much does a numerical orbit rotate in an inverse-square field?

Units are chosen so mu = a = 1. A Newtonian reference orbit closes at t = 2*pi.
"""

from math import hypot, pi, sqrt
from typing import Literal

import numpy as np


def acceleration(x: float, y: float) -> tuple[float, float]:
    scale = -((x * x + y * y) ** (-1.5))
    return x * scale, y * scale


def verlet_step(state, h):
    """Kick, drift, kick with positions and velocities at the same time."""
    x, y, vx, vy = state
    ax, ay = acceleration(x, y)
    vx += h * ax / 2
    vy += h * ay / 2
    x += h * vx
    y += h * vy
    ax, ay = acceleration(x, y)
    return x, y, vx + h * ax / 2, vy + h * ay / 2


def rk4_step(state, h):
    """Classical RK4 specialized to planar, position-dependent acceleration."""
    x, y, vx, vy = state
    ax, ay = acceleration(x, y)
    bx, by = acceleration(x + h * vx / 2, y + h * vy / 2)
    cx, cy = acceleration(x + h * vx / 2 + h * h * ax / 4, y + h * vy / 2 + h * h * ay / 4)
    dx, dy = acceleration(x + h * vx + h * h * bx / 2, y + h * vy + h * h * by / 2)
    return (
        x + h * vx + h * h * (ax + bx + cx) / 6,
        y + h * vy + h * h * (ay + by + cy) / 6,
        vx + h * (ax + 2 * bx + 2 * cx + dx) / 6,
        vy + h * (ay + 2 * by + 2 * cy + dy) / 6,
    )


def orbit(
    method: Literal["rk4", "verlet"],
    *,
    eccentricity: float = 0.5,
    steps: int = 128,
    periods: int = 1,
) -> np.ndarray:
    """Return rows [x, y, vx, vy] including both endpoints. Steps are per period."""
    if not 0 <= eccentricity < 1:
        raise ValueError("Choose 0 <= eccentricity < 1.")
    if steps < 1 or periods < 1:
        raise ValueError("Step count and period count must be positive.")
    if method not in {"rk4", "verlet"}:
        raise ValueError("Choose 'rk4' or 'verlet'.")
    step = rk4_step if method == "rk4" else verlet_step
    rp = 1 - eccentricity
    state = (rp, 0.0, 0.0, sqrt((1 + eccentricity) / rp))
    path = np.empty((steps * periods + 1, 4))
    path[0] = state
    h = 2 * pi / steps
    for i in range(1, len(path)):
        state = step(state, h)
        path[i] = state
    return path


def energy(path):
    x, y, vx, vy = path.T
    return (vx * vx + vy * vy) / 2 - 1 / np.hypot(x, y)


def apsidal_angle(path):
    """Orientation of the instantaneous eccentricity vector in radians."""
    x, y, vx, vy = path.T
    r = np.hypot(x, y)
    angular_momentum = x * vy - y * vx
    ex = vy * angular_momentum - x / r
    ey = -vx * angular_momentum - y / r
    if np.any(np.hypot(ex, ey) < 1e-12):
        raise ValueError("A circular orbit has no unique periapsis.")
    return np.unwrap(np.arctan2(ey, ex))


def closure_error(path):
    """Position error after a whole number of nominal periods, in units of a."""
    return hypot(*(path[-1, :2] - path[0, :2]))
