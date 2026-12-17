"""A pressure pulse crossing a single duct-area step in a gas at rest.

Dimensionless units use c = rho = 1 and inlet area A_left = 1.
Pressure lives on nodes including the interface. Velocity lives on faces.
"""

from dataclasses import dataclass
from math import ceil, pi

import numpy as np


def pulse(offset):
    """Compact right-going pulse with unit peak and half width 0.3."""
    s = np.clip(offset / 0.3, -1, 1)
    return np.where(np.abs(s) < 1, np.cos(pi * s / 2) ** 4, 0.0)


def exact(x, t, ratio):
    """Traveling-wave solution before the outgoing fronts reach the end walls."""
    if not 0 <= t <= 2.7 or not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Require a positive finite area ratio and 0 <= t <= 2.7.")
    incident = pulse(x + 1 - t)
    reflected = (1 - ratio) / (1 + ratio) * pulse(x - 1 + t)
    transmitted = 2 / (1 + ratio) * incident
    return np.where(x < 0, incident + reflected, transmitted)


@dataclass
class DuctRun:
    x: np.ndarray
    t: np.ndarray
    pressure: np.ndarray
    energy: np.ndarray
    ratio: float

    def error(self):
        reference = exact(self.x, self.t[-1], self.ratio)
        return float(np.linalg.norm(self.pressure[-1] - reference) / np.linalg.norm(reference))


def simulate(
    *, cells: int = 400, ratio: float = 3.0, cfl: float = 0.8, end_time: float = 2.0
) -> DuctRun:
    """Staggered leapfrog with rigid walls. Round step count up for a common end time."""
    if cells < 32 or cells % 2:
        raise ValueError("Use an even number of cells >= 32 to align the junction.")
    if not 0 < cfl <= 1 or not 0 < end_time <= 2.7:
        raise ValueError("Require 0 < cfl <= 1 and 0 < end_time <= 2.7.")
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("The area ratio must be positive and finite.")
    dx = 4 / cells
    steps = ceil(end_time / (cfl * dx))
    dt = end_time / steps
    x = np.linspace(-2, 2, cells + 1)
    faces = (x[:-1] + x[1:]) / 2
    area = np.where(faces < 0, 1.0, ratio)
    volumes = dx / 2 * (np.r_[0, area] + np.r_[area, 0])
    pressure = np.empty((steps + 1, cells + 1))
    pressure[0] = pulse(x + 1)
    energy = np.empty(steps + 1)
    v = pulse(faces + 1 + dt / 2)  # face velocity at -dt/2
    flux = np.zeros(cells + 2)  # zero volume flux through both walls
    for n, p in enumerate(pressure):
        v_next = v - dt / dx * np.diff(p)
        energy[n] = (np.dot(volumes, p * p) + dx * np.dot(area, v * v_next)) / 2
        if n < steps:
            flux[1:-1] = area * v_next
            pressure[n + 1] = p - dt * np.diff(flux) / volumes
            v = v_next
    return DuctRun(x, np.linspace(0, end_time, steps + 1), pressure, energy, ratio)
