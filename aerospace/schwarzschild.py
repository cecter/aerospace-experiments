"""Periapsis advance of an equatorial, timelike Schwarzschild geodesic.

M = G = c = 1. Use azimuth as the independent variable and y = p/r.
A full radial cycle runs from one maximum of y to the next.
"""

from dataclasses import dataclass
from math import isfinite, pi

import numpy as np


@dataclass(frozen=True)
class Geodesic:
    p: float = 12.0
    e: float = 0.4

    def __post_init__(self):
        if not (0 < self.e < 1 and isfinite(self.p) and self.p > 6 + 2 * self.e):
            raise ValueError("Require 0 < e < 1 and finite p > 6 + 2e for bound motion.")

    def curvature(self, y):
        """Second derivative of p/r with respect to azimuth."""
        return 1 - y + (3 * y * y - 3 - self.e * self.e) / self.p

    def step(self, y, slope, h):
        """RK4 for the autonomous Binet equation."""
        a = self.curvature(y)
        b = self.curvature(y + h * slope / 2)
        c = self.curvature(y + h * slope / 2 + h * h * a / 4)
        d = self.curvature(y + h * slope + h * h * b / 2)
        return y + h * slope + h * h * (a + b + c) / 6, slope + h * (a + 2 * b + 2 * c + d) / 6

    def integrate(self, *, step: float = 0.025, cycles: int = 1, max_steps: int = 100_000):
        """Return azimuth, radius, and azimuths of subsequent periapses.

        No reference period is used to locate the events. The final sample
        may lie up to one step beyond the last event.
        """
        if not 0 < step <= 0.25 or cycles < 1:
            raise ValueError("Require 0 < step <= 0.25 radians and at least one cycle.")
        y, slope = 1 + self.e, 0.0
        radii = [self.p / y]
        events = []
        for i in range(max_steps):
            y1, slope1 = self.step(y, slope, step)
            if not (y1 > 0 and isfinite(y1)):
                raise ArithmeticError("Lost the bound orbit. Try a smaller angular step.")
            if slope > 0 >= slope1:
                f = _zero_fraction(
                    slope, slope1, step * self.curvature(y), step * self.curvature(y1)
                )
                events.append((i + f) * step)
            radii.append(self.p / y1)
            if len(events) == cycles:
                return step * np.arange(len(radii)), np.array(radii), np.array(events)
            y, slope = y1, slope1
        raise RuntimeError("Exceeded max_steps before the final periapsis.")

    def reference(self, *, samples: int = 4096) -> float:
        """Independent periodic trapezoid quadrature in Darwin anomaly.

        Integrate dphi/dchi - 1 directly, rationalized for large p.
        Double 'samples' to check resolution near the separatrix.
        """
        if samples < 4:
            raise ValueError("Use at least four samples.")
        chi = 2 * pi * np.arange(samples) / samples
        q = (6 + 2 * self.e * np.cos(chi)) / self.p
        root = np.sqrt(1 - q)
        return float(2 * pi * np.mean(q / (root * (1 + root))))


def _zero_fraction(a, b, da, db):
    """Bisect the cubic Hermite interpolant of a positive-to-negative slope."""
    lo, hi = 0.0, 1.0
    for _ in range(50):
        f = (lo + hi) / 2
        g = 1 - f
        slope = (
            a * g * g * (1 + 2 * f) + b * f * f * (1 + 2 * g) + da * g * g * f - db * f * f * g
        )
        if slope > 0:
            lo = f
        else:
            hi = f
    return (lo + hi) / 2
