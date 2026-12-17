"""Run the experiments and print machine-readable diagnostics."""

import json
from math import degrees, log2, pi

import numpy as np

from . import duct, kepler
from .schwarzschild import Geodesic


def convergence(errors):
    """Input (resolution, error) pairs ordered from coarse to fine (factor two)."""
    table = []
    previous = None
    for resolution, error in errors:
        order = None if previous is None else log2(previous / error)
        table.append(dict(resolution=resolution, error=float(error), order=order))
        previous = error
    return table


def report():
    results = {}
    for method in ("verlet", "rk4"):
        path = kepler.orbit(method, steps=128, periods=50)
        results[method] = dict(
            rotation_deg_50_periods=degrees(kepler.apsidal_angle(path)[-1]),
            max_relative_energy_error=float(np.max(abs(kepler.energy(path) / (-0.5) - 1))),
            one_period_closure=convergence(
                (n, kepler.closure_error(kepler.orbit(method, steps=n)))
                for n in (128, 256, 512, 1024)
            ),
        )
    geodesic = Geodesic()
    reference = geodesic.reference()
    results["schwarzschild"] = dict(
        reference_deg=degrees(reference),
        measured_deg=degrees(geodesic.integrate()[2][0] - 2 * pi),
        leading_weak_field_deg=degrees(6 * pi / geodesic.p),
        precession_error_rad=convergence(
            (h, abs(geodesic.integrate(step=h)[2][0] - 2 * pi - reference))
            for h in (0.2, 0.1, 0.05, 0.025)
        ),
    )
    run = duct.simulate()
    results["duct"] = dict(
        reflected_peak=float(run.pressure[-1].min()),
        transmitted_peak=float(run.pressure[-1].max()),
        max_relative_energy_drift=float(np.max(abs(run.energy / run.energy[0] - 1))),
        relative_pressure_error=convergence(
            (n, duct.simulate(cells=n).error()) for n in (200, 400, 800, 1600)
        ),
    )
    return results


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
