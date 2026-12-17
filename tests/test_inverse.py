"""Independent checks on synthetic microphones, gradients and inversion."""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from aerospace.inverse import fit, least_squares, record, reflection, transmission_rmse

BACKENDS = [name for name in ("torch", "tensorflow") if find_spec(name)]


class TestData(unittest.TestCase):
    def test_pde_matches_traveling_waves(self):
        # Check the full sampled shapes and the signs for both geometries.
        for k in (1 / 3, 1, 3):
            a, b = record(ratio=k, noise=0)
            self.assertEqual(len(a.time), 61)
            for probe, amplitude in [(a, (1 - k) / (1 + k)), (b, 2 / (1 + k))]:
                np.testing.assert_allclose(
                    probe.measured, amplitude * probe.template, atol=0.002, rtol=0
                )
            self.assertAlmostEqual(least_squares(a), k, delta=0.001)

    def test_reproducible_distinct_noise(self):
        a, b = record(seed=2)
        np.testing.assert_array_equal(a.measured, record(seed=2)[0].measured)
        self.assertFalse(np.allclose(a.measured - a.clean, b.measured - b.clean))
        self.assertFalse(np.allclose(record(seed=3)[0].measured, a.measured))

    def test_impossible_inputs(self):
        for noise in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                record(noise=noise)
        a = record()[0]
        with self.assertRaises(ValueError):
            least_squares(replace(a, measured=-a.template))
        for kwargs in ({"initial": 0}, {"rate": 3}, {"steps": -1}):
            with self.assertRaises(ValueError):
                fit(a, "torch", **kwargs)
        with self.assertRaises(ValueError):
            fit(a, "unknown")


@unittest.skipUnless(BACKENDS, "Install an ML backend to test gradient descent")
class TestInverse(unittest.TestCase):
    def test_gradient_against_centered_difference(self):
        a, _ = record()
        theta, h = 0.31, 1e-5

        def objective(z):
            residual = reflection(np.exp(z)) * a.template - a.measured
            return (residual @ residual) / (a.template @ a.template)

        fd = (objective(theta + h) - objective(theta - h)) / (2 * h)
        for backend in BACKENDS:
            fit0 = fit(a, backend, initial=np.exp(theta), steps=0)
            self.assertAlmostEqual(fit0.gradients[0], fd, places=9)

    def test_recovery_and_prediction(self):
        for true_ratio in (0.5, 3):
            a, b = record(ratio=true_ratio)
            for backend in BACKENDS:
                result = fit(a, backend)
                self.assertEqual(result.ratios.size, 101)
                self.assertAlmostEqual(result.ratio, least_squares(a), places=8)
                self.assertTrue(np.all(np.diff(result.losses) <= 1e-14))
                self.assertLess(transmission_rmse(b, result.ratio), transmission_rmse(b, 1) / 3)

    @unittest.skipUnless(len(BACKENDS) == 2, "Requires both ML backends")
    def test_trajectories_agree(self):
        a, _ = record(seed=123)
        x, y = [fit(a, name) for name in BACKENDS]
        for field in ("ratios", "gradients", "losses"):
            np.testing.assert_allclose(getattr(x, field), getattr(y, field), atol=1e-12, rtol=0)
