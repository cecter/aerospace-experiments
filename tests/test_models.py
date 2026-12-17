"""Check physics and convergence independently of the rendered plots."""

from math import pi
from unittest import TestCase

import numpy as np

from aerospace import duct, kepler
from aerospace.schwarzschild import Geodesic


class NewtonianOrbitTests(TestCase):
    def test_apsides_and_period(self):
        path = kepler.orbit("rk4", steps=1024)
        np.testing.assert_allclose(
            path[[0, 512, 1024], :2], [[0.5, 0], [-1.5, 0], [0.5, 0]], atol=4e-8
        )

    def test_orders_against_analytic_period(self):
        for method, expected in [("rk4", 4), ("verlet", 2)]:
            with self.subTest(method=method):
                coarse, fine = (
                    kepler.closure_error(kepler.orbit(method, steps=n)) for n in (512, 1024)
                )
                self.assertAlmostEqual(np.log2(coarse / fine), expected, delta=0.15)

    def test_verlet_preserves_angular_momentum_despite_precession(self):
        path = kepler.orbit("verlet", steps=128, periods=50)
        x, y, vx, vy = path.T
        np.testing.assert_allclose(x * vy - y * vx, np.sqrt(0.75), rtol=1e-12)
        self.assertLess(kepler.apsidal_angle(path)[-1], -0.4)

    def test_verlet_time_reversal(self):
        for state in [(0.5, 0, 0, np.sqrt(3)), (0.4, 0.3, -0.8, 1.2)]:
            with self.subTest(state=state):
                advanced = kepler.verlet_step(state, 0.2)
                restored = kepler.verlet_step(advanced, -0.2)
                np.testing.assert_allclose(restored, state, rtol=0, atol=1e-15)

    def test_invalid_or_undefined_orbit(self):
        with self.assertRaises(ValueError):
            kepler.orbit("rk4", eccentricity=1)
        with self.assertRaises(ValueError):
            kepler.apsidal_angle(kepler.orbit("verlet", eccentricity=0))


class SchwarzschildTests(TestCase):
    def test_turning_points_and_advance(self):
        for p, e in ((8, 0.6), (12, 0.4), (50, 0.2)):
            g = Geodesic(p, e)
            with self.subTest(p=p, e=e):
                phi, r, peri = g.integrate(step=0.01, cycles=3)
                self.assertEqual(len(phi), len(r))
                self.assertAlmostEqual(np.min(r), p / (1 + e), delta=1e-6)
                self.assertAlmostEqual(np.max(r), p / (1 - e), delta=1e-3)
                advances = np.diff(np.r_[0, peri]) - 2 * pi
                np.testing.assert_allclose(advances, g.reference(), atol=2e-8, rtol=0)
                self.assertAlmostEqual(g.reference(samples=8192), g.reference(), places=12)

    def test_event_interpolation_retains_fourth_order(self):
        g = Geodesic()

        def err(h):
            return abs(g.integrate(step=h)[2][0] - 2 * pi - g.reference())

        self.assertAlmostEqual(np.log2(err(0.1) / err(0.05)), 4, delta=0.05)

    def test_weak_field_limit(self):
        g = Geodesic(p=1e8, e=0.6)
        self.assertAlmostEqual(g.reference() / (6 * pi / g.p), 1, delta=1e-7)

    def test_invalid_or_truncated_geodesic(self):
        for p, e in ((6.8, 0.4), (10, 0), (10, 1)):
            with self.assertRaises(ValueError):
                Geodesic(p, e)
        with self.assertRaises(RuntimeError):
            Geodesic().integrate(max_steps=2)


class AcousticTests(TestCase):
    def test_signed_pressure_amplitudes(self):
        # Sample the two pulse centers at t=2. A contraction reverses the
        # pressure-reflection sign, while an unbroken duct has no reflection.
        for ratio, expected in [(3, [-0.5, 0.5]), (1, [0, 1]), (1 / 3, [0.5, 1.5])]:
            with self.subTest(ratio=ratio):
                run = duct.simulate(cells=800, ratio=ratio)
                np.testing.assert_allclose(run.pressure[-1, [200, 600]], expected, atol=1e-5)

    def test_second_order_against_whole_waveform(self):
        coarse, fine = (duct.simulate(cells=n).error() for n in (400, 800))
        self.assertLess(fine, 0.0014)
        self.assertAlmostEqual(np.log2(coarse / fine), 2, delta=0.02)

    def test_staggered_energy(self):
        run = duct.simulate()
        np.testing.assert_allclose(run.energy / run.energy[0], 1, rtol=5e-13)

    def test_unit_courant_exact_transport_uniform_duct(self):
        run = duct.simulate(cells=200, cfl=1, ratio=1)
        self.assertLess(run.error(), 1e-12)

    def test_aligned_interface_and_stable_step(self):
        for bad in [dict(cells=101), dict(cfl=1.2), dict(ratio=0), dict(end_time=3)]:
            with self.assertRaises(ValueError):
                duct.simulate(**bad)
