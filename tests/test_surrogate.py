"""Check both ways of training the same small inverse model."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from aerospace.surrogate import predict


class SurrogateTests(TestCase):
    def test_rejects_invalid_input_before_training(self):
        with self.assertRaises(ValueError):
            predict("unknown", 0.0)
        for invalid in (-1, 1, 1.2, np.nan, np.inf):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                predict("torch", [0.0, invalid])

    @skipUnless(find_spec("torch") and find_spec("tensorflow"), "needs both ML frameworks")
    def test_interpolation_and_extrapolation(self):
        # These ratios are absent from training. Only the last one lies outside [0.5, 4].
        k = np.array([[0.75, 2.1], [3.0, 10.0]])
        r = (1 - k) / (1 + k)
        np.testing.assert_allclose((1 - r) / (1 + r), k)

        torch_result = predict("torch", r)
        tf_result = predict("tensorflow", r)
        np.testing.assert_allclose(torch_result, tf_result, rtol=1e-9, atol=0)
        for result in (torch_result, tf_result):
            self.assertEqual(result.dtype, np.float64)
            self.assertEqual(result.shape, k.shape)
            np.testing.assert_allclose(result[k < 4], k[k < 4], rtol=0.05)
            # Document the failure mode of this particular trained network.
            self.assertTrue(4.0 < result[1, 1] < 7.0)
