import unittest

import numpy as np

from src.profile import describe


class ProfileTests(unittest.TestCase):
    def test_equal_distribution_and_peak_different_center(self):
        a = describe([5, 2, 9, 4, 1])
        b = describe([1, 4, 9, 2, 5])
        np.testing.assert_allclose(a[:3], b[:3])
        np.testing.assert_allclose([a[3], b[3]], [9/21, 12/21])

    def test_tied_maxima_on_original_grid(self):
        result = describe([3, 1, 3], [0, 0.6, 0.8])
        self.assertAlmostEqual(result[2], 0.4)

    def test_zero_and_uniform_profiles(self):
        self.assertTrue(np.isnan(describe([0, 0])).all())
        np.testing.assert_allclose(describe([2, 2])[:3], [1, 0, 0.5])

    def test_invalid_length_and_coordinates(self):
        for values, coords in [([1], None), ([1, 2], [0.2, 0.2])]:
            with self.subTest(values=values, coords=coords):
                with self.assertRaises(ValueError):
                    describe(values, coords)

    def test_scaled_profile_keeps_statistics(self):
        np.testing.assert_allclose(describe([1, 4, 2]), describe([10, 40, 20]))
