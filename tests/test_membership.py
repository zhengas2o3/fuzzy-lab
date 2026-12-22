import math
import unittest

from fuzzy_lab.membership import (Gaussian, GeneralizedBell, Sigmoid,
                                  Trapezoidal, Triangular, gaussian, gbell,
                                  membership_from_dict, sigmoid, trapezoidal,
                                  triangular)


class TestTriangular(unittest.TestCase):
    def setUp(self):
        self.mf = Triangular(0, 5, 10)

    def test_knots(self):
        self.assertEqual(self.mf(0), 0.0)
        self.assertEqual(self.mf(5), 1.0)
        self.assertEqual(self.mf(10), 0.0)

    def test_midpoints(self):
        self.assertAlmostEqual(self.mf(2.5), 0.5)
        self.assertAlmostEqual(self.mf(7.5), 0.5)
        self.assertAlmostEqual(self.mf(1), 0.2)
        self.assertAlmostEqual(self.mf(9), 0.2)

    def test_outside_is_zero(self):
        self.assertEqual(self.mf(-3), 0.0)
        self.assertEqual(self.mf(13), 0.0)

    def test_left_shoulder(self):
        mf = Triangular(0, 0, 5)
        self.assertEqual(mf(0), 1.0)
        self.assertEqual(mf(-2), 1.0)
        self.assertAlmostEqual(mf(2.5), 0.5)
        self.assertEqual(mf(5), 0.0)

    def test_right_shoulder(self):
        mf = Triangular(5, 10, 10)
        self.assertEqual(mf(5), 0.0)
        self.assertAlmostEqual(mf(7.5), 0.5)
        self.assertEqual(mf(10), 1.0)
        self.assertEqual(mf(12), 1.0)

    def test_function_form(self):
        self.assertAlmostEqual(triangular(2.5, 0, 5, 10), 0.5)

    def test_invalid_ordering(self):
        with self.assertRaises(ValueError):
            Triangular(5, 0, 10)
        with self.assertRaises(ValueError):
            Triangular(0, 10, 5)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            Triangular(5, 5, 5)

    def test_non_finite_and_bool(self):
        with self.assertRaises(ValueError):
            Triangular(0, float("inf"), 10)
        with self.assertRaises(ValueError):
            Triangular(0, True, 10)
        with self.assertRaises(ValueError):
            self.mf(float("nan"))


class TestTrapezoidal(unittest.TestCase):
    def setUp(self):
        self.mf = Trapezoidal(0, 2, 8, 10)

    def test_plateau_and_feet(self):
        self.assertEqual(self.mf(0), 0.0)
        self.assertEqual(self.mf(2), 1.0)
        self.assertEqual(self.mf(5), 1.0)
        self.assertEqual(self.mf(8), 1.0)
        self.assertEqual(self.mf(10), 0.0)

    def test_ramps(self):
        self.assertAlmostEqual(self.mf(1), 0.5)
        self.assertAlmostEqual(self.mf(9), 0.5)
        self.assertAlmostEqual(trapezoidal(0.5, 0, 2, 8, 10), 0.25)

    def test_shoulders(self):
        left = Trapezoidal(0, 0, 3, 5)
        self.assertEqual(left(-1), 1.0)
        self.assertAlmostEqual(left(4), 0.5)
        right = Trapezoidal(5, 7, 10, 10)
        self.assertAlmostEqual(right(6), 0.5)
        self.assertEqual(right(11), 1.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Trapezoidal(0, 8, 2, 10)
        with self.assertRaises(ValueError):
            Trapezoidal(5, 5, 5, 5)


class TestGaussian(unittest.TestCase):
    def test_center_and_sigma_points(self):
        mf = Gaussian(5, 2)
        self.assertEqual(mf(5), 1.0)
        # exp(-0.5) at one sigma from the centre.
        self.assertAlmostEqual(mf(7), math.exp(-0.5), places=12)
        self.assertAlmostEqual(mf(3), math.exp(-0.5), places=12)
        self.assertAlmostEqual(gaussian(9, 5, 2), math.exp(-2.0), places=12)

    def test_symmetry_and_range(self):
        mf = Gaussian(0, 1)
        for x in (0.3, 1.7, 4.0):
            self.assertAlmostEqual(mf(x), mf(-x))
            self.assertTrue(0.0 < mf(x) <= 1.0)

    def test_invalid_sigma(self):
        with self.assertRaises(ValueError):
            Gaussian(5, 0)
        with self.assertRaises(ValueError):
            Gaussian(5, -1)


class TestGeneralizedBell(unittest.TestCase):
    def test_center_and_crossovers(self):
        mf = GeneralizedBell(2, 3, 5)
        self.assertEqual(mf(5), 1.0)
        # Degree 0.5 at c +/- a by construction.
        self.assertAlmostEqual(mf(3), 0.5)
        self.assertAlmostEqual(mf(7), 0.5)

    def test_hand_value(self):
        # 1 / (1 + |(9-5)/2|^(2*1)) = 1 / (1 + 4) = 0.2
        self.assertAlmostEqual(gbell(9, 2, 1, 5), 0.2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            GeneralizedBell(0, 1, 5)
        with self.assertRaises(ValueError):
            GeneralizedBell(2, 0, 5)


class TestSigmoid(unittest.TestCase):
    def test_crossover(self):
        self.assertAlmostEqual(Sigmoid(1, 0)(0), 0.5)
        self.assertAlmostEqual(sigmoid(3, 2, 3), 0.5)

    def test_hand_value(self):
        # 1 / (1 + exp(-1)) 
        self.assertAlmostEqual(Sigmoid(1, 0)(1), 1.0 / (1.0 + math.exp(-1)))

    def test_opening_direction(self):
        rising = Sigmoid(1, 0)
        falling = Sigmoid(-1, 0)
        self.assertGreater(rising(5), 0.99)
        self.assertLess(rising(-5), 0.01)
        self.assertLess(falling(5), 0.01)
        self.assertGreater(falling(-5), 0.99)
        self.assertAlmostEqual(rising(2) + falling(2), 1.0)

    def test_no_overflow_for_extreme_x(self):
        self.assertEqual(Sigmoid(10, 0)(1000), 1.0)
        self.assertEqual(Sigmoid(10, 0)(-1000), 0.0)

    def test_invalid_slope(self):
        with self.assertRaises(ValueError):
            Sigmoid(0, 0)


class TestFromDict(unittest.TestCase):
    def test_round_trip_all_kinds(self):
        for mf in (Triangular(0, 5, 10), Trapezoidal(0, 2, 8, 10),
                   Gaussian(5, 2), GeneralizedBell(2, 3, 5),
                   Sigmoid(1, 0)):
            clone = membership_from_dict(mf.to_dict())
            self.assertEqual(type(clone), type(mf))
            self.assertEqual(clone.params, mf.params)
            self.assertAlmostEqual(clone(4.2), mf(4.2))

    def test_unknown_type(self):
        with self.assertRaises(ValueError):
            membership_from_dict({"type": "parabolic", "params": [1, 2]})

    def test_bad_params(self):
        with self.assertRaises(ValueError):
            membership_from_dict({"type": "triangular", "params": [0, 5]})
        with self.assertRaises(ValueError):
            membership_from_dict({"type": "triangular", "params": "nope"})
        with self.assertRaises(ValueError):
            membership_from_dict("nope")


if __name__ == "__main__":
    unittest.main()
