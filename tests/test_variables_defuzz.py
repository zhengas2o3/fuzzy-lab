import unittest

from fuzzy_lab.defuzz import (bisector, centroid, defuzzify,
                              largest_of_maximum, mean_of_maximum,
                              smallest_of_maximum)
from fuzzy_lab.membership import Triangular
from fuzzy_lab.variables import FuzzyVariable


def service_var():
    return FuzzyVariable("service", 0, 10, {
        "poor": Triangular(0, 0, 5),
        "average": Triangular(0, 5, 10),
        "excellent": Triangular(5, 10, 10),
    })


class TestFuzzyVariable(unittest.TestCase):
    def test_fuzzify_hand_values(self):
        degrees = service_var().fuzzify(8)
        self.assertAlmostEqual(degrees["poor"], 0.0)
        self.assertAlmostEqual(degrees["average"], 0.4)
        self.assertAlmostEqual(degrees["excellent"], 0.6)

    def test_fuzzify_edges(self):
        var = service_var()
        self.assertAlmostEqual(var.fuzzify(0)["poor"], 1.0)
        self.assertAlmostEqual(var.fuzzify(10)["excellent"], 1.0)
        self.assertAlmostEqual(var.fuzzify(5)["average"], 1.0)

    def test_degree_single_term(self):
        self.assertAlmostEqual(service_var().degree("excellent", 7.5), 0.5)

    def test_unknown_term(self):
        with self.assertRaises(ValueError):
            service_var().degree("superb", 5)

    def test_out_of_universe_rejected(self):
        var = service_var()
        with self.assertRaises(ValueError):
            var.fuzzify(-0.1)
        with self.assertRaises(ValueError):
            var.fuzzify(10.1)
        with self.assertRaises(ValueError):
            var.fuzzify("high")

    def test_invalid_universe(self):
        with self.assertRaises(ValueError):
            FuzzyVariable("x", 10, 0)
        with self.assertRaises(ValueError):
            FuzzyVariable("x", 5, 5)
        with self.assertRaises(ValueError):
            FuzzyVariable("", 0, 1)

    def test_add_term_chaining_and_validation(self):
        var = FuzzyVariable("x", 0, 1)
        self.assertIs(var.add_term("low", Triangular(0, 0, 1)), var)
        with self.assertRaises(ValueError):
            var.add_term("bad", lambda x: 0.5)

    def test_sample(self):
        xs, mus = service_var().sample("average", points=11)
        self.assertEqual(xs[0], 0.0)
        self.assertEqual(xs[-1], 10.0)
        self.assertAlmostEqual(mus[5], 1.0)   # peak at x = 5
        self.assertAlmostEqual(mus[2], 0.4)   # x = 2 on the rising edge
        with self.assertRaises(ValueError):
            service_var().sample("average", points=1)

    def test_dict_round_trip(self):
        var = service_var()
        clone = FuzzyVariable.from_dict(var.to_dict())
        self.assertEqual(clone.name, "service")
        self.assertEqual(clone.fuzzify(8), var.fuzzify(8))

    def test_from_dict_bad_spec(self):
        with self.assertRaises(ValueError):
            FuzzyVariable.from_dict({"name": "x"})
        with self.assertRaises(ValueError):
            FuzzyVariable.from_dict(
                {"name": "x", "range": [0, 1], "terms": []})


class TestDefuzzify(unittest.TestCase):
    def test_centroid_rectangle(self):
        # Symmetric rectangle on [0, 4] centres at 2.
        self.assertAlmostEqual(centroid([0, 1, 2, 3, 4], [1, 1, 1, 1, 1]), 2.0)

    def test_centroid_hand_value(self):
        # (0*0 + 1*0.5 + 2*1) / 1.5 = 2.5 / 1.5
        self.assertAlmostEqual(centroid([0, 1, 2], [0, 0.5, 1]), 2.5 / 1.5)

    def test_centroid_symmetric_clipped_triangle(self):
        # Triangle (0, 5, 10) clipped at 0.5 stays symmetric about 5.
        xs = [i * 0.5 for i in range(21)]
        tri = Triangular(0, 5, 10)
        mus = [min(0.5, tri(x)) for x in xs]
        self.assertAlmostEqual(centroid(xs, mus), 5.0, places=9)

    def test_bisector_rectangle(self):
        self.assertAlmostEqual(bisector([0, 1, 2, 3, 4], [1, 1, 1, 1, 1]), 2.0)

    def test_bisector_right_triangle(self):
        # Area under mu = x/10 on [0, 10] is 5; half area 2.5 is reached
        # where x^2/20 = 2.5, i.e. x = sqrt(50) ~= 7.071.
        xs = [i * 0.1 for i in range(101)]
        mus = [x / 10.0 for x in xs]
        self.assertAlmostEqual(bisector(xs, mus), 50 ** 0.5, delta=0.02)

    def test_bisector_symmetric(self):
        xs = [i * 0.5 for i in range(21)]
        tri = Triangular(0, 5, 10)
        self.assertAlmostEqual(bisector(xs, [tri(x) for x in xs]), 5.0,
                               delta=0.01)

    def test_mean_of_maximum(self):
        # Plateau of maxima at x = 1 and x = 2 averages to 1.5.
        self.assertAlmostEqual(mean_of_maximum([0, 1, 2, 3], [0, 1, 1, 0]), 1.5)

    def test_smallest_and_largest_of_maximum(self):
        xs, mus = [0, 1, 2, 3], [0, 1, 1, 0]
        self.assertEqual(smallest_of_maximum(xs, mus), 1.0)
        self.assertEqual(largest_of_maximum(xs, mus), 2.0)

    def test_mom_single_peak(self):
        self.assertEqual(mean_of_maximum([0, 1, 2], [0.2, 0.9, 0.3]), 1.0)

    def test_defuzzify_dispatch(self):
        xs, mus = [0, 1, 2, 3, 4], [1, 1, 1, 1, 1]
        self.assertAlmostEqual(defuzzify(xs, mus, "centroid"), 2.0)
        self.assertAlmostEqual(defuzzify(xs, mus, "mom"), 2.0)
        with self.assertRaises(ValueError):
            defuzzify(xs, mus, "median")

    def test_empty_set_rejected(self):
        for func in (centroid, bisector, mean_of_maximum):
            with self.assertRaises(ValueError):
                func([0, 1, 2], [0, 0, 0])

    def test_bad_inputs_rejected(self):
        with self.assertRaises(ValueError):
            centroid([0, 1], [1])                 # length mismatch
        with self.assertRaises(ValueError):
            centroid([0, 0], [1, 1])              # not increasing
        with self.assertRaises(ValueError):
            centroid([0, 1], [1, 1.5])            # degree > 1
        with self.assertRaises(ValueError):
            centroid([0], [1])                    # too few points


if __name__ == "__main__":
    unittest.main()
