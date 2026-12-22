import unittest

from fuzzy_lab.inference import Condition, MamdaniRule, MamdaniSystem
from fuzzy_lab.membership import Triangular
from fuzzy_lab.variables import FuzzyVariable


def single_rule_system(resolution=101):
    """x IS high -> y IS mid, with mid the symmetric triangle (0, 5, 10)."""
    x = FuzzyVariable("x", 0, 10, {"high": Triangular(0, 10, 10)})
    y = FuzzyVariable("y", 0, 10, {"mid": Triangular(0, 5, 10)})
    return MamdaniSystem(
        [x], y,
        [MamdaniRule([Condition("x", "high")], "mid", name="high -> mid")],
        resolution=resolution)


def two_input_system(operator, negated=False, weight=1.0):
    a = FuzzyVariable("a", 0, 10, {"big": Triangular(0, 10, 10)})
    b = FuzzyVariable("b", 0, 10, {"big": Triangular(0, 10, 10)})
    y = FuzzyVariable("y", 0, 10, {"mid": Triangular(0, 5, 10)})
    rule = MamdaniRule(
        [Condition("a", "big"), Condition("b", "big", negated=negated)],
        "mid", operator=operator, weight=weight)
    return MamdaniSystem([a, b], y, [rule], resolution=101)


class TestSingleRule(unittest.TestCase):
    def test_full_firing_centroid_is_center(self):
        result = single_rule_system().evaluate({"x": 10})
        self.assertAlmostEqual(result.firings[0].strength, 1.0)
        # Aggregated set is the full symmetric triangle (0, 5, 10).
        self.assertAlmostEqual(result.output, 5.0, places=6)

    def test_half_firing_clipped_centroid_is_center(self):
        result = single_rule_system().evaluate({"x": 5})
        self.assertAlmostEqual(result.firings[0].strength, 0.5)
        # Clipping a symmetric triangle keeps it symmetric about 5.
        self.assertAlmostEqual(result.output, 5.0, places=6)
        self.assertAlmostEqual(max(result.aggregated), 0.5)

    def test_aggregated_curve_shape(self):
        result = single_rule_system().evaluate({"x": 10})
        self.assertEqual(len(result.xs), 101)
        self.assertAlmostEqual(result.aggregated[50], 1.0)   # x = 5 peak
        self.assertAlmostEqual(result.aggregated[0], 0.0)

    def test_bisector_and_mom_of_symmetric_output(self):
        system = single_rule_system()
        self.assertAlmostEqual(
            system.evaluate({"x": 10}, method="bisector").output, 5.0,
            delta=0.05)
        self.assertAlmostEqual(
            system.evaluate({"x": 10}, method="mom").output, 5.0)

    def test_no_rule_fired_raises(self):
        with self.assertRaises(ValueError):
            single_rule_system().evaluate({"x": 0})

    def test_resolution_override(self):
        result = single_rule_system().evaluate({"x": 10}, resolution=11)
        self.assertEqual(len(result.xs), 11)
        self.assertAlmostEqual(result.output, 5.0, places=6)
        with self.assertRaises(ValueError):
            single_rule_system().evaluate({"x": 10}, resolution=5)


class TestOperators(unittest.TestCase):
    def test_and_is_min(self):
        # a=8 -> 0.8, b=3 -> 0.3; AND takes the min.
        result = two_input_system("and").evaluate({"a": 8, "b": 3})
        self.assertAlmostEqual(result.firings[0].strength, 0.3)

    def test_or_is_max(self):
        result = two_input_system("or").evaluate({"a": 8, "b": 3})
        self.assertAlmostEqual(result.firings[0].strength, 0.8)

    def test_not_complements_degree(self):
        # a=8 -> 0.8, NOT (b=3 -> 0.3) = 0.7; AND = min(0.8, 0.7).
        result = two_input_system("and", negated=True).evaluate(
            {"a": 8, "b": 3})
        self.assertAlmostEqual(result.firings[0].strength, 0.7)

    def test_weight_scales_strength(self):
        result = two_input_system("or", weight=0.5).evaluate(
            {"a": 8, "b": 3})
        self.assertAlmostEqual(result.firings[0].strength, 0.4)

    def test_invalid_operator_and_weight(self):
        with self.assertRaises(ValueError):
            MamdaniRule([Condition("a", "big")], "mid", operator="xor")
        with self.assertRaises(ValueError):
            MamdaniRule([Condition("a", "big")], "mid", weight=0)
        with self.assertRaises(ValueError):
            MamdaniRule([Condition("a", "big")], "mid", weight=1.5)


class TestAggregation(unittest.TestCase):
    def test_max_aggregation_of_two_rules(self):
        x = FuzzyVariable("x", 0, 10, {
            "low": Triangular(0, 0, 10),
            "high": Triangular(0, 10, 10),
        })
        y = FuzzyVariable("y", 0, 10, {
            "small": Triangular(0, 0, 10),
            "big": Triangular(0, 10, 10),
        })
        system = MamdaniSystem([x], y, [
            MamdaniRule([Condition("x", "low")], "small"),
            MamdaniRule([Condition("x", "high")], "big"),
        ], resolution=101)
        # x=10: only "big" fires at 1.0; centroid of (0,10,10) is 20/3.
        result = system.evaluate({"x": 10})
        self.assertAlmostEqual(result.output, 20.0 / 3.0, delta=0.05)
        # x=0: only "small" fires; centroid of (0,0,10) is 10/3.
        self.assertAlmostEqual(system.evaluate({"x": 0}).output,
                               10.0 / 3.0, delta=0.05)
        # x=5: both fire at 0.5, aggregated set is symmetric about 5.
        self.assertAlmostEqual(system.evaluate({"x": 5}).output, 5.0,
                               places=6)

    def test_firing_report_order_and_filter(self):
        result = single_rule_system().evaluate({"x": 10})
        self.assertEqual([f.index for f in result.fired_rules()], [0])
        data = result.to_dict()
        self.assertEqual(data["method"], "centroid")
        self.assertEqual(data["firings"][0]["consequent"], "mid")


class TestValidation(unittest.TestCase):
    def test_missing_and_unknown_inputs(self):
        system = single_rule_system()
        with self.assertRaises(ValueError):
            system.evaluate({})
        with self.assertRaises(ValueError):
            system.evaluate({"x": 5, "z": 1})
        with self.assertRaises(ValueError):
            system.evaluate({"x": 99})  # outside universe

    def test_rule_references_checked(self):
        x = FuzzyVariable("x", 0, 10, {"high": Triangular(0, 10, 10)})
        y = FuzzyVariable("y", 0, 10, {"mid": Triangular(0, 5, 10)})
        with self.assertRaises(ValueError):  # unknown variable
            MamdaniSystem([x], y, [MamdaniRule(
                [Condition("z", "high")], "mid")])
        with self.assertRaises(ValueError):  # unknown term
            MamdaniSystem([x], y, [MamdaniRule(
                [Condition("x", "low")], "mid")])
        with self.assertRaises(ValueError):  # unknown consequent
            MamdaniSystem([x], y, [MamdaniRule(
                [Condition("x", "high")], "huge")])
        with self.assertRaises(ValueError):  # no rules
            MamdaniSystem([x], y, [])
        with self.assertRaises(ValueError):  # bad method
            MamdaniSystem([x], y, [MamdaniRule(
                [Condition("x", "high")], "mid")], method="median")


if __name__ == "__main__":
    unittest.main()
