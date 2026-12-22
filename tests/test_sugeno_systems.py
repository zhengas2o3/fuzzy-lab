import unittest

from fuzzy_lab.inference import (Condition, LinearConsequent, SugenoRule,
                                 SugenoSystem)
from fuzzy_lab.membership import Triangular
from fuzzy_lab.systems import (fan_system, get_builtin_system,
                               sugeno_tip_system, system_from_dict,
                               system_to_dict, tip_system)
from fuzzy_lab.variables import FuzzyVariable


def zero_order_system():
    x = FuzzyVariable("x", 0, 10, {
        "low": Triangular(0, 0, 10),
        "high": Triangular(0, 10, 10),
    })
    return SugenoSystem([x], [
        SugenoRule([Condition("x", "low")], 0.0, name="low -> 0"),
        SugenoRule([Condition("x", "high")], 20.0, name="high -> 20"),
    ], output_name="y")


class TestSugeno(unittest.TestCase):
    def test_zero_order_weighted_average_by_hand(self):
        # x=7.5: low fires 0.25, high fires 0.75.
        # (0.25*0 + 0.75*20) / (0.25+0.75) = 15.
        result = zero_order_system().evaluate({"x": 7.5})
        self.assertAlmostEqual(result.firings[0].strength, 0.25)
        self.assertAlmostEqual(result.firings[1].strength, 0.75)
        self.assertAlmostEqual(result.output, 15.0)

    def test_zero_order_endpoints(self):
        system = zero_order_system()
        self.assertAlmostEqual(system.evaluate({"x": 0}).output, 0.0)
        self.assertAlmostEqual(system.evaluate({"x": 10}).output, 20.0)
        self.assertAlmostEqual(system.evaluate({"x": 5}).output, 10.0)

    def test_first_order_by_hand(self):
        x = FuzzyVariable("x", 0, 10, {
            "low": Triangular(0, 0, 10),
            "high": Triangular(0, 10, 10),
        })
        system = SugenoSystem([x], [
            SugenoRule([Condition("x", "low")], 0.0),
            SugenoRule([Condition("x", "high")],
                       LinearConsequent({"x": 2.0}, constant=1.0)),
        ])
        # x=5: both fire 0.5; linear consequent = 2*5+1 = 11.
        # (0.5*0 + 0.5*11) / 1 = 5.5.
        result = system.evaluate({"x": 5})
        self.assertEqual(result.consequent_values, [0.0, 11.0])
        self.assertAlmostEqual(result.output, 5.5)

    def test_weight_affects_average(self):
        x = FuzzyVariable("x", 0, 10, {
            "low": Triangular(0, 0, 10),
            "high": Triangular(0, 10, 10),
        })
        system = SugenoSystem([x], [
            SugenoRule([Condition("x", "low")], 0.0, weight=0.5),
            SugenoRule([Condition("x", "high")], 20.0),
        ])
        # x=5: strengths 0.25 and 0.5 -> (0.5*20)/0.75 = 40/3.
        self.assertAlmostEqual(system.evaluate({"x": 5}).output, 40.0 / 3.0)

    def test_no_rule_fired_raises(self):
        x = FuzzyVariable("x", 0, 10, {"high": Triangular(5, 10, 10)})
        system = SugenoSystem([x], [SugenoRule([Condition("x", "high")], 1.0)])
        with self.assertRaises(ValueError):
            system.evaluate({"x": 0})

    def test_validation(self):
        x = FuzzyVariable("x", 0, 10, {"high": Triangular(0, 10, 10)})
        with self.assertRaises(ValueError):  # unknown coeff variable
            SugenoSystem([x], [SugenoRule(
                [Condition("x", "high")], LinearConsequent({"z": 1.0}))])
        with self.assertRaises(ValueError):  # bad consequent type
            SugenoRule([Condition("x", "high")], "big")
        with self.assertRaises(ValueError):
            LinearConsequent({"x": "lots"})


class TestTipSystem(unittest.TestCase):
    def setUp(self):
        self.tip = tip_system()

    def test_demo_case_in_sanity_range(self):
        result = self.tip.evaluate({"service": 8, "food": 7})
        self.assertTrue(10.0 < result.output < 20.0)
        self.assertAlmostEqual(result.output, 14.714, delta=0.01)

    def test_firing_strengths_demo_case(self):
        result = self.tip.evaluate({"service": 8, "food": 7})
        strengths = [f.strength for f in result.firings]
        # cheap: max(poor=0, bad=0); average: 0.4;
        # generous: max(excellent=0.6, delicious=0.4).
        self.assertEqual([round(s, 6) for s in strengths], [0.0, 0.4, 0.6])

    def test_monotonic_in_service(self):
        for food in (0, 2.5, 5, 7, 10):
            outputs = [self.tip.evaluate(
                {"service": s, "food": food}).output for s in range(11)]
            for lower, higher in zip(outputs, outputs[1:]):
                self.assertLessEqual(lower, higher + 1e-9,
                                     "food=%s outputs=%s" % (food, outputs))

    def test_extremes(self):
        worst = self.tip.evaluate({"service": 0, "food": 0}).output
        best = self.tip.evaluate({"service": 10, "food": 10}).output
        self.assertLess(worst, 6.0)
        self.assertGreater(best, 19.0)
        self.assertLess(worst, best)

    def test_defuzz_methods_differ_sensibly(self):
        inputs = {"service": 8, "food": 7}
        centroid = self.tip.evaluate(inputs, method="centroid").output
        bisector = self.tip.evaluate(inputs, method="bisector").output
        mom = self.tip.evaluate(inputs, method="mom").output
        # Aggregated set peaks on the generous plateau [20, 25] clipped
        # at 0.6, so MOM sits above the centroid.
        self.assertAlmostEqual(mom, 22.5, delta=0.1)
        self.assertLess(centroid, bisector)
        self.assertLess(bisector, mom)


class TestFanSystem(unittest.TestCase):
    def test_hot_runs_faster_than_cold(self):
        fan = fan_system()
        cold = fan.evaluate({"temperature": 0, "humidity": 50}).output
        hot = fan.evaluate({"temperature": 40, "humidity": 50}).output
        self.assertLess(cold, 25.0)
        self.assertGreater(hot, 75.0)

    def test_demo_case(self):
        result = fan_system().evaluate(
            {"temperature": 30, "humidity": 70})
        self.assertTrue(70.0 < result.output < 90.0)

    def test_no_coverage_gaps_on_grid(self):
        fan = fan_system()
        for temp in range(0, 41, 4):
            for humidity in range(0, 101, 10):
                result = fan.evaluate(
                    {"temperature": temp, "humidity": humidity})
                self.assertTrue(0.0 <= result.output <= 100.0)


class TestSugenoTip(unittest.TestCase):
    def test_demo_case_by_hand(self):
        # service=8, food=7: average rule fires 0.4 with consequent
        # 1.0*8 + 0.5*7 + 4 = 15.5; generous rule fires 0.6 with
        # 1.5*8 + 1.0*7 + 5 = 24.  Weighted: 0.4*15.5 + 0.6*24 = 20.6.
        result = sugeno_tip_system().evaluate({"service": 8, "food": 7})
        self.assertEqual(result.consequent_values, [9.5, 15.5, 24.0])
        self.assertAlmostEqual(result.output, 20.6)


class TestBuiltinRegistryAndJson(unittest.TestCase):
    def test_registry(self):
        for name in ("tip", "fan", "sugeno-tip"):
            self.assertEqual(get_builtin_system(name).name, name)
        with self.assertRaises(ValueError):
            get_builtin_system("washing-machine")

    def test_mamdani_json_round_trip(self):
        original = tip_system()
        clone = system_from_dict(system_to_dict(original))
        inputs = {"service": 8, "food": 7}
        self.assertAlmostEqual(clone.evaluate(inputs).output,
                               original.evaluate(inputs).output)

    def test_sugeno_json_round_trip(self):
        original = sugeno_tip_system()
        clone = system_from_dict(system_to_dict(original))
        inputs = {"service": 8, "food": 7}
        self.assertAlmostEqual(clone.evaluate(inputs).output, 20.6)

    def test_custom_system_from_dict(self):
        spec = {
            "name": "custom",
            "type": "mamdani",
            "inputs": [{
                "name": "x", "range": [0, 10],
                "terms": {"high": {"type": "gaussian", "params": [10, 3]}},
            }],
            "output": {
                "name": "y", "range": [0, 10],
                "terms": {"mid": {"type": "triangular", "params": [0, 5, 10]}},
            },
            "rules": [{"if": [{"variable": "x", "term": "high"}],
                       "then": "mid"}],
        }
        system = system_from_dict(spec)
        self.assertAlmostEqual(system.evaluate({"x": 10}).output, 5.0,
                               delta=0.05)

    def test_bad_specs_rejected(self):
        with self.assertRaises(ValueError):
            system_from_dict({"type": "tsukamoto", "inputs": [], "rules": []})
        with self.assertRaises(ValueError):
            system_from_dict({"type": "mamdani", "inputs": [], "rules": []})
        with self.assertRaises(ValueError):
            system_from_dict("nope")


if __name__ == "__main__":
    unittest.main()
