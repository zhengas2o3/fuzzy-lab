import contextlib
import io
import json
import os
import tempfile
import unittest

from fuzzy_lab.cli import main
from fuzzy_lab.plot import ascii_plot
from fuzzy_lab.systems import system_to_dict, tip_system


def run_cli(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), \
            contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestCliDemo(unittest.TestCase):
    def test_demo_text(self):
        code, out, _ = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("tip = 14.7140", out)
        self.assertIn("speed = ", out)
        self.assertIn("aggregated output set", out)
        self.assertIn("rule firings", out)

    def test_demo_json(self):
        code, out, _ = run_cli(["demo", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["tip"]["output"], 14.714, delta=0.01)
        self.assertAlmostEqual(data["sugeno_tip"]["output"], 20.6)
        self.assertEqual(len(data["tip"]["firings"]), 3)


class TestCliEvaluate(unittest.TestCase):
    def test_evaluate_tip(self):
        code, out, _ = run_cli(
            ["evaluate", "--system", "tip",
             "--input", "service=8", "--input", "food=7"])
        self.assertEqual(code, 0)
        self.assertIn("tip = 14.7140", out)
        self.assertIn("excellent=0.600", out)

    def test_evaluate_json_and_defuzz(self):
        code, out, _ = run_cli(
            ["evaluate", "--system", "tip", "--defuzz", "mom",
             "--input", "service=8", "--input", "food=7", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["system"], "tip")
        self.assertEqual(data["method"], "mom")
        self.assertAlmostEqual(data["output"], 22.5, delta=0.1)

    def test_evaluate_fan_and_sugeno(self):
        code, out, _ = run_cli(
            ["evaluate", "--system", "fan",
             "--input", "temperature=30", "--input", "humidity=70"])
        self.assertEqual(code, 0)
        self.assertIn("speed = 80.6204", out)
        code, out, _ = run_cli(
            ["evaluate", "--system", "sugeno-tip",
             "--input", "service=8", "--input", "food=7"])
        self.assertEqual(code, 0)
        self.assertIn("tip = 20.6000", out)

    def test_evaluate_errors_return_2(self):
        cases = [
            ["evaluate", "--system", "tip", "--input", "service=8"],
            ["evaluate", "--system", "tip", "--input", "service=99",
             "--input", "food=7"],
            ["evaluate", "--system", "tip", "--input", "service"],
            ["evaluate", "--system", "tip", "--input", "service=high",
             "--input", "food=7"],
            ["evaluate", "--system", "sugeno-tip", "--defuzz", "mom",
             "--input", "service=8", "--input", "food=7"],
        ]
        for argv in cases:
            code, _, err = run_cli(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("error:", err)

    def test_evaluate_from_json_file(self):
        spec = system_to_dict(tip_system())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tip.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(spec, handle)
            code, out, _ = run_cli(
                ["evaluate", "--file", path,
                 "--input", "service=8", "--input", "food=7"])
        self.assertEqual(code, 0)
        self.assertIn("tip = 14.7140", out)

    def test_evaluate_missing_file(self):
        code, _, err = run_cli(
            ["evaluate", "--file", "/nonexistent/system.json",
             "--input", "service=8"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestCliMembershipAndSystems(unittest.TestCase):
    def test_membership_term(self):
        code, out, _ = run_cli(
            ["membership", "--system", "tip", "--variable", "service",
             "--term", "excellent", "--value", "8"])
        self.assertEqual(code, 0)
        self.assertIn("service IS excellent", out)
        self.assertIn("degree at 8: 0.6000", out)

    def test_membership_standalone(self):
        code, out, _ = run_cli(
            ["membership", "--type", "triangular", "--params", "0,5,10",
             "--low", "0", "--high", "10", "--value", "2.5", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["degree_at_value"], 0.5)
        self.assertEqual(len(data["xs"]), 21)

    def test_membership_errors(self):
        code, _, _ = run_cli(
            ["membership", "--system", "tip", "--variable", "service",
             "--term", "superb"])
        self.assertEqual(code, 2)
        code, _, _ = run_cli(["membership", "--type", "gaussian"])
        self.assertEqual(code, 2)

    def test_systems_listing(self):
        code, out, _ = run_cli(["systems"])
        self.assertEqual(code, 0)
        for name in ("tip", "fan", "sugeno-tip"):
            self.assertIn(name, out)
        code, out, _ = run_cli(["systems", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)), 3)


class TestAsciiPlot(unittest.TestCase):
    def test_plot_shape_and_marker(self):
        xs = [i * 0.5 for i in range(21)]
        mus = [1.0 - abs(x - 5) / 5.0 for x in xs]
        lines = ascii_plot(xs, mus, width=41, height=6, marker=5.0)
        self.assertTrue(any("*" in line for line in lines))
        self.assertTrue(any(line.strip() == "|" for line in lines))
        self.assertIn("5", lines[-1])

    def test_plot_validation(self):
        with self.assertRaises(ValueError):
            ascii_plot([0, 1], [1])
        with self.assertRaises(ValueError):
            ascii_plot([0, 1], [0, 1], width=5)


if __name__ == "__main__":
    unittest.main()
