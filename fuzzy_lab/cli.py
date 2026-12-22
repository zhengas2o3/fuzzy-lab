"""Command-line interface for fuzzy-lab.

Subcommands
-----------
``demo``        Run the built-in tip / fan / Sugeno-tip examples.
``evaluate``    Evaluate a built-in (or JSON-file) system on given inputs.
``membership``  Show degrees and an ASCII plot for one linguistic term,
                or for a stand-alone membership function.
``systems``     List the built-in systems and their inputs/outputs.
"""

from __future__ import annotations

import argparse
import json
import sys

from .inference import MamdaniSystem
from .membership import membership_from_dict
from .plot import ascii_plot
from .systems import BUILTIN_SYSTEMS, get_builtin_system, load_system


def _parse_inputs(pairs):
    inputs = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(
                "input %r must look like name=value (e.g. service=8)" % pair)
        name, _, raw = pair.partition("=")
        name = name.strip()
        if not name:
            raise ValueError("input %r has an empty name" % pair)
        if name in inputs:
            raise ValueError("input %r given twice" % name)
        try:
            inputs[name] = float(raw)
        except ValueError:
            raise ValueError(
                "input %r: %r is not a number" % (name, raw.strip()))
    return inputs


def _load(args):
    if getattr(args, "file", None):
        return load_system(args.file)
    return get_builtin_system(args.system)


def _output_name(system):
    if isinstance(system, MamdaniSystem):
        return system.output.name
    return system.output_name


def _print_firings(result):
    print("  rule firings:")
    for firing in result.firings:
        print("    [%d] strength %.3f  %s"
              % (firing.index, firing.strength, firing.name))


def _print_result(system, result, show_plot=False):
    print("%s = %.4f" % (_output_name(system), result.output))
    _print_firings(result)
    if show_plot and isinstance(system, MamdaniSystem):
        print("  aggregated output set (%s):" % system.output.name)
        for line in ascii_plot(result.xs, result.aggregated,
                               marker=round(result.output, 2)):
            print("  " + line)


def _cmd_demo(args):
    tip = get_builtin_system("tip")
    tip_inputs = {"service": 8.0, "food": 7.0}
    tip_result = tip.evaluate(tip_inputs)
    fan = get_builtin_system("fan")
    fan_inputs = {"temperature": 30.0, "humidity": 70.0}
    fan_result = fan.evaluate(fan_inputs)
    sugeno = get_builtin_system("sugeno-tip")
    sugeno_result = sugeno.evaluate(tip_inputs)

    if args.json:
        print(json.dumps({
            "tip": tip_result.to_dict(),
            "fan": fan_result.to_dict(),
            "sugeno_tip": sugeno_result.to_dict(),
        }, indent=2))
        return 0

    print("Fuzzy logic demo (Mamdani tip calculator)")
    print("  inputs: service=8.0 food=7.0")
    print("  fuzzified service: %s" % _format_degrees(
        tip_result.fuzzified["service"]))
    print("  fuzzified food:    %s" % _format_degrees(
        tip_result.fuzzified["food"]))
    _print_result(tip, tip_result, show_plot=True)
    print()
    print("Fan controller (temperature=30.0, humidity=70.0)")
    _print_result(fan, fan_result)
    print()
    print("Sugeno tip calculator (service=8.0, food=7.0)")
    _print_result(sugeno, sugeno_result)
    return 0


def _format_degrees(degrees):
    return " ".join("%s=%.3f" % (name, degree)
                    for name, degree in degrees.items())


def _cmd_evaluate(args):
    system = _load(args)
    inputs = _parse_inputs(args.input)
    if isinstance(system, MamdaniSystem):
        result = system.evaluate(inputs, method=args.defuzz,
                                 resolution=args.resolution)
    else:
        if args.defuzz or args.resolution:
            raise ValueError(
                "--defuzz/--resolution only apply to Mamdani systems; "
                "%r is Sugeno (weighted average)" % system.name)
        result = system.evaluate(inputs)
    if args.json:
        data = result.to_dict()
        data["system"] = system.name
        data["output_name"] = _output_name(system)
        print(json.dumps(data, indent=2))
    else:
        print("system: %s" % system.name)
        print("inputs: %s" % " ".join(
            "%s=%g" % (k, v) for k, v in inputs.items()))
        for var_name, degrees in result.fuzzified.items():
            print("  fuzzified %s: %s" % (var_name, _format_degrees(degrees)))
        _print_result(system, result, show_plot=args.plot)
    return 0


def _cmd_membership(args):
    if args.type:
        if not args.params:
            raise ValueError("--type needs --params, e.g. --params 0,5,10")
        try:
            params = [float(p) for p in args.params.split(",")]
        except ValueError:
            raise ValueError("--params must be comma-separated numbers, "
                             "got %r" % args.params)
        mf = membership_from_dict({"type": args.type, "params": params})
        low = args.low if args.low is not None else min(params) - 1.0
        high = args.high if args.high is not None else max(params) + 1.0
        if not low < high:
            raise ValueError("--low must be smaller than --high")
        label = "%s(%s)" % (args.type, ", ".join("%g" % p for p in params))
        points = 21
        step = (high - low) / (points - 1)
        xs = [low + i * step for i in range(points)]
        xs[-1] = high
        mus = [mf(x) for x in xs]
        value_degree = mf(args.value) if args.value is not None else None
    else:
        system = _load(args)
        variables = dict(system.inputs)
        if isinstance(system, MamdaniSystem):
            variables[system.output.name] = system.output
        if not args.variable or not args.term:
            raise ValueError(
                "membership needs --variable and --term "
                "(or --type with --params)")
        if args.variable not in variables:
            raise ValueError(
                "system %r has no variable %r (variables: %s)"
                % (system.name, args.variable, ", ".join(sorted(variables))))
        var = variables[args.variable]
        xs, mus = var.sample(args.term, points=21)
        label = "%s IS %s" % (args.variable, args.term)
        value_degree = (var.degree(args.term, args.value)
                        if args.value is not None else None)

    if args.json:
        data = {"term": label, "xs": xs, "degrees": mus}
        if args.value is not None:
            data["value"] = args.value
            data["degree_at_value"] = value_degree
        print(json.dumps(data, indent=2))
        return 0
    print(label)
    if args.value is not None:
        print("  degree at %g: %.4f" % (args.value, value_degree))
    for line in ascii_plot(xs, mus):
        print(line)
    print("samples:")
    for x, mu in zip(xs, mus):
        print("  %8.3f  %.4f" % (x, mu))
    return 0


def _cmd_systems(args):
    rows = []
    for name in sorted(BUILTIN_SYSTEMS):
        system = get_builtin_system(name)
        kind = "mamdani" if isinstance(system, MamdaniSystem) else "sugeno"
        inputs = ", ".join(
            "%s [%g, %g] (%s)" % (var.name, var.low, var.high,
                                  "/".join(var.terms))
            for var in system.inputs.values())
        rows.append({
            "name": name, "type": kind, "inputs": inputs,
            "output": _output_name(system),
            "rules": len(system.rules),
        })
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for row in rows:
            print("%s (%s, %d rules)" % (row["name"], row["type"],
                                         row["rules"]))
            print("  inputs: %s" % row["inputs"])
            print("  output: %s" % row["output"])
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="fuzzy-lab",
        description="Fuzzy logic inference toolkit (Mamdani + Sugeno).")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the built-in examples")
    demo.add_argument("--json", action="store_true", help="JSON output")
    demo.set_defaults(func=_cmd_demo)

    evaluate = sub.add_parser("evaluate", help="evaluate a fuzzy system")
    evaluate.add_argument("--system", default="tip",
                          choices=sorted(BUILTIN_SYSTEMS),
                          help="built-in system (default: tip)")
    evaluate.add_argument("--file", help="load a system from a JSON file")
    evaluate.add_argument("--input", action="append", metavar="NAME=VALUE",
                          help="crisp input, repeatable")
    evaluate.add_argument("--defuzz",
                          choices=["centroid", "bisector", "mom", "som",
                                   "lom"],
                          help="defuzzification method (Mamdani only)")
    evaluate.add_argument("--resolution", type=int,
                          help="output universe samples (Mamdani only)")
    evaluate.add_argument("--plot", action="store_true",
                          help="ASCII-plot the aggregated output set")
    evaluate.add_argument("--json", action="store_true", help="JSON output")
    evaluate.set_defaults(func=_cmd_evaluate)

    membership = sub.add_parser(
        "membership", help="show a term's membership curve")
    membership.add_argument("--system", default="tip",
                            choices=sorted(BUILTIN_SYSTEMS))
    membership.add_argument("--file", help="load a system from a JSON file")
    membership.add_argument("--variable", help="variable name")
    membership.add_argument("--term", help="linguistic term name")
    membership.add_argument("--type", dest="type",
                            choices=["triangular", "trapezoidal", "gaussian",
                                     "gbell", "sigmoid"],
                            help="stand-alone membership function type")
    membership.add_argument("--params",
                            help="comma-separated parameters for --type")
    membership.add_argument("--low", type=float,
                            help="plot range low (with --type)")
    membership.add_argument("--high", type=float,
                            help="plot range high (with --type)")
    membership.add_argument("--value", type=float,
                            help="also report the degree at this value")
    membership.add_argument("--json", action="store_true", help="JSON output")
    membership.set_defaults(func=_cmd_membership)

    systems = sub.add_parser("systems", help="list built-in systems")
    systems.add_argument("--json", action="store_true", help="JSON output")
    systems.set_defaults(func=_cmd_systems)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
