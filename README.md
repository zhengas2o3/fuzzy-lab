# fuzzy-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)

A zero-dependency fuzzy logic inference toolkit for Python. `fuzzy-lab`
implements the classic fuzzy-control toolbox — membership functions,
linguistic variables, Mamdani and Sugeno (Takagi–Sugeno) inference,
and several defuzzification methods — using nothing but the Python
standard library. Every evaluation comes with a per-rule firing-strength
report, so you can always see *why* a system produced the number it did,
which makes the package equally suited to teaching, prototyping fuzzy
controllers, and embedding in environments where installing NumPy or
scikit-fuzzy is not an option.

## Features

- **Membership functions** — triangular, trapezoidal, Gaussian,
  generalized bell, and sigmoid, as callable classes and plain
  functions, with eager parameter validation (ordering, positive
  widths, finite values) and shoulder terms at universe edges.
- **Linguistic variables** — a universe of discourse plus named terms;
  `fuzzify()` turns a crisp value into per-term degrees and rejects
  out-of-universe inputs instead of silently saturating.
- **Mamdani inference** — multi-variable rules with AND (`min`) / OR
  (`max`) antecedents, optional NOT, per-rule weights, min implication
  (clipping), max aggregation over a configurable-resolution output
  universe, and a clear error when no rule fires.
- **Sugeno inference** — zero-order (constant) and first-order (linear
  in the inputs) consequents with firing-strength weighted-average
  output.
- **Defuzzification** — centroid, bisector (trapezoidal area, linearly
  interpolated), mean / smallest / largest of maximum.
- **Firing reports** — every result lists each rule's strength and
  consequent; `fired_rules()` returns the active rules strongest-first.
- **Built-in example systems** — a Mamdani tip calculator
  (service + food quality → tip %), a fan controller
  (temperature + humidity → speed %), and a first-order Sugeno tip
  calculator.
- **JSON system definitions** — load your own Mamdani or Sugeno system
  from a JSON file (and serialise built systems back), no code needed.
- **CLI with ASCII plots and JSON output** — `demo`, `evaluate`,
  `membership`, and `systems` subcommands; the aggregated output set
  can be plotted in the terminal with the defuzzified value marked.
- **Zero third-party dependencies**, Python ≥ 3.9, fully unit-tested
  (98 tests, including hand-verified reference values: membership
  degrees at knots and midpoints, centroid/bisector of symmetric and
  rectangular sets, single-rule Mamdani outputs, Sugeno weighted
  averages computed by hand, and tip monotonicity in service quality).

## Installation

```bash
git clone https://github.com/zhengas2o3/fuzzy-lab.git
cd fuzzy-lab
pip install .
```

Or simply run it from the source tree — there is nothing to install:

```bash
python3 -m fuzzy_lab demo
```

## Quickstart

### Command line

Run the built-in demo. The tip calculator rates service 8/10 and food
7/10; the "generous" rule fires at 0.6 and the "average" rule at 0.4,
and the centroid of the aggregated output set is a 14.71% tip:

```bash
$ fuzzy-lab demo
Fuzzy logic demo (Mamdani tip calculator)
  inputs: service=8.0 food=7.0
  fuzzified service: poor=0.000 average=0.400 excellent=0.600
  fuzzified food:    bad=0.000 good=0.600 delicious=0.400
tip = 14.7140
  rule firings:
    [0] strength 0.000  poor service or bad food -> cheap
    [1] strength 0.400  average service -> average tip
    [2] strength 0.600  excellent service or delicious food -> generous
  aggregated output set (tip):
  1.00 |
  0.90 |
  0.80 |
  0.70 |
  0.60 |                                                *************
  0.50 |                                             ****************
  0.40 |            *************************************************
  0.30 |         ****************************************************
  0.20 |      *******************************************************
  0.10 |   **********************************************************
  0.00 | ************************************************************
       +-------------------------------------------------------------
        0                                                          25
                                           |
                                           14.71

Fan controller (temperature=30.0, humidity=70.0)
speed = 80.6204
  rule firings:
    [0] strength 0.000  cold -> slow
    [1] strength 0.000  warm and dry -> medium
    [2] strength 0.000  warm and comfortable -> medium
    [3] strength 0.000  warm and humid -> fast
    [4] strength 0.500  hot -> fast

Sugeno tip calculator (service=8.0, food=7.0)
tip = 20.6000
  rule firings:
    [0] strength 0.000  poor or bad -> small linear tip
    [1] strength 0.400  average service -> medium linear tip
    [2] strength 0.600  excellent or delicious -> large linear tip
```

Evaluate a built-in system on your own inputs, optionally with a
different defuzzifier, an ASCII plot, or JSON output:

```bash
$ fuzzy-lab evaluate --system fan --input temperature=30 --input humidity=70
system: fan
inputs: temperature=30 humidity=70
  fuzzified temperature: cold=0.000 warm=0.000 hot=0.500
  fuzzified humidity: dry=0.000 comfortable=0.600 humid=0.400
speed = 80.6204
  rule firings:
    [0] strength 0.000  cold -> slow
    [1] strength 0.000  warm and dry -> medium
    [2] strength 0.000  warm and comfortable -> medium
    [3] strength 0.000  warm and humid -> fast
    [4] strength 0.500  hot -> fast

$ fuzzy-lab evaluate --system tip --input service=8 --input food=7 --defuzz mom
# tip = 22.5000  (mean of the maximum plateau of the aggregated set)

$ fuzzy-lab membership --system tip --variable service --term excellent --value 8
# service IS excellent, degree at 8: 0.6000, plus an ASCII curve

$ fuzzy-lab membership --type gaussian --params 5,2 --value 7
# stand-alone membership function, degree at 7: exp(-0.5) ~= 0.6065

$ fuzzy-lab systems          # list built-in systems
$ fuzzy-lab demo --json      # machine-readable results
```

### Python API

```python
from fuzzy_lab import (Condition, FuzzyVariable, MamdaniRule, MamdaniSystem,
                       Triangular, tip_system)

result = tip_system().evaluate({"service": 8, "food": 7})
print(round(result.output, 4))
for firing in result.fired_rules():
    print(firing.strength, firing.name)
# 14.714
# 0.6 excellent service or delicious food -> generous
# 0.4 average service -> average tip

# Build your own system:
temperature = FuzzyVariable("temperature", 0, 40, {
    "cold": Triangular(0, 0, 20),
    "hot": Triangular(20, 40, 40),
})
speed = FuzzyVariable("speed", 0, 100, {
    "slow": Triangular(0, 0, 50),
    "fast": Triangular(50, 100, 100),
})
fan = MamdaniSystem([temperature], speed, [
    MamdaniRule([Condition("temperature", "cold")], "slow"),
    MamdaniRule([Condition("temperature", "hot")], "fast"),
])
print(round(fan.evaluate({"temperature": 35}).output, 2))  # 82.57
```

Sugeno systems use constant or linear consequents:

```python
from fuzzy_lab import Condition, LinearConsequent, SugenoRule, SugenoSystem
from fuzzy_lab import FuzzyVariable, Triangular

x = FuzzyVariable("x", 0, 10, {
    "low": Triangular(0, 0, 10),
    "high": Triangular(0, 10, 10),
})
system = SugenoSystem([x], [
    SugenoRule([Condition("x", "low")], 0.0),
    SugenoRule([Condition("x", "high")],
               LinearConsequent({"x": 2.0}, constant=1.0)),
])
# x=5: both rules fire at 0.5, linear consequent is 11 -> output 5.5
print(system.evaluate({"x": 5}).output)
```

### Custom systems from JSON

```json
{
  "name": "tip",
  "type": "mamdani",
  "resolution": 401,
  "method": "centroid",
  "inputs": [
    {"name": "service", "range": [0, 10],
     "terms": {"poor": {"type": "triangular", "params": [0, 0, 5]},
               "excellent": {"type": "triangular", "params": [5, 10, 10]}}}
  ],
  "output": {"name": "tip", "range": [0, 25],
             "terms": {"cheap": {"type": "triangular", "params": [0, 0, 12.5]},
                       "generous": {"type": "triangular", "params": [12.5, 25, 25]}}},
  "rules": [
    {"if": [{"variable": "service", "term": "poor"}], "then": "cheap"},
    {"if": [{"variable": "service", "term": "excellent"}], "then": "generous"}
  ]
}
```

```bash
fuzzy-lab evaluate --file tip.json --input service=8
```

For `"type": "sugeno"`, omit `output` and give each rule a numeric
`then` (zero-order) or `{"coeffs": {...}, "constant": ...}`
(first-order). Conditions accept `"negated": true`, rules accept
`"operator": "or"` and `"weight"`.

## How it works

1. **Fuzzify** each crisp input against its variable's terms.
2. **Fire** each rule: AND is `min`, OR is `max`, NOT is `1 - mu`,
   scaled by the rule weight.
3. **Implicate and aggregate** (Mamdani): clip each consequent term at
   its rule's firing strength and take the pointwise maximum over a
   discretized output universe (401 samples by default).
4. **Defuzzify** the aggregated set (centroid by default), or, for
   Sugeno systems, take the firing-strength weighted average of the
   constant/linear consequents.

## Project structure

```
fuzzy-lab/
├── fuzzy_lab/
│   ├── __init__.py     # public API
│   ├── __main__.py     # python3 -m fuzzy_lab
│   ├── membership.py   # triangular / trapezoidal / Gaussian / gbell / sigmoid
│   ├── variables.py    # FuzzyVariable (universe + linguistic terms)
│   ├── defuzz.py       # centroid / bisector / mean-of-maximum / ...
│   ├── inference.py    # Condition, Mamdani & Sugeno systems, firing reports
│   ├── systems.py      # built-in tip / fan / sugeno-tip, JSON load/save
│   ├── plot.py         # ASCII plots
│   └── cli.py          # demo / evaluate / membership / systems
├── tests/              # 98 unittest tests
├── pyproject.toml
├── LICENSE
└── README.md
```

## Development

```bash
python3 -m unittest discover -s tests   # run the test suite
python3 -m fuzzy_lab demo               # run the demo from the source tree
```

## Roadmap

- [ ] Tsukamoto inference and product implication / sum aggregation options
- [ ] Multi-output Mamdani systems
- [ ] Antecedent expression trees (mixed AND/OR/NOT in one rule)
- [ ] Membership-function parameter tuning helpers (grid / gradient-free)
- [ ] Optional plotting export (SVG) for aggregated output sets

## License

MIT — see [LICENSE](LICENSE).
