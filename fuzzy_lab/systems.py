"""Built-in example systems and JSON (de)serialisation.

Built-ins
---------
``tip``         Mamdani tip calculator: service + food quality -> tip %.
``fan``         Mamdani fan controller: temperature + humidity -> speed %.
``sugeno-tip``  First-order Sugeno variant of the tip calculator.

JSON format (Mamdani)::

    {
      "name": "tip",
      "type": "mamdani",
      "resolution": 401,
      "method": "centroid",
      "inputs": [
        {"name": "service", "range": [0, 10],
         "terms": {"poor": {"type": "triangular", "params": [0, 0, 5]}}}
      ],
      "output": {"name": "tip", "range": [0, 25], "terms": {...}},
      "rules": [
        {"name": "cheap", "operator": "or",
         "if": [{"variable": "service", "term": "poor"},
                {"variable": "food", "term": "bad", "negated": false}],
         "then": "cheap", "weight": 1.0}
      ]
    }

For ``"type": "sugeno"`` there is no ``output`` variable (an optional
``"output_name"`` string instead) and each rule's ``"then"`` is either a
number (zero-order) or ``{"coeffs": {"service": 1.5}, "constant": 2}``
(first-order).
"""

from __future__ import annotations

import json

from .inference import (Condition, LinearConsequent, MamdaniRule,
                        MamdaniSystem, SugenoRule, SugenoSystem)
from .membership import Triangular
from .variables import FuzzyVariable


def _service_food_inputs():
    service = FuzzyVariable("service", 0, 10, {
        "poor": Triangular(0, 0, 5),
        "average": Triangular(0, 5, 10),
        "excellent": Triangular(5, 10, 10),
    })
    food = FuzzyVariable("food", 0, 10, {
        "bad": Triangular(0, 0, 5),
        "good": Triangular(0, 5, 10),
        "delicious": Triangular(5, 10, 10),
    })
    return service, food


def tip_system():
    """Classic Mamdani tip calculator (service, food -> tip percent)."""
    service, food = _service_food_inputs()
    tip = FuzzyVariable("tip", 0, 25, {
        "cheap": Triangular(0, 0, 12.5),
        "average": Triangular(0, 12.5, 25),
        "generous": Triangular(12.5, 25, 25),
    })
    rules = [
        MamdaniRule(
            [Condition("service", "poor"), Condition("food", "bad")],
            "cheap", operator="or", name="poor service or bad food -> cheap"),
        MamdaniRule(
            [Condition("service", "average")],
            "average", name="average service -> average tip"),
        MamdaniRule(
            [Condition("service", "excellent"),
             Condition("food", "delicious")],
            "generous", operator="or",
            name="excellent service or delicious food -> generous"),
    ]
    return MamdaniSystem([service, food], tip, rules, name="tip")


def fan_system():
    """Mamdani fan controller (temperature, humidity -> speed percent)."""
    temperature = FuzzyVariable("temperature", 0, 40, {
        "cold": Triangular(0, 0, 20),
        "warm": Triangular(10, 20, 30),
        "hot": Triangular(20, 40, 40),
    })
    humidity = FuzzyVariable("humidity", 0, 100, {
        "dry": Triangular(0, 0, 50),
        "comfortable": Triangular(0, 50, 100),
        "humid": Triangular(50, 100, 100),
    })
    speed = FuzzyVariable("speed", 0, 100, {
        "slow": Triangular(0, 0, 50),
        "medium": Triangular(0, 50, 100),
        "fast": Triangular(50, 100, 100),
    })
    rules = [
        MamdaniRule([Condition("temperature", "cold")], "slow",
                    name="cold -> slow"),
        MamdaniRule([Condition("temperature", "warm"),
                     Condition("humidity", "dry")], "medium",
                    operator="and", name="warm and dry -> medium"),
        MamdaniRule([Condition("temperature", "warm"),
                     Condition("humidity", "comfortable")], "medium",
                    operator="and", name="warm and comfortable -> medium"),
        MamdaniRule([Condition("temperature", "warm"),
                     Condition("humidity", "humid")], "fast",
                    operator="and", name="warm and humid -> fast"),
        MamdaniRule([Condition("temperature", "hot")], "fast",
                    name="hot -> fast"),
    ]
    return MamdaniSystem([temperature, humidity], speed, rules, name="fan")


def sugeno_tip_system():
    """First-order Sugeno tip calculator with linear consequents."""
    service, food = _service_food_inputs()
    rules = [
        SugenoRule(
            [Condition("service", "poor"), Condition("food", "bad")],
            LinearConsequent({"service": 0.5, "food": 0.5}, constant=2.0),
            operator="or", name="poor or bad -> small linear tip"),
        SugenoRule(
            [Condition("service", "average")],
            LinearConsequent({"service": 1.0, "food": 0.5}, constant=4.0),
            name="average service -> medium linear tip"),
        SugenoRule(
            [Condition("service", "excellent"),
             Condition("food", "delicious")],
            LinearConsequent({"service": 1.5, "food": 1.0}, constant=5.0),
            operator="or", name="excellent or delicious -> large linear tip"),
    ]
    return SugenoSystem([service, food], rules,
                        output_name="tip", name="sugeno-tip")


BUILTIN_SYSTEMS = {
    "tip": tip_system,
    "fan": fan_system,
    "sugeno-tip": sugeno_tip_system,
}


def get_builtin_system(name):
    if name not in BUILTIN_SYSTEMS:
        raise ValueError(
            "unknown system %r (expected one of %s)"
            % (name, ", ".join(sorted(BUILTIN_SYSTEMS))))
    return BUILTIN_SYSTEMS[name]()


# JSON loading ---------------------------------------------------------------

def _conditions_from(spec):
    if not isinstance(spec, list) or not spec:
        raise ValueError("each rule needs a non-empty 'if' list")
    conditions = []
    for item in spec:
        if not isinstance(item, dict) or "variable" not in item \
                or "term" not in item:
            raise ValueError(
                "each condition needs 'variable' and 'term', got %r" % (item,))
        conditions.append(Condition(
            item["variable"], item["term"],
            negated=bool(item.get("negated", False))))
    return conditions


def system_from_dict(spec):
    """Build a Mamdani or Sugeno system from a parsed JSON dict."""
    if not isinstance(spec, dict):
        raise ValueError("system spec must be a JSON object")
    kind = spec.get("type", "mamdani")
    if kind not in ("mamdani", "sugeno"):
        raise ValueError("system 'type' must be 'mamdani' or 'sugeno', got %r"
                         % (kind,))
    inputs_spec = spec.get("inputs")
    if not isinstance(inputs_spec, list) or not inputs_spec:
        raise ValueError("system spec needs a non-empty 'inputs' list")
    inputs = [FuzzyVariable.from_dict(item) for item in inputs_spec]
    rules_spec = spec.get("rules")
    if not isinstance(rules_spec, list) or not rules_spec:
        raise ValueError("system spec needs a non-empty 'rules' list")
    name = spec.get("name", kind)

    if kind == "mamdani":
        if "output" not in spec:
            raise ValueError("a mamdani system spec needs an 'output' variable")
        output = FuzzyVariable.from_dict(spec["output"])
        rules = []
        for item in rules_spec:
            if not isinstance(item, dict) or "then" not in item:
                raise ValueError("each rule needs a 'then' term, got %r"
                                 % (item,))
            rules.append(MamdaniRule(
                _conditions_from(item.get("if")), item["then"],
                operator=item.get("operator", "and"),
                weight=item.get("weight", 1.0),
                name=item.get("name", "")))
        return MamdaniSystem(
            inputs, output, rules,
            resolution=spec.get("resolution", 401),
            method=spec.get("method", "centroid"), name=name)

    rules = []
    for item in rules_spec:
        if not isinstance(item, dict) or "then" not in item:
            raise ValueError("each rule needs a 'then' consequent, got %r"
                             % (item,))
        then = item["then"]
        if isinstance(then, dict):
            consequent = LinearConsequent(
                then.get("coeffs", {}), constant=then.get("constant", 0.0))
        elif isinstance(then, (int, float)) and not isinstance(then, bool):
            consequent = float(then)
        else:
            raise ValueError(
                "sugeno 'then' must be a number or {coeffs, constant}, got %r"
                % (then,))
        rules.append(SugenoRule(
            _conditions_from(item.get("if")), consequent,
            operator=item.get("operator", "and"),
            weight=item.get("weight", 1.0),
            name=item.get("name", "")))
    return SugenoSystem(inputs, rules,
                        output_name=spec.get("output_name", "output"),
                        name=name)


def load_system(path):
    """Load a system definition from a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        try:
            spec = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid JSON in %s: %s" % (path, exc))
    return system_from_dict(spec)


def system_to_dict(system):
    """Serialise a built system back to the JSON dict format."""
    def rule_dict(rule, then):
        return {
            "name": rule.name,
            "operator": rule.operator,
            "weight": rule.weight,
            "if": [{"variable": c.variable, "term": c.term,
                    "negated": c.negated} for c in rule.conditions],
            "then": then,
        }

    if isinstance(system, MamdaniSystem):
        return {
            "name": system.name,
            "type": "mamdani",
            "resolution": system.resolution,
            "method": system.method,
            "inputs": [var.to_dict() for var in system.inputs.values()],
            "output": system.output.to_dict(),
            "rules": [rule_dict(rule, rule.consequent)
                      for rule in system.rules],
        }
    if isinstance(system, SugenoSystem):
        rules = []
        for rule in system.rules:
            if isinstance(rule.consequent, LinearConsequent):
                then = {"coeffs": dict(rule.consequent.coeffs),
                        "constant": rule.consequent.constant}
            else:
                then = rule.consequent
            rules.append(rule_dict(rule, then))
        return {
            "name": system.name,
            "type": "sugeno",
            "output_name": system.output_name,
            "inputs": [var.to_dict() for var in system.inputs.values()],
            "rules": rules,
        }
    raise ValueError("unsupported system type %r" % type(system).__name__)
