"""Mamdani and Sugeno fuzzy inference.

A rule antecedent is a list of :class:`Condition` objects combined with
AND (``min``) or OR (``max``); a condition may be negated (NOT, degree
``1 - mu``).  Every evaluation returns a result object carrying the
crisp output plus a per-rule firing report, so it is always possible to
see *why* the system answered the way it did.

Mamdani systems clip each consequent term at the rule's firing strength
(min implication), aggregate with ``max`` over a discretized output
universe, and defuzzify.  Sugeno systems use constant (zero-order) or
linear (first-order) consequents and a firing-strength weighted average.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .defuzz import defuzzify
from .variables import FuzzyVariable


def _check_weight(weight):
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError("rule weight must be a number, got %r" % (weight,))
    weight = float(weight)
    if not math.isfinite(weight) or not 0.0 < weight <= 1.0:
        raise ValueError("rule weight must lie in (0, 1], got %r" % weight)
    return weight


def _check_operator(operator):
    if not isinstance(operator, str):
        raise ValueError("operator must be 'and' or 'or', got %r" % (operator,))
    operator = operator.strip().lower()
    if operator not in ("and", "or"):
        raise ValueError("operator must be 'and' or 'or', got %r" % operator)
    return operator


@dataclass(frozen=True)
class Condition:
    """``variable IS [NOT] term``."""

    variable: str
    term: str
    negated: bool = False

    def describe(self):
        return "%s IS %s%s" % (
            self.variable, "NOT " if self.negated else "", self.term)


def _validate_conditions(conditions, variables):
    conditions = list(conditions)
    if not conditions:
        raise ValueError("a rule needs at least one antecedent condition")
    for cond in conditions:
        if not isinstance(cond, Condition):
            raise ValueError("antecedents must be Condition objects, got %r"
                             % (cond,))
        if cond.variable not in variables:
            raise ValueError(
                "rule refers to unknown input variable %r (inputs: %s)"
                % (cond.variable, ", ".join(sorted(variables))))
        if cond.term not in variables[cond.variable].terms:
            raise ValueError(
                "rule refers to unknown term %r of variable %r (terms: %s)"
                % (cond.term, cond.variable,
                   ", ".join(sorted(variables[cond.variable].terms))))
    return conditions


def _firing_strength(conditions, operator, weight, fuzzified):
    degrees = []
    for cond in conditions:
        degree = fuzzified[cond.variable][cond.term]
        degrees.append(1.0 - degree if cond.negated else degree)
    strength = min(degrees) if operator == "and" else max(degrees)
    return weight * strength


def _prepare_inputs(variables, inputs):
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be a dict {variable: value}")
    missing = [name for name in variables if name not in inputs]
    if missing:
        raise ValueError("missing input(s): %s" % ", ".join(sorted(missing)))
    unknown = [name for name in inputs if name not in variables]
    if unknown:
        raise ValueError(
            "unknown input(s): %s (expected: %s)"
            % (", ".join(sorted(unknown)), ", ".join(sorted(variables))))
    # fuzzify() validates each value against its universe.
    return {name: var.fuzzify(inputs[name]) for name, var in variables.items()}


@dataclass
class RuleFiring:
    """How strongly one rule fired during an evaluation."""

    index: int
    name: str
    strength: float
    consequent: str

    def to_dict(self):
        return {
            "index": self.index,
            "name": self.name,
            "strength": self.strength,
            "consequent": self.consequent,
        }


@dataclass
class MamdaniResult:
    output: float
    method: str
    inputs: dict
    fuzzified: dict
    firings: list
    xs: list = field(default_factory=list)
    aggregated: list = field(default_factory=list)

    def fired_rules(self):
        """Firings with strength > 0, strongest first."""
        return sorted((f for f in self.firings if f.strength > 0),
                      key=lambda f: -f.strength)

    def to_dict(self, include_curve=False):
        data = {
            "output": self.output,
            "method": self.method,
            "inputs": dict(self.inputs),
            "fuzzified": {k: dict(v) for k, v in self.fuzzified.items()},
            "firings": [f.to_dict() for f in self.firings],
        }
        if include_curve:
            data["xs"] = list(self.xs)
            data["aggregated"] = list(self.aggregated)
        return data


@dataclass
class MamdaniRule:
    """IF conditions THEN output IS ``consequent`` (a term name)."""

    conditions: list
    consequent: str
    operator: str = "and"
    weight: float = 1.0
    name: str = ""

    def __post_init__(self):
        self.operator = _check_operator(self.operator)
        self.weight = _check_weight(self.weight)
        if not isinstance(self.consequent, str) or not self.consequent:
            raise ValueError("consequent must be an output term name")

    def describe(self, output_name="output"):
        joiner = " %s " % self.operator.upper()
        return "IF %s THEN %s IS %s" % (
            joiner.join(c.describe() for c in self.conditions),
            output_name, self.consequent)


class MamdaniSystem:
    """Single-output Mamdani fuzzy inference system."""

    def __init__(self, inputs, output, rules, resolution=401,
                 method="centroid", name="mamdani"):
        self.name = name
        self.inputs = {}
        for var in inputs:
            if not isinstance(var, FuzzyVariable):
                raise ValueError("inputs must be FuzzyVariable objects")
            if var.name in self.inputs:
                raise ValueError("duplicate input variable %r" % var.name)
            if not var.terms:
                raise ValueError("input variable %r has no terms" % var.name)
            self.inputs[var.name] = var
        if not self.inputs:
            raise ValueError("a system needs at least one input variable")
        if not isinstance(output, FuzzyVariable):
            raise ValueError("output must be a FuzzyVariable")
        if not output.terms:
            raise ValueError("output variable %r has no terms" % output.name)
        self.output = output
        self.rules = list(rules)
        if not self.rules:
            raise ValueError("a system needs at least one rule")
        for rule in self.rules:
            if not isinstance(rule, MamdaniRule):
                raise ValueError("rules must be MamdaniRule objects")
            _validate_conditions(rule.conditions, self.inputs)
            if rule.consequent not in output.terms:
                raise ValueError(
                    "rule consequent %r is not a term of output %r (terms: %s)"
                    % (rule.consequent, output.name,
                       ", ".join(sorted(output.terms))))
        self.resolution = self._check_resolution(resolution)
        # Validate the method name up front (defuzzify raises on unknown).
        defuzzify([0.0, 1.0], [1.0, 1.0], method)
        self.method = method

    @staticmethod
    def _check_resolution(resolution):
        if isinstance(resolution, bool) or not isinstance(resolution, int):
            raise ValueError("resolution must be an integer, got %r"
                             % (resolution,))
        if resolution < 11:
            raise ValueError("resolution must be at least 11, got %d"
                             % resolution)
        return resolution

    def evaluate(self, inputs, method=None, resolution=None):
        """Run inference; returns a :class:`MamdaniResult`.

        Raises ``ValueError`` if no rule fires (the aggregated output
        set is empty), which usually means the rule base has a gap.
        """
        method = method or self.method
        resolution = (self.resolution if resolution is None
                      else self._check_resolution(resolution))
        fuzzified = _prepare_inputs(self.inputs, inputs)

        firings = []
        strengths = []
        for index, rule in enumerate(self.rules):
            strength = _firing_strength(
                rule.conditions, rule.operator, rule.weight, fuzzified)
            strengths.append(strength)
            firings.append(RuleFiring(
                index=index,
                name=rule.name or rule.describe(self.output.name),
                strength=strength,
                consequent=rule.consequent,
            ))

        low, high = self.output.low, self.output.high
        step = (high - low) / (resolution - 1)
        xs = [low + i * step for i in range(resolution)]
        xs[-1] = high
        aggregated = [0.0] * resolution
        for rule, strength in zip(self.rules, strengths):
            if strength <= 0.0:
                continue
            mf = self.output.terms[rule.consequent]
            for i, x in enumerate(xs):
                clipped = min(strength, mf(x))  # min implication
                if clipped > aggregated[i]:     # max aggregation
                    aggregated[i] = clipped
        if max(aggregated) <= 0.0:
            raise ValueError(
                "no rule fired for inputs %r; the rule base does not cover "
                "this region of the input space" % (inputs,))
        value = defuzzify(xs, aggregated, method)
        return MamdaniResult(
            output=value, method=method, inputs=dict(inputs),
            fuzzified=fuzzified, firings=firings,
            xs=xs, aggregated=aggregated)


@dataclass(frozen=True)
class LinearConsequent:
    """First-order Sugeno consequent: ``constant + sum(coeff * input)``."""

    coeffs: dict
    constant: float = 0.0

    def __post_init__(self):
        if not isinstance(self.coeffs, dict):
            raise ValueError("coeffs must be a dict {variable: coefficient}")
        cleaned = {}
        for name, coeff in self.coeffs.items():
            if isinstance(coeff, bool) or not isinstance(coeff, (int, float)):
                raise ValueError("coefficient for %r must be a number" % name)
            if not math.isfinite(float(coeff)):
                raise ValueError("coefficient for %r must be finite" % name)
            cleaned[name] = float(coeff)
        if isinstance(self.constant, bool) or not isinstance(
                self.constant, (int, float)):
            raise ValueError("constant must be a number")
        if not math.isfinite(float(self.constant)):
            raise ValueError("constant must be finite")
        object.__setattr__(self, "coeffs", cleaned)
        object.__setattr__(self, "constant", float(self.constant))

    def value(self, inputs):
        total = self.constant
        for name, coeff in self.coeffs.items():
            total += coeff * float(inputs[name])
        return total

    def describe(self):
        parts = ["%g*%s" % (coeff, name)
                 for name, coeff in sorted(self.coeffs.items())]
        if self.constant or not parts:
            parts.append("%g" % self.constant)
        return " + ".join(parts)


@dataclass
class SugenoRule:
    """IF conditions THEN output = constant or linear function of inputs."""

    conditions: list
    consequent: object  # float (zero-order) or LinearConsequent
    operator: str = "and"
    weight: float = 1.0
    name: str = ""

    def __post_init__(self):
        self.operator = _check_operator(self.operator)
        self.weight = _check_weight(self.weight)
        if isinstance(self.consequent, bool):
            raise ValueError("consequent must be a number or LinearConsequent")
        if isinstance(self.consequent, (int, float)):
            if not math.isfinite(float(self.consequent)):
                raise ValueError("consequent constant must be finite")
            self.consequent = float(self.consequent)
        elif not isinstance(self.consequent, LinearConsequent):
            raise ValueError(
                "consequent must be a number or LinearConsequent, got %r"
                % (self.consequent,))

    def consequent_value(self, inputs):
        if isinstance(self.consequent, LinearConsequent):
            return self.consequent.value(inputs)
        return self.consequent

    def describe(self, output_name="output"):
        joiner = " %s " % self.operator.upper()
        if isinstance(self.consequent, LinearConsequent):
            rhs = self.consequent.describe()
        else:
            rhs = "%g" % self.consequent
        return "IF %s THEN %s = %s" % (
            joiner.join(c.describe() for c in self.conditions),
            output_name, rhs)


@dataclass
class SugenoResult:
    output: float
    inputs: dict
    fuzzified: dict
    firings: list
    consequent_values: list

    def fired_rules(self):
        return sorted((f for f in self.firings if f.strength > 0),
                      key=lambda f: -f.strength)

    def to_dict(self):
        return {
            "output": self.output,
            "method": "weighted_average",
            "inputs": dict(self.inputs),
            "fuzzified": {k: dict(v) for k, v in self.fuzzified.items()},
            "firings": [f.to_dict() for f in self.firings],
            "consequent_values": list(self.consequent_values),
        }


class SugenoSystem:
    """Sugeno (Takagi–Sugeno) system with weighted-average output."""

    def __init__(self, inputs, rules, output_name="output", name="sugeno"):
        self.name = name
        self.output_name = output_name
        self.inputs = {}
        for var in inputs:
            if not isinstance(var, FuzzyVariable):
                raise ValueError("inputs must be FuzzyVariable objects")
            if var.name in self.inputs:
                raise ValueError("duplicate input variable %r" % var.name)
            if not var.terms:
                raise ValueError("input variable %r has no terms" % var.name)
            self.inputs[var.name] = var
        if not self.inputs:
            raise ValueError("a system needs at least one input variable")
        self.rules = list(rules)
        if not self.rules:
            raise ValueError("a system needs at least one rule")
        for rule in self.rules:
            if not isinstance(rule, SugenoRule):
                raise ValueError("rules must be SugenoRule objects")
            _validate_conditions(rule.conditions, self.inputs)
            if isinstance(rule.consequent, LinearConsequent):
                for var_name in rule.consequent.coeffs:
                    if var_name not in self.inputs:
                        raise ValueError(
                            "linear consequent refers to unknown input %r"
                            % var_name)

    def evaluate(self, inputs):
        fuzzified = _prepare_inputs(self.inputs, inputs)
        firings = []
        values = []
        numerator = 0.0
        denominator = 0.0
        for index, rule in enumerate(self.rules):
            strength = _firing_strength(
                rule.conditions, rule.operator, rule.weight, fuzzified)
            value = rule.consequent_value(inputs)
            values.append(value)
            firings.append(RuleFiring(
                index=index,
                name=rule.name or rule.describe(self.output_name),
                strength=strength,
                consequent=("%g" % value),
            ))
            numerator += strength * value
            denominator += strength
        if denominator <= 0.0:
            raise ValueError(
                "no rule fired for inputs %r; the rule base does not cover "
                "this region of the input space" % (inputs,))
        return SugenoResult(
            output=numerator / denominator, inputs=dict(inputs),
            fuzzified=fuzzified, firings=firings, consequent_values=values)
