"""Linguistic variables: a universe of discourse plus named fuzzy terms."""

from __future__ import annotations

import math

from .membership import MembershipFunction, membership_from_dict


class FuzzyVariable:
    """A linguistic variable such as ``service`` on the universe [0, 10].

    Terms are added with :meth:`add_term` (or passed as a mapping) and a
    crisp value is turned into per-term degrees with :meth:`fuzzify`.
    Values outside the universe are rejected with ``ValueError`` so a
    typo in an input cannot silently saturate a shoulder term.
    """

    def __init__(self, name, low, high, terms=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("variable name must be a non-empty string")
        for label, value in (("low", low), ("high", high)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    "%s bound of %r must be a number, got %r"
                    % (label, name, value))
            if not math.isfinite(float(value)):
                raise ValueError(
                    "%s bound of %r must be finite, got %r" % (label, name, value))
        if not float(low) < float(high):
            raise ValueError(
                "variable %r requires low < high, got [%r, %r]"
                % (name, low, high))
        self.name = name
        self.low = float(low)
        self.high = float(high)
        self.terms = {}
        if terms:
            for term_name, mf in terms.items():
                self.add_term(term_name, mf)

    def add_term(self, term_name, mf):
        """Add (or replace) a linguistic term; returns ``self`` for chaining."""
        if not isinstance(term_name, str) or not term_name.strip():
            raise ValueError("term name must be a non-empty string")
        if not isinstance(mf, MembershipFunction):
            raise ValueError(
                "term %r of %r must be a MembershipFunction, got %r"
                % (term_name, self.name, mf))
        self.terms[term_name] = mf
        return self

    def _check_value(self, x):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(
                "value for %r must be a number, got %r" % (self.name, x))
        x = float(x)
        if not math.isfinite(x):
            raise ValueError("value for %r must be finite, got %r"
                             % (self.name, x))
        if x < self.low or x > self.high:
            raise ValueError(
                "value %r for %r is outside its universe [%g, %g]"
                % (x, self.name, self.low, self.high))
        return x

    def degree(self, term_name, x):
        """Degree to which crisp ``x`` belongs to ``term_name``."""
        if term_name not in self.terms:
            raise ValueError(
                "variable %r has no term %r (terms: %s)"
                % (self.name, term_name, ", ".join(sorted(self.terms)) or "none"))
        return self.terms[term_name](self._check_value(x))

    def fuzzify(self, x):
        """Return ``{term: degree}`` for every term of this variable."""
        x = self._check_value(x)
        return {name: mf(x) for name, mf in self.terms.items()}

    def sample(self, term_name, points=21):
        """Return ``(xs, degrees)`` sampling one term across the universe."""
        if term_name not in self.terms:
            raise ValueError(
                "variable %r has no term %r (terms: %s)"
                % (self.name, term_name, ", ".join(sorted(self.terms)) or "none"))
        if isinstance(points, bool) or not isinstance(points, int) or points < 2:
            raise ValueError("points must be an integer >= 2, got %r" % (points,))
        step = (self.high - self.low) / (points - 1)
        xs = [self.low + i * step for i in range(points)]
        xs[-1] = self.high
        mf = self.terms[term_name]
        return xs, [mf(x) for x in xs]

    def to_dict(self):
        return {
            "name": self.name,
            "range": [self.low, self.high],
            "terms": {name: mf.to_dict() for name, mf in self.terms.items()},
        }

    @classmethod
    def from_dict(cls, spec):
        if not isinstance(spec, dict):
            raise ValueError("variable spec must be an object, got %r" % (spec,))
        try:
            name = spec["name"]
            low, high = spec["range"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "variable spec needs 'name' and 'range': [low, high] (%s)" % exc)
        var = cls(name, low, high)
        terms = spec.get("terms", {})
        if not isinstance(terms, dict):
            raise ValueError("'terms' of variable %r must be an object" % name)
        for term_name, mf_spec in terms.items():
            var.add_term(term_name, membership_from_dict(mf_spec))
        return var

    def __repr__(self):
        return "FuzzyVariable(%r, %g, %g, terms=%s)" % (
            self.name, self.low, self.high, sorted(self.terms))
