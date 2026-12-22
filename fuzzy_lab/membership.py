"""Membership functions for fuzzy sets.

Each membership function maps a crisp value ``x`` to a degree of
membership in ``[0, 1]``.  Functions are provided both as small callable
classes (handy to store in a :class:`~fuzzy_lab.variables.FuzzyVariable`)
and as plain functions taking ``x`` first.

All parameters are validated eagerly: malformed shapes raise
``ValueError`` with a message naming the offending parameter, rather
than silently producing nonsense degrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _finite(name, value):
    """Return ``value`` as a float, rejecting bools and non-finite numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a number, got %r" % (name, value))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return value


class MembershipFunction:
    """Base class for membership functions."""

    kind = "membership"

    def __call__(self, x):  # pragma: no cover - overridden
        raise NotImplementedError

    @property
    def params(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def to_dict(self):
        return {"type": self.kind, "params": list(self.params)}

    def __repr__(self):
        args = ", ".join(repr(p) for p in self.params)
        return "%s(%s)" % (type(self).__name__, args)


@dataclass(frozen=True)
class Triangular(MembershipFunction):
    """Triangular membership function with feet ``a``/``c`` and peak ``b``.

    Requires ``a <= b <= c`` and ``a < c``.  ``a == b`` gives a left
    shoulder (degree 1 for ``x <= b``) and ``b == c`` a right shoulder
    (degree 1 for ``x >= b``), which is how terms such as "poor" or
    "excellent" at the edge of a universe are usually drawn.
    """

    a: float
    b: float
    c: float
    kind = "triangular"

    def __post_init__(self):
        a, b, c = (_finite("a", self.a), _finite("b", self.b),
                   _finite("c", self.c))
        if not a <= b <= c:
            raise ValueError(
                "triangular requires a <= b <= c, got a=%r, b=%r, c=%r"
                % (a, b, c))
        if a == c:
            raise ValueError("triangular requires a < c, got a == c == %r" % a)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)

    @property
    def params(self):
        return (self.a, self.b, self.c)

    def __call__(self, x):
        x = _finite("x", x)
        if x <= self.a:
            return 1.0 if self.a == self.b else 0.0
        if x >= self.c:
            return 1.0 if self.b == self.c else 0.0
        if x < self.b:
            return (x - self.a) / (self.b - self.a)
        if x > self.b:
            return (self.c - x) / (self.c - self.b)
        return 1.0


@dataclass(frozen=True)
class Trapezoidal(MembershipFunction):
    """Trapezoidal membership function: rises ``a``->``b``, flat ``b``..``c``,
    falls ``c``->``d``.  Requires ``a <= b <= c <= d`` and ``a < d``.
    ``a == b`` / ``c == d`` give left / right shoulders (degree 1 beyond
    the flat top on that side)."""

    a: float
    b: float
    c: float
    d: float
    kind = "trapezoidal"

    def __post_init__(self):
        a, b, c, d = (_finite("a", self.a), _finite("b", self.b),
                      _finite("c", self.c), _finite("d", self.d))
        if not a <= b <= c <= d:
            raise ValueError(
                "trapezoidal requires a <= b <= c <= d, got %r, %r, %r, %r"
                % (a, b, c, d))
        if a == d:
            raise ValueError("trapezoidal requires a < d, got a == d == %r" % a)
        for name, value in (("a", a), ("b", b), ("c", c), ("d", d)):
            object.__setattr__(self, name, value)

    @property
    def params(self):
        return (self.a, self.b, self.c, self.d)

    def __call__(self, x):
        x = _finite("x", x)
        if x < self.a:
            return 1.0 if self.a == self.b else 0.0
        if x > self.d:
            return 1.0 if self.c == self.d else 0.0
        if self.b <= x <= self.c:
            return 1.0
        if x < self.b:
            return (x - self.a) / (self.b - self.a)
        return (self.d - x) / (self.d - self.c)


@dataclass(frozen=True)
class Gaussian(MembershipFunction):
    """Gaussian membership function ``exp(-(x-center)^2 / (2 sigma^2))``."""

    center: float
    sigma: float
    kind = "gaussian"

    def __post_init__(self):
        center = _finite("center", self.center)
        sigma = _finite("sigma", self.sigma)
        if sigma <= 0:
            raise ValueError("gaussian requires sigma > 0, got %r" % sigma)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "sigma", sigma)

    @property
    def params(self):
        return (self.center, self.sigma)

    def __call__(self, x):
        x = _finite("x", x)
        z = (x - self.center) / self.sigma
        return math.exp(-0.5 * z * z)


@dataclass(frozen=True)
class GeneralizedBell(MembershipFunction):
    """Generalized bell ``1 / (1 + |(x-c)/a|^(2b))``.

    ``a`` controls the width (degree 0.5 at ``c +/- a``), ``b`` the slope
    at the crossover points and ``c`` the centre.  Requires ``a > 0``
    and ``b > 0``.
    """

    a: float
    b: float
    c: float
    kind = "gbell"

    def __post_init__(self):
        a, b, c = (_finite("a", self.a), _finite("b", self.b),
                   _finite("c", self.c))
        if a <= 0:
            raise ValueError("gbell requires a > 0, got %r" % a)
        if b <= 0:
            raise ValueError("gbell requires b > 0, got %r" % b)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)

    @property
    def params(self):
        return (self.a, self.b, self.c)

    def __call__(self, x):
        x = _finite("x", x)
        return 1.0 / (1.0 + abs((x - self.c) / self.a) ** (2.0 * self.b))


@dataclass(frozen=True)
class Sigmoid(MembershipFunction):
    """Sigmoid membership function ``1 / (1 + exp(-a (x-c)))``.

    ``c`` is the crossover point (degree 0.5); a positive ``a`` opens to
    the right ("large"), a negative ``a`` to the left ("small").
    Requires ``a != 0``.
    """

    a: float
    c: float
    kind = "sigmoid"

    def __post_init__(self):
        a, c = _finite("a", self.a), _finite("c", self.c)
        if a == 0:
            raise ValueError("sigmoid requires a != 0")
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "c", c)

    @property
    def params(self):
        return (self.a, self.c)

    def __call__(self, x):
        x = _finite("x", x)
        z = self.a * (x - self.c)
        # Branch on the sign so exp() never overflows for large |z|.
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)


# Plain-function conveniences -------------------------------------------------

def triangular(x, a, b, c):
    """Degree of ``x`` in the triangular set ``(a, b, c)``."""
    return Triangular(a, b, c)(x)


def trapezoidal(x, a, b, c, d):
    """Degree of ``x`` in the trapezoidal set ``(a, b, c, d)``."""
    return Trapezoidal(a, b, c, d)(x)


def gaussian(x, center, sigma):
    """Degree of ``x`` in the Gaussian set ``(center, sigma)``."""
    return Gaussian(center, sigma)(x)


def gbell(x, a, b, c):
    """Degree of ``x`` in the generalized-bell set ``(a, b, c)``."""
    return GeneralizedBell(a, b, c)(x)


def sigmoid(x, a, c):
    """Degree of ``x`` in the sigmoid set ``(a, c)``."""
    return Sigmoid(a, c)(x)


_KINDS = {
    "triangular": Triangular,
    "trapezoidal": Trapezoidal,
    "gaussian": Gaussian,
    "gbell": GeneralizedBell,
    "generalized_bell": GeneralizedBell,
    "sigmoid": Sigmoid,
}


def membership_from_dict(spec):
    """Build a membership function from ``{"type": ..., "params": [...]}``."""
    if not isinstance(spec, dict):
        raise ValueError("membership spec must be an object, got %r" % (spec,))
    kind = spec.get("type")
    if kind not in _KINDS:
        raise ValueError(
            "unknown membership type %r (expected one of %s)"
            % (kind, ", ".join(sorted(_KINDS))))
    params = spec.get("params")
    if not isinstance(params, (list, tuple)):
        raise ValueError("membership %r needs a 'params' list" % kind)
    try:
        return _KINDS[kind](*params)
    except TypeError as exc:
        raise ValueError("bad params for %s membership: %s" % (kind, exc))
