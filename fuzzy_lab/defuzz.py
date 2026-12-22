"""Defuzzification: turn an aggregated fuzzy set into one crisp number.

The aggregated set is given as parallel sequences ``xs`` (the sampled
output universe, strictly increasing) and ``mus`` (degrees in [0, 1]).
"""

from __future__ import annotations

import math


def _validate(xs, mus):
    xs = [float(x) for x in xs]
    mus = [float(mu) for mu in mus]
    if len(xs) != len(mus):
        raise ValueError(
            "xs and mus must have the same length, got %d and %d"
            % (len(xs), len(mus)))
    if len(xs) < 2:
        raise ValueError("need at least 2 sample points, got %d" % len(xs))
    for x in xs:
        if not math.isfinite(x):
            raise ValueError("xs must be finite, got %r" % x)
    for mu in mus:
        if not math.isfinite(mu) or mu < 0.0 or mu > 1.0:
            raise ValueError("degrees must lie in [0, 1], got %r" % mu)
    for left, right in zip(xs, xs[1:]):
        if not left < right:
            raise ValueError("xs must be strictly increasing")
    if sum(mus) <= 0.0:
        raise ValueError("cannot defuzzify an empty set (all degrees are 0)")
    return xs, mus


def centroid(xs, mus):
    """Centre of gravity: ``sum(x * mu) / sum(mu)`` over the samples."""
    xs, mus = _validate(xs, mus)
    return sum(x * mu for x, mu in zip(xs, mus)) / sum(mus)


def bisector(xs, mus):
    """Point that splits the area under the curve into two equal halves.

    Area is accumulated with the trapezoidal rule between samples and
    the crossing point is linearly interpolated inside its segment, so
    a rectangle on [0, 4] bisects exactly at 2.
    """
    xs, mus = _validate(xs, mus)
    segments = [
        0.5 * (mus[i] + mus[i + 1]) * (xs[i + 1] - xs[i])
        for i in range(len(xs) - 1)
    ]
    total = sum(segments)
    if total <= 0.0:
        raise ValueError("cannot defuzzify an empty set (zero area)")
    half = 0.5 * total
    covered = 0.0
    for i, area in enumerate(segments):
        if covered + area >= half:
            if area == 0.0:
                return xs[i]
            # Solve for t in [0, 1] with the trapezoid area up to
            # xs[i] + t*dx equal to (half - covered).  The height varies
            # linearly from mus[i] to mus[i+1], so the area is quadratic
            # in t; fall back to linear interpolation when it is flat.
            dx = xs[i + 1] - xs[i]
            need = half - covered
            a = 0.5 * (mus[i + 1] - mus[i]) * dx
            b = mus[i] * dx
            if abs(a) < 1e-15:
                t = need / b if b else 0.0
            else:
                disc = b * b + 4.0 * a * need
                t = (-b + math.sqrt(max(disc, 0.0))) / (2.0 * a)
            t = min(1.0, max(0.0, t))
            return xs[i] + t * dx
        covered += area
    return xs[-1]  # pragma: no cover - half is always reached


def mean_of_maximum(xs, mus):
    """Mean of the sample points attaining the maximum degree."""
    xs, mus = _validate(xs, mus)
    peak = max(mus)
    winners = [x for x, mu in zip(xs, mus) if mu >= peak - 1e-12]
    return sum(winners) / len(winners)


def smallest_of_maximum(xs, mus):
    """Smallest sample point attaining the maximum degree."""
    xs, mus = _validate(xs, mus)
    peak = max(mus)
    return min(x for x, mu in zip(xs, mus) if mu >= peak - 1e-12)


def largest_of_maximum(xs, mus):
    """Largest sample point attaining the maximum degree."""
    xs, mus = _validate(xs, mus)
    peak = max(mus)
    return max(x for x, mu in zip(xs, mus) if mu >= peak - 1e-12)


METHODS = {
    "centroid": centroid,
    "bisector": bisector,
    "mom": mean_of_maximum,
    "mean_of_maximum": mean_of_maximum,
    "som": smallest_of_maximum,
    "smallest_of_maximum": smallest_of_maximum,
    "lom": largest_of_maximum,
    "largest_of_maximum": largest_of_maximum,
}


def defuzzify(xs, mus, method="centroid"):
    """Defuzzify with a named method (see :data:`METHODS`)."""
    if method not in METHODS:
        raise ValueError(
            "unknown defuzzification method %r (expected one of %s)"
            % (method, ", ".join(sorted(METHODS))))
    return METHODS[method](xs, mus)
