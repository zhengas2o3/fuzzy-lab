"""Tiny ASCII plots for membership curves and aggregated output sets."""

from __future__ import annotations


def ascii_plot(xs, mus, width=61, height=11, marker=None):
    """Render ``mus`` over ``xs`` as a text plot; returns a list of lines.

    ``marker`` optionally draws a ``|`` column at the given x value
    (e.g. the defuzzified output) underneath the curve.
    """
    if len(xs) != len(mus) or len(xs) < 2:
        raise ValueError("xs and mus must have the same length >= 2")
    if width < 10 or height < 3:
        raise ValueError("width must be >= 10 and height >= 3")
    # Resample to exactly `width` columns by nearest sample.
    columns = []
    for col in range(width):
        pos = col * (len(xs) - 1) / (width - 1)
        columns.append(mus[int(round(pos))])
    lines = []
    for row in range(height - 1, -1, -1):
        threshold = row / (height - 1)
        label = "%4.2f |" % threshold
        cells = "".join("*" if mu >= threshold - 1e-12 and mu > 0 else " "
                        for mu in columns)
        lines.append(label + cells.rstrip())
    lines.append("     +" + "-" * width)
    left = "%g" % xs[0]
    right = "%g" % xs[-1]
    axis = left + " " * max(1, width - len(left) - len(right)) + right
    lines.append("      " + axis)
    if marker is not None:
        frac = (marker - xs[0]) / (xs[-1] - xs[0])
        col = min(width - 1, max(0, int(round(frac * (width - 1)))))
        lines.append("      " + " " * col + "|")
        lines.append("      " + " " * col + "%g" % marker)
    return lines
