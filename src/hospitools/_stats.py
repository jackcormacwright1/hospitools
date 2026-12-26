"""Student's t, for ranges worked out from only a handful of values. One copy, used by every tool that needs it.

Internal: nothing here is part of the public interface.
"""

from __future__ import annotations

import math

import numpy as np


def t_cdf(x: float, df: int) -> float:
    """The chance that a Student's t value with ``df`` degrees of freedom falls below ``x``."""
    if not math.isfinite(x):
        return 1.0 if x > 0 else 0.0
    if df == 1:
        return 0.5 + math.atan(x) / math.pi
    # The area is added up over an angle, not over x itself: with x = sqrt(df) * tan(angle) the curve becomes
    # cos(angle) ** (df - 1), which is gentle from 0 to a right angle however large x is. Added up over x, a very
    # large x put nearly all of the curve inside the first slice, and the answer came out well beyond 1.
    grid = np.linspace(0.0, math.atan(abs(x) / math.sqrt(df)), 4001)
    constant = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    curve = constant * np.cos(grid) ** (df - 1)
    # Simpson's rule: the slices taken in pairs, each pair fitted with a curve and not a straight line
    area = float((curve[0] + curve[-1] + 4 * curve[1:-1:2].sum() + 2 * curve[2:-1:2].sum()) * (grid[1] - grid[0]) / 3)
    return 0.5 + math.copysign(min(area, 0.5), x)  # never past certain, whatever rounding does


def t_quantile(p: float, df: int) -> float:
    """The value a Student's t with ``df`` degrees of freedom falls below with chance ``p``."""
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    low, high = -1e4, 1e4
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if t_cdf(middle, df) < p else (low, middle)
    return (low + high) / 2
