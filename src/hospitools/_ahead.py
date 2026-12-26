"""What ``impact`` and ``trajectory`` share: a table laid out as a series, and Student's t for small numbers of tests.

Internal: nothing here is part of the public interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hospitools.columns import ColumnError
from hospitools.forecast import (
    _HOW,
    _MIN_TRAIN,
    _SEASON,
    _SIMPLEST_FIRST,
    _STEP,
    _UNIT,
    _CLEAR_MARGIN,
    _read_drivers,
    _resolve_holidays,
    _resolve_methods,
    _run,
    _to_series,
)

_MOST_TESTS = 8  # earlier forecasts compared with what happened, at most
RECENT = {"h": 168, "D": 28, "W": 4}  # the steps that make up "the recent level": four weeks, or one week of hours


@dataclass
class Series:
    """A caller's table laid out as a regular series, with what is needed to forecast it."""

    y: np.ndarray
    dates: pd.DatetimeIndex
    freq: str
    how: str
    label: str
    is_flow: bool  # counts and sums add up over time; averages and balances do not
    never_negative: bool
    info: dict

    @property
    def unit(self) -> str:
        return _UNIT[self.freq]

    @property
    def step(self) -> pd.Timedelta:
        return _STEP[self.freq]


def read_series(table, when, value, how, freq, name, period_start, period_end) -> Series:
    """Lay the table out by hour, day or week, exactly as ``forecast`` does."""
    if freq not in _SEASON:
        raise ValueError("freq must be 'h' (hourly), 'D' (daily) or 'W' (weekly)")
    how = how or ("sum" if value else "count")
    if how not in _HOW:
        raise ValueError(f"how must be one of {list(_HOW)}")
    if how != "count" and not value:
        raise ValueError(f"how={how!r} needs a value column")
    series, info = _to_series(table, when, value if how != "count" else None, how, freq, period_start, period_end)
    y = series.to_numpy()
    if np.isnan(y).any():
        raise ColumnError("no row with a value falls inside the period, so there is nothing to work with")
    is_flow = how in ("count", "sum")
    unit = _UNIT[freq]
    label = name or {"count": "rows", "sum": value, "mean": f"average {value}", "last": value}[how]
    label = f"{label} per {unit}" if is_flow else f"{label} ({unit} by {unit})"
    return Series(y, series.index, freq, how, label, is_flow, bool((y >= 0).all()), info)


def context(series: Series, history: pd.DatetimeIndex, ahead: pd.DatetimeIndex, holidays, drivers, drivers_when, when) -> dict:
    """What every forecasting method is handed: the step, the holidays and the drivers."""
    last = ahead[-1] if len(ahead) else series.dates[-1]  # ``ahead`` is empty when nothing is being forecast
    groups = _resolve_holidays(holidays, series.dates[0], last + series.step)
    ctx = {"freq": series.freq, "groups": groups, "multiplicative": series.never_negative, "prophet_holidays": None,
           "drivers": None, "assumed": None}
    if drivers is not None:
        ctx["drivers"] = _read_drivers(drivers, drivers_when, when, series.freq, history, ahead)
    elif drivers_when is not None:
        raise ValueError("drivers_when names the date column of a drivers table, and no drivers table was given")
    if groups:
        ctx["prophet_holidays"] = pd.DataFrame(
            {"holiday": np.repeat(list(groups), [len(d) for d in groups.values()]),
             "ds": np.concatenate([d.to_numpy() for d in groups.values()])}
        )
    return ctx


@dataclass
class Backtest:
    """Forecasts made from earlier dates and compared with what then happened."""

    errors: dict  # method -> what happened minus what was forecast: one row per test, one column per step ahead
    started: pd.DatetimeIndex  # the first step each test forecast


def backtest(y, dates, horizon: int, names, ctx) -> Backtest | None:
    """Stand at earlier dates and forecast ``horizon`` steps on, the stretches laid end to end back from the latest.

    None if the history has no room for one. The most recent stretches are used, because they rest on the most
    history and so are the most like the forecast that matters.
    """
    tests = min(_MOST_TESTS, (len(y) - _MIN_TRAIN[ctx["freq"]]) // horizon)
    if tests < 1:
        return None
    cuts = [len(y) - k * horizon for k in range(tests, 0, -1)]
    errors = {name: np.zeros((tests, horizon)) for name in names}
    for i, cut in enumerate(cuts):
        for name in names:
            errors[name][i] = y[cut : cut + horizon] - _run(name, y[:cut], dates[:cut], dates[cut : cut + horizon], ctx)
    return Backtest(errors, dates[cuts])


def choose(scores: dict, names) -> tuple[str, str]:
    """The simplest method within a whisker of the best, and the best. ``scores`` are misses: smaller is better."""
    best = min(names, key=lambda n: scores[n])
    method = next(n for n in _SIMPLEST_FIRST if n in names and scores[n] <= scores[best] * (1 + _CLEAR_MARGIN))
    return method, best


def methods_named(methods) -> list[str]:
    return _resolve_methods(methods)


def root_mean_square(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


# ---- Student's t, for a spread worked out from a handful of independent tests -----------------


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


def span(low: float, high: float) -> str:
    """A range as it is printed in a headline."""
    def shown(v):
        size = abs(v)
        return f"{v:,.0f}" if size >= 100 else f"{v:,.1f}" if size >= 10 else f"{v:,.2f}" if size >= 1 else f"{v:.3g}"
    return f"{shown(low)} to {shown(high)}"
