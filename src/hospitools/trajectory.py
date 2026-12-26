"""Will we hit the target, and what would it take?

The series is forecast to the target date. How sure that forecast is comes from
standing at earlier dates, forecasting just as far ahead, and seeing how far out
each of those forecasts turned out to be.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from hospitools import _ahead
from hospitools._core import record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import ColumnError, as_moment, copied_rows_check, is_share, whole_number
from hospitools.forecast import _LONG_GAP, _run, _spread, _when
from hospitools.results import Check, Result

_DIRECTIONS = ("at least", "at most")
_ENOUGH_TESTS = 3


def _course(recent: float, target: float, horizon: int, window: int, floor: float | None, ceiling: float | None):
    """The course from the recent level that meets a target judged as an average over the last ``window`` steps.

    It changes by the same amount each step. A straight line averages to its midpoint over the steps judged, so it
    ends a little beyond the target; with a window of one it simply ends on it. If that line would pass a limit the
    series cannot cross (below nothing for a count or a list, above 1 for a share), it stops at the limit and is
    steeper before it, so that the average over the steps judged is still the target.

    Returns the course, the change each step, and the limit it stops at (None if it stops at none).
    """
    steps = np.arange(1, horizon + 1, dtype=float)
    slope = (target - recent) / (horizon - (window - 1) / 2)
    straight = recent + slope * steps
    for limit, way in ((floor, 1.0), (ceiling, -1.0)):
        # ``way`` turns a ceiling into a floor, so one sum does for both
        if limit is None or way * (straight[-1] - limit) >= 0 or way * (recent - limit) < 0 or way * (target - limit) < 0:
            continue
        above, aim = way * (recent - limit), way * (target - limit)  # heights above the limit
        judged = steps[horizon - window :]
        # With the last few judged steps on the limit, only the first k count towards the average. Each k gives the
        # slope that would then make the average right; the true course is the steepest of them.
        k = np.arange(1, window + 1, dtype=float)
        down = float(np.min((aim * window - above * k) / np.cumsum(judged)))
        course = np.maximum(above + down * steps, 0.0)
        if aim == 0:
            course[horizon - window :] = 0.0  # on the limit for the whole of the time judged, exactly
        return limit + way * course, way * down, limit
    return straight, slope, None


def _plot(result: Result) -> Chart:
    table = result.table
    seen = table[table["kind"] == "observed"]
    ahead = table[table["kind"] == "forecast"]
    recent = seen.tail(max(3 * len(ahead), 60))
    chart = Chart(title=f"{result.headline['series']}: course to {result.headline['by']}", ylabel=result.headline["series"])
    path = pd.concat([seen.tail(1), ahead])
    chart.layers = [
        Layer("line", "observed", recent["time"], recent["value"], colour=None),
        Layer("band", "forecast range", ahead["time"], lower=ahead["lower"], upper=ahead["upper"], colour=0),
        Layer("line", "forecast on the present course", ahead["time"], ahead["value"], colour=0),
        Layer("line", "course needed", path["time"], path["needed"], colour=1, dashed=True),
        Layer("line", "target", ahead["time"], ahead["target"], colour=1),
    ]
    return chart


def trajectory(
    table: pd.DataFrame,
    when: str,
    target: float,
    by,
    direction: str,
    value: str | None = None,
    how: str | None = None,
    freq: str = "W",
    window: int = 1,
    level: float = 0.9,
    methods: str | Iterable[str] = "default",
    holidays: str | Iterable | Mapping | None = None,
    name: str | None = None,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
    drivers: pd.DataFrame | None = None,
    drivers_when: str | None = None,
) -> Result:
    """Say how likely a target is to be met by a date on the present course, and what meeting it would take.

    Parameters
    ----------
    table
        One row per event (to count them), or rows carrying a measurement.
    when
        Name of the column holding the date or time.
    target
        The figure to reach, in the units of the series: 0.78 for 78% seen
        within four hours, 4000 for a waiting list of 4,000.
    by
        The date to reach it by. The target is judged on the last ``window``
        hours, days or weeks that start on or before this date.
    direction
        ``"at least"`` if the target is met by being at or above the figure
        (a share seen in time), ``"at most"`` if by being at or below it (a
        list size, a count of long waits). It has no default: which way is
        good cannot be read from the numbers.
    value
        Name of a column of numbers. Leave out to count rows.
    how
        How rows in the same hour, day or week are combined: ``"count"``,
        ``"sum"``, ``"mean"`` or ``"last"``. Defaults to ``"count"`` without
        ``value`` and ``"sum"`` with it. For a share, use ``how="mean"`` on a
        column of ones and noughts; for a balance such as a list size,
        ``how="last"``.
    freq
        ``"h"`` for each hour, ``"D"`` each day, ``"W"`` whole weeks (Monday
        to Sunday).
    window
        How many steps the target is judged over, averaged: with weeks, 4 is
        close to "over the month".
    level
        Width of the forecast range: 0.9 for a range that should hold what
        happens nine times in ten.
    methods
        The forecasting methods to try, as in ``forecast``. The one whose
        earlier forecasts of this length came closest is used, unless a
        simpler one was within 3% of it.
    holidays
        ``"england"`` for bank holidays in England and Wales, a list of dates,
        or a dictionary of named lists.
    name
        What the series is, for the chart and the summary.
    period_start, period_end
        The span the table covers. ``period_end`` is exclusive.
    drivers, drivers_when
        Outside numbers with future values you supply, as in ``forecast``.

    Returns
    -------
    Result
        ``.to_frame()`` has the history, the forecast to the date with its
        range, the target, and the course from the recent level whose
        average over the target period equals the target. The course never
        goes below nothing for a series that has never been negative, nor
        above 1 for the average of a yes-or-no column.
        ``.details["earlier forecasts"]`` shows how far out forecasts of this
        length have been.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=400, scale=0.3)
    >>> seen = hospital.ed_attendances.assign(in_time=lambda t: (t["departed"] - t["arrived"]).dt.total_seconds() <= 4 * 3600)
    >>> result = ht.trajectory(seen, when="arrived", value="in_time", how="mean", target=0.6, by="2026-07-31",
    ...                        direction="at least", period_end=hospital.end)
    >>> chance = result.headline["chance of meeting the target"]
    """
    if direction not in _DIRECTIONS:
        raise ValueError(
            f"direction must be 'at least' (met by being at or above the target) or 'at most' (at or below it), got {direction!r}"
        )
    if isinstance(target, bool) or not isinstance(target, (int, float, np.integer, np.floating)) or not np.isfinite(target):
        raise ValueError(f"target must be a number in the units of the series, got {target!r}")
    target = float(target)
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    window = whole_number(window, "window", minimum=1)
    names = _ahead.methods_named(methods)
    deadline = as_moment(by, "by")
    series = _ahead.read_series(table, when, value, how, freq, name, period_start, period_end)
    y, dates, unit, step = series.y, series.dates, series.unit, series.step

    share = is_share(table, value, series.how)
    if share and not 0 <= target <= 1:
        raise ColumnError(
            f"target={target:g} cannot be met or missed: {value!r} is a yes-or-no column, so its average is a share between "
            f"0 and 1. For {target:g}%, give target={target / 100:g}"
            if 1 < target <= 100 else
            f"target={target:g} cannot be met or missed: {value!r} is a yes-or-no column, so its average is a share between 0 and 1"
        )
    ceiling = 1.0 if share else None
    horizon = int((deadline - dates[-1]) // step)  # steps after the history that start on or before the date
    if horizon < 1:
        raise ColumnError(
            f"by={_when(deadline, freq)} is not after the data, which run to {_when(dates[-1] + step, freq)}: there is nothing to forecast. "
            "For a date in the past, the answer is in the table"
        )
    if window > horizon:
        raise ColumnError(
            f"window={window} {unit}s reaches back before the end of the data: only {horizon} {unit}s lie between it and {_when(deadline, freq)}"
        )
    future = pd.date_range(dates[-1] + step, periods=horizon, freq=step)
    ctx = _ahead.context(series, dates, future, holidays, drivers, drivers_when, when)
    ctx["share"] = share
    tests = _ahead.backtest(y, dates, horizon, names, ctx)
    if tests is None:
        raise ColumnError(
            f"the date is {horizon} {unit}s ahead and the history is {len(y)} {unit}s long: too short to have ever tested a "
            f"forecast that far ahead. Give more history, or ask about a nearer date"
        )
    judged = slice(horizon - window, horizon)
    out_by = {n: tests.errors[n][:, judged].mean(axis=1) for n in names}  # how far out each earlier forecast was, where it counts
    scores = {n: _ahead.root_mean_square(out_by[n]) for n in names}
    method, best = _ahead.choose(scores, names)
    usual, count = scores[method], len(out_by[method])

    point = _run(method, y, dates, future, ctx)
    tail = (1 - level) / 2
    quantile = _ahead.t_quantile(1 - tail, count)
    # how far out at each step ahead, from the same earlier forecasts: the same at every step unless they show it growing
    each = _spread(tests.errors[method])
    lower, upper = point - quantile * each, point + quantile * each
    if series.never_negative:
        point, lower, upper = (np.clip(a, 0, ceiling) for a in (point, lower, upper))
    central = float(point[judged].mean())
    reach = quantile * usual
    sign = 1.0 if direction == "at least" else -1.0
    margin = sign * (central - target)
    chance = _ahead.t_cdf(margin / usual, count) if usual > 0 else float(margin >= 0)

    # What cannot be otherwise is not left to a sum: a share is always at least 0 and at most 1, and a series that
    # has never been negative is taken, here as everywhere else in the package, never to be.
    if (direction == "at least" and target <= 0 and series.never_negative) or (direction == "at most" and target >= 1 and share):
        chance = 1.0
    elif direction == "at most" and target < 0 and series.never_negative:
        chance = 0.0

    recent_steps = max(window, _ahead.RECENT[freq])
    recent = float(y[-recent_steps:].mean())
    gap = target - recent
    met_now = sign * gap <= 0
    floor = 0.0 if series.never_negative and target >= 0 else None
    needed, slope, stops_at = _course(recent, target, horizon, window, floor, ceiling)
    smooth = pd.Series(y).rolling(recent_steps).mean().to_numpy()
    moves = sign * (smooth[horizon:] - smooth[:-horizon]) if len(y) > horizon + recent_steps else np.array([])
    moves = moves[~np.isnan(moves)]
    biggest = float(moves.max()) if len(moves) else float("nan")
    rolling = pd.Series(point).rolling(window).mean().to_numpy()
    reached = np.flatnonzero(sign * (rolling - target) >= 0)
    first_met = _when(future[reached[0]], freq) if len(reached) else f"not by {_when(deadline, freq)}"

    observed = pd.DataFrame({"time": dates, "kind": "observed", "value": y, "lower": np.nan, "upper": np.nan, "target": np.nan, "needed": np.nan})
    observed.loc[len(observed) - 1, "needed"] = recent
    ahead = pd.DataFrame({"time": future, "kind": "forecast", "value": point, "lower": lower, "upper": upper, "target": target, "needed": needed})
    out = pd.concat([observed, ahead], ignore_index=True)

    judged_from, judged_to = _when(future[horizon - window], freq), _when(future[-1], freq)
    low = max(central - reach, 0.0) if series.never_negative else central - reach
    high = min(central + reach, 1.0) if share else central + reach
    headline = {
        "series": series.label,
        "target": f"{direction} {target:g}",
        "by": _when(deadline, freq),
        "method": method,
        f"recent level (last {recent_steps} {unit}s)": round(recent, 4),
        "forecast for the target period": round(central, 4),
        "forecast range": _ahead.span(low, high),
        "chance of meeting the target": round(chance, 2),
        "gap between the recent level and the target": round(gap, 4),
        f"change needed per {unit}": round(slope, 5),
        f"biggest move that way over {horizon} {unit}s in the history": round(biggest, 4),
        "forecast first meets the target": first_met,
    }
    details = {
        "earlier forecasts": pd.DataFrame({
            "forecast from": tests.started,
            "out by, in the target period": out_by[method],
        }),
        "methods": pd.DataFrame({
            "method": names,
            "usual miss in the target period": [scores[n] for n in names],
            "chosen": [n == method for n in names],
        }),
    }

    span_days = (dates[-1] - dates[0]).days + 1
    assumptions = [
        f"The series is laid out by {unit}, from {_when(dates[0], freq)} to {_when(dates[-1], freq)}. The target is judged on "
        + (f"the {unit} starting {judged_to}." if window == 1 else f"the average of the {window} {unit}s from {judged_from} to {judged_to}."),
        f"The forecast ({method}) is the present course: the level the series is at, its weekly pattern"
        + (", its season" if span_days >= 365 else "")
        + (" and its trend" if span_days >= 730 and method == "regression" else "")
        + ". "
        + ("" if span_days >= 730 and method == "regression" else
           "It does not carry a recent run of improvement or decline forward: only a trend that two years of history show is continued. ")
        + "Nothing planned but not yet begun is in it.",
        f"The chance comes from {count} earlier forecasts of the same length, each made from a date in the past and compared with "
        f"what then happened. They were out by {usual:.3g} on average in the target period. With so few to go on, the chance "
        "is pulled towards evens, as it should be: it is a guide to how sure to be, not a measurement.",
        "The chance is for the present course. It is not the chance of meeting the target if the plan behind the target "
        "is delivered: for that, put the plan's effect in with changes= in forecast, or compare the change needed with "
        "what the plan is expected to do.",
        f"The course needed starts at the recent level and changes by the same amount each {unit}"
        + (f", stopping at {stops_at:g} because the series cannot go past it, " if stops_at is not None else " ")
        + f"so that its average over the target period equals the target. The biggest move over {horizon} {unit}s "
        f"in the history is the largest change, in the direction of the target, between two {recent_steps}-{unit} averages that far apart.",
    ]
    if share:
        assumptions.append(
            "The series is the average of a yes-or-no column, so it is a share: the forecast and its range are held "
            "between 0 and 1. Close to either end the chance is rougher than elsewhere, because a share has less room to "
            "miss on one side than the other and the sum treats both sides alike."
        )
    if span_days < 365:
        assumptions.append("Less than a year of history, so no annual cycle could be allowed for.")
    if ctx["groups"]:
        assumptions.append("Holidays (" + ", ".join(ctx["groups"]) + ") are each given one effect.")
    if ctx["drivers"] is not None:
        assumptions.append(
            "Drivers (" + ", ".join(repr(c) for c in ctx["drivers"].columns) + "): the forecast is for the future values you "
            "supplied. If those are themselves forecasts, their uncertainty is not in the range or the chance."
        )
    if best != method:
        assumptions.append(f"{best} came closest in the earlier forecasts, but by less than 3%, so the simpler {method} was used.")
    if met_now:
        assumptions.append("The recent level already meets the target, so the change needed is the room there is to spare.")
    assumptions += series.info["notes"]
    if series.info["outside"]:
        assumptions.append(f"{series.info['outside']} rows were left out: they fall outside the period" + (", or in a week that is not complete." if freq == "W" else "."))
    if series.info["undated"]:
        assumptions.append(f"{series.info['undated']} rows had no date and were left out.")

    lean = float(out_by[method].mean())
    leans = count >= _ENOUGH_TESTS and abs(lean) > 2 * usual / np.sqrt(count) and abs(lean) > 0.8 * usual
    empty = series.info["longest_gap"]
    gap_matters = empty > _LONG_GAP[freq] and (not series.is_flow or y.mean() > 5)
    checks = [
        Check(
            "enough history to have tested a forecast this far ahead",
            count >= _ENOUGH_TESTS,
            f"{count} earlier forecasts of {horizon} {unit}s fit in the history"
            + ("" if count >= _ENOUGH_TESTS else ": with so few the range is very wide and the chance stays near evens whatever "
               "the forecast says. More history, or a nearer date, would say more"),
        ),
        Check(
            "the earlier forecasts do not all miss the same way",
            not leans,
            f"they were out by {lean:+.3g} on average against a typical size of {usual:.3g}"
            + (": the series has been moving steadily in a way the forecast does not follow, so the present course is "
               "probably not flat. The forecast and the chance do not allow for that" if leans else ""),
        ),
        Check(
            "no long gaps in the data",
            not gap_matters,
            f"longest run of empty {unit}s: {empty}" + (" (looks like missing data, which would be read as real)" if gap_matters else ""),
        ),
    ]
    if freq == "D" and period_end is None and series.info["last_day_ends_early"] is not None:
        last, _ = series.info["last_day_ends_early"]
        checks.append(Check(
            "the last day is complete", False,
            f"the last row is at {last:%H:%M} on {last:%Y-%m-%d}: if the extract was taken part-way through the day, "
            f"pass period_end='{last:%Y-%m-%d}' to leave that day out, or the recent level is dragged down by it",
        ))
    copied = copied_rows_check(table, series.info["columns_used"])
    if copied:
        checks.append(copied)

    settings = record_settings(
        "trajectory", table, {"when": when, "value": value}, target=target, by=deadline, direction=direction, how=series.how,
        freq=freq, window=window, level=level, methods=methods if isinstance(methods, str) else list(methods), name=name,
        period_start=period_start, period_end=period_end,
        holidays=holidays if isinstance(holidays, str) or holidays is None else "given",
        drivers=None if ctx["drivers"] is None else list(ctx["drivers"].columns), drivers_when=drivers_when,
    )
    return Result("trajectory", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
