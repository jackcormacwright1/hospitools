"""Has anything really changed? A process control chart for a number tracked over time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hospitools._core import read_intervals, record_settings, steps
from hospitools.charts import Chart, Layer
from hospitools.columns import ColumnError, as_moment, copied_rows_check, finite_numbers, is_share, whole_number
from hospitools.results import Check, Result

_HOW = ("count", "sum", "mean", "last")
_UNIT = {"D": "day", "W": "week", "M": "month"}
_MIN_POINTS = 15
_SIGMA = 1.128  # the average gap between neighbours is this many times the spread of a steady process


def _to_points(table, when, value, how, freq, period_start, period_end):
    """One number per day, whole week or whole month."""
    read = read_intervals(table, when, values={"value": value}, period_start=period_start, period_end=period_end, drop_undated=True)
    data = read.data.sort_values("start", kind="stable")
    stamp = data["start"]
    start = (read.period_start if read.period_start is not None else stamp.min()).floor("D")
    end = read.period_end.floor("D") if read.period_end is not None else stamp.max().floor("D") + pd.Timedelta(days=1)
    if end <= start:
        raise ColumnError("period_end must be after period_start")
    if freq == "D":
        index, bucket = steps(start, end, pd.Timedelta(days=1)), stamp.dt.floor("D")
    elif freq == "W":
        monday = start + pd.Timedelta(days=(-start.day_of_week) % 7)
        index = steps(monday, end, pd.Timedelta(days=7))
        bucket = stamp.dt.floor("D") - pd.to_timedelta(stamp.dt.day_of_week, unit="D")
    else:
        first = start if start.day == 1 else (start + pd.offsets.MonthBegin(1))
        index = pd.date_range(first, end, freq="MS")
        index = index[index + pd.offsets.MonthBegin(1) <= end]  # whole months only
        bucket = stamp.dt.to_period("M").dt.start_time
    keep = (stamp >= start) & (stamp < end) & bucket.isin(index)
    if value:
        amounts = finite_numbers(data["value"], value)
        if amounts.isna().any():
            raise ColumnError(f"column {value!r} is empty in {int(amounts.isna().sum())} rows that have a date. Remove those rows or fill them in")
    else:
        amounts = pd.Series(1.0, index=data.index)
    grouped = amounts[keep].groupby(bucket[keep])
    series = {"count": grouped.size, "sum": grouped.sum, "mean": grouped.mean, "last": grouped.last}[how]().reindex(index).astype(float)
    empty = int(series.isna().sum())
    if how in ("count", "sum"):
        series = series.fillna(0.0)
    info = {"undated": read.undated, "outside": int((~keep).sum()), "empty": empty, "notes": read.notes, "columns_used": read.columns_used}
    return series, info


def _runs(flags: np.ndarray, length: int) -> np.ndarray:
    """Mark every point that belongs to a run of at least ``length`` true values in a row."""
    out = np.zeros(len(flags), dtype=bool)
    start = None
    for i, flag in enumerate(np.append(flags, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= length:
                out[start:i] = True
            start = None
    return out


def _signals(y: np.ndarray, mean: float, sigma, run: int) -> dict[str, np.ndarray]:
    """The four standard signs that a point, or a stretch of points, is not just the usual variation.

    ``sigma`` is one number, or one number per point where the usual variation differs from point to point.
    """
    high, low = y > mean, y < mean
    outside = (y > mean + 3 * sigma) | (y < mean - 3 * sigma)
    shift_up, shift_down = _runs(high, run), _runs(low, run)
    # a trend of `run` points is `run - 1` rises (or falls) in a row
    rising = _runs(np.diff(y) > 0, run - 1)
    falling = _runs(np.diff(y) < 0, run - 1)
    trend_up, trend_down = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
    for flags, trend in ((rising, trend_up), (falling, trend_down)):
        steps_in = np.flatnonzero(flags)
        trend[steps_in] = True
        trend[steps_in + 1] = True
    far_up, far_down = y > mean + 2 * sigma, y < mean - 2 * sigma
    near_up, near_down = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
    for far, near in ((far_up, near_up), (far_down, near_down)):
        for i in range(len(y) - 2):
            if far[i : i + 3].sum() >= 2:
                near[i : i + 3] |= far[i : i + 3]
    direction = np.where(outside & high | shift_up | trend_up | near_up, "high", np.where(outside & low | shift_down | trend_down | near_down, "low", ""))
    mixed = (outside & high | shift_up | trend_up | near_up) & (outside & low | shift_down | trend_down | near_down)
    return {
        "outside the limits": outside,
        "shift": shift_up | shift_down,
        "trend": trend_up | trend_down,
        "close to a limit": near_up | near_down,
        "direction": np.where(mixed, "both", direction),
    }


def _plot(result: Result) -> Chart:
    table = result.table
    chart = Chart(title="Process control chart", ylabel=result.settings.get("name") or "value")
    chart.layers = [
        Layer("band", "usual variation", table["time"], lower=table["lower limit"], upper=table["upper limit"], colour=None),
        Layer("line", "average", table["time"], table["average"], colour=None, dashed=True),
        Layer("line", "value", table["time"], table["value"], colour=0),
    ]
    flagged = table[table["signal"] != ""]
    if len(flagged):
        chart.layers.append(Layer("points", "not usual variation", flagged["time"], flagged["value"], lower=flagged["value"], upper=flagged["value"], colour=1))
    return chart


def spc(
    table: pd.DataFrame,
    when: str,
    value: str | None = None,
    how: str | None = None,
    freq: str = "W",
    baseline=None,
    changes=(),
    better: str | None = None,
    run: int = 7,
    name: str | None = None,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
    denominator: str | None = None,
    per: float = 1.0,
    chart: str = "values",
) -> Result:
    """Tell real change from ordinary week-to-week variation (a process control chart).

    Every number moves from one week to the next. The chart works out how
    far this one usually moves, draws limits around its average, and marks
    the points that ordinary variation does not explain.

    Parameters
    ----------
    table
        One row per event (to count them), or rows carrying a measurement.
    when
        Name of the column holding the date or time.
    value
        Name of a column of numbers. Leave out to count rows.
    how
        How rows in the same day, week or month are combined: ``"count"``,
        ``"sum"``, ``"mean"`` or ``"last"``. Defaults to ``"count"`` without
        ``value`` and ``"sum"`` with it.
    freq
        ``"D"`` for each day, ``"W"`` for whole weeks (Monday to Sunday),
        ``"M"`` for whole calendar months.
    baseline
        Set the average and limits from the start of the series only: a number
        of points, or a date to stop before. Later points are then judged
        against how things were. Leave out to use every point.
    changes
        Dates on which you know the process changed (a new pathway, a ward
        opening). The average and limits are worked out afresh from each one.
    better
        ``"lower"`` or ``"higher"`` if one direction is good. Signals are then
        called an improvement or a concern.
    run
        How many points in a row on one side of the average count as a shift,
        and how many in a row rising or falling count as a trend. 7 is a common
        choice; some use 6 or 8.
    name
        What the number is, for the chart.
    period_start, period_end
        The span the table covers. ``period_end`` is exclusive.
    denominator
        Name of a column to divide by, to chart a rate: falls over bed days,
        breaches over attendances. Both columns are added up within each day,
        week or month before dividing. Each point then gets its own limits,
        wider where its denominator is smaller (a p-chart for a share, a
        u-chart for a rate, both with Laney's correction for counts that vary
        more than chance). (For a yes/no column on one row per patient,
        ``how="mean"`` already gives the share, with the same limits for
        every point.)
    per
        Multiply the rate by this: 1000 for "per 1,000 bed days", 100 for a
        percentage.
    chart
        ``"values"`` charts the number itself. ``"changes"`` charts how much
        it moved since the point before, which is the chart to use for a
        number that drifts by nature, such as the size of a waiting list.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per point with its average, limits, and
        which signals it shows.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=200, scale=0.3)
    >>> result = ht.spc(hospital.spells, when="admitted", freq="W", period_end=hospital.end)
    >>> points = result.to_frame()
    """
    if freq not in _UNIT:
        raise ValueError("freq must be 'D' (daily), 'W' (weekly) or 'M' (monthly)")
    how = how or ("sum" if value else "count")
    if how not in _HOW:
        raise ValueError(f"how must be one of {list(_HOW)}")
    if how != "count" and not value:
        raise ValueError(f"how={how!r} needs a value column")
    if better not in (None, "lower", "higher"):
        raise ValueError("better must be 'lower', 'higher' or left out")
    run = whole_number(run, "run", minimum=4)
    changes = [changes] if isinstance(changes, (str, pd.Timestamp)) else list(changes)
    if baseline is not None and changes:
        raise ValueError("give baseline or changes, not both: each change already starts a fresh average and limits")

    if chart not in ("values", "changes"):
        raise ValueError("chart must be 'values' or 'changes'")
    if isinstance(per, bool) or not isinstance(per, (int, float)) or not np.isfinite(per) or per <= 0:
        raise ValueError("per must be a positive number, such as 1000 for a rate per 1,000")
    if denominator and how not in ("count", "sum"):
        raise ValueError(f"a rate is a count or a sum over the denominator, so how={how!r} cannot be used with denominator")
    series, info = _to_points(table, when, value if how != "count" else None, how, freq, period_start, period_end)
    below, above, rate_kind = None, None, None
    if denominator:
        below, _ = _to_points(table, when, denominator, "sum", freq, period_start, period_end)
        if (below <= 0).any():
            raise ColumnError(
                f"{denominator!r} adds up to zero or less in {int((below <= 0).sum())} {_UNIT[freq]}s, the first being "
                f"{below.index[(below <= 0).to_numpy()][0]:%Y-%m-%d}: there is nothing to divide by"
            )
        above = series
        series = per * series / below
        if chart == "values" and bool((above >= 0).all()):
            # a share when the top can never exceed the bottom (breaches over attendances), otherwise a rate (falls over bed days)
            rate_kind = "share" if bool((above <= below).all()) else "rate"
    unit = _UNIT[freq]
    if how in ("mean", "last") and info["empty"]:
        raise ColumnError(
            f"{info['empty']} {unit}s have no rows, so there is no value for them. A control chart needs a value at every "
            f"point: use a longer freq, or a period that every {unit} has data in"
        )
    y, times = series.to_numpy(), series.index
    if chart == "changes":
        y, times = np.diff(y), times[1:]
    if len(y) < 8:
        raise ColumnError(f"need at least 8 {unit}s to draw a control chart, found {len(y)}")

    # where each stretch with its own average and limits begins
    starts = [0]
    for change in sorted(as_moment(c, "changes") for c in changes):
        position = int(np.searchsorted(times, change))
        if not 0 < position < len(y):
            raise ValueError(f"the change on {change:%Y-%m-%d} is outside the data ({times[0]:%Y-%m-%d} to {times[-1]:%Y-%m-%d})")
        if position - starts[-1] < 8 or len(y) - position < 8:
            raise ValueError(f"the change on {change:%Y-%m-%d} leaves fewer than 8 {unit}s on one side of it: too few to set limits from")
        starts.append(position)
    if baseline is None:
        learn = None
    elif isinstance(baseline, (int, np.integer)) and not isinstance(baseline, bool):
        learn = whole_number(baseline, "baseline", minimum=8)
    else:
        learn = int(np.searchsorted(times, as_moment(baseline, "baseline")))
    if learn is not None and not 8 <= learn <= len(y):
        raise ValueError(f"baseline must leave between 8 and {len(y)} {unit}s to set the limits from, got {learn}")

    never_negative = bool((y >= 0).all())
    yes_or_no = chart == "values" and denominator is None and is_share(table, value, how)  # an average that cannot pass 1
    rows, clipped, capped, fewest, widths = [], False, False, len(y), []
    for k, begin in enumerate(starts):
        stop = starts[k + 1] if k + 1 < len(starts) else len(y)
        part = y[begin:stop]
        basis = part[:learn] if learn is not None else part
        fewest = min(fewest, len(basis))
        if rate_kind:
            # limits that follow the denominator: a point resting on fewer bed days is allowed to move further.
            # The centre is everything added up, not the average of the points, so that big points count for more.
            top, bottom = above.to_numpy()[begin:stop], below.to_numpy()[begin:stop]
            basis_top, basis_bottom = (top[:learn], bottom[:learn]) if learn is not None else (top, bottom)
            centre = float(basis_top.sum() / basis_bottom.sum())
            by_chance = np.sqrt(max(centre * (1 - centre), 0.0) / bottom) if rate_kind == "share" else np.sqrt(centre / bottom)
            if centre <= 0 or (rate_kind == "share" and centre >= 1):
                raise ColumnError(
                    f"the {rate_kind} is {'zero' if centre <= 0 else 'one'} at every point the limits would be set from, so there is no "
                    "variation to set them from"
                )
            # how much more (or less) the points move than chance alone would have them move: real services are
            # rarely as steady as a coin, and limits from chance alone mark far too many points when the counts are big
            score = (basis_top / basis_bottom - centre) / by_chance[: len(basis_top)]
            wider = float(np.abs(np.diff(score)).mean()) / _SIGMA
            widths.append(wider)
            mean, sigma = per * centre, per * by_chance * wider
        else:
            mean = float(basis.mean())
            sigma = float(np.abs(np.diff(basis)).mean()) / _SIGMA
        lower, upper = mean - 3 * sigma, mean + 3 * sigma
        if never_negative and np.any(lower < 0):
            lower, clipped = np.maximum(lower, 0.0), True
        if rate_kind == "share":
            upper = np.minimum(upper, per)
        if yes_or_no and np.any(upper > 1):
            upper, capped = np.minimum(upper, 1.0), True
        found = _signals(part, mean, sigma, run)
        if never_negative or rate_kind == "share":
            found["outside the limits"] = (part > upper) | (part < lower)
        frame = pd.DataFrame({"time": times[begin:stop], "value": part, "average": mean, "lower limit": lower, "upper limit": upper})
        kinds = ["outside the limits", "shift", "trend", "close to a limit"]
        for kind in kinds:
            frame[kind] = found[kind]
        any_signal = frame[kinds].any(axis=1).to_numpy()
        direction = np.where(any_signal, found["direction"], "")
        if better:
            good = "low" if better == "lower" else "high"
            frame["signal"] = np.where(direction == "", "", np.where(direction == good, "improvement", np.where(direction == "both", "mixed", "concern")))
        else:
            frame["signal"] = direction
        frame["set from"] = "these points" if learn is None else np.where(np.arange(len(part)) < learn, "these points", "the baseline")
        if len(starts) > 1:
            frame.insert(1, "stretch", k + 1)
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)

    latest = out.iloc[starts[-1] :]
    flagged = out[out["signal"] != ""]
    last = out.iloc[-1]
    headline = {
        "average": float(latest["average"].iloc[0]),
        "lower limit": float(latest["lower limit"].iloc[0]),
        "upper limit": float(latest["upper limit"].iloc[0]),
        "limits": f"for the latest {unit}; they differ by {unit} with {denominator!r}" if rate_kind else f"the same for every {unit}",
        f"{unit}s": int(len(out)),
        f"{unit}s that are not usual variation": int(len(flagged)),
        "latest point": "usual variation" if last["signal"] == "" else
        f"{last['signal']}: " + ", ".join(k for k in ("outside the limits", "shift", "trend", "close to a limit") if last[k]),
    }
    if len(flagged):
        headline["most recent signal"] = flagged["time"].iloc[-1]

    assumptions = [
        f"One point per {unit}" + (", whole weeks Monday to Sunday" if freq == "W" else ", whole calendar months" if freq == "M" else "")
        + f": {len(out)} points from {times[0]:%Y-%m-%d} to {times[-1]:%Y-%m-%d}.",
        (
            f"The number is a {rate_kind}, so each point has its own limits: a {unit} with a small {denominator!r} is allowed to "
            f"move further than one with a large {denominator!r}. The centre is the total over the total, not the average "
            f"of the points. The limits start from what chance alone would give a {rate_kind} of that size ("
            + ("a binomial count" if rate_kind == "share" else "a Poisson count") + "), and are then widened or narrowed by "
            "how much the points actually move against that (" + ", ".join(f"{w:.2f} times" for w in widths) + "): "
            "this is Laney's correction, without which large counts mark almost every point."
            if rate_kind
            else "The limits are the average plus and minus 2.66 times the average gap between one point and the next. That is "
            "three times the spread of a steady process, so a steady process strays outside them about once in 370 points."
        ),
        f"A point is marked when it is outside the limits; when it is one of {run} or more in a row on the same side of "
        f"the average (a shift); when it is one of {run} or more in a row each higher, or each lower, than the last (a "
        "trend); or when it is one of two out of three in a row more than two-thirds of the way to the same limit.",
        "With four rules a steady process still has about one point in twenty marked, mostly as part of a short run. "
        "A single mark is a reason to look, not proof.",
        "The chart says that something changed and when. It cannot say what, or whether a change you made caused it.",
    ]
    if below is not None:
        assumptions.append(
            f"Each point is the {how} of " + (repr(value) if value and how != "count" else "rows") + f" over the sum of {denominator!r} in that {unit}"
            + (f", times {per:g}" if per != 1 else "") + "." + ("" if rate_kind else " The limits treat every point alike, whatever its denominator.")
        )
    if chart == "changes":
        assumptions.append(
            f"Each point is the change since the {unit} before, not the level. A steady drift shows as an average change away from "
            "zero; a signal means the number moved by more, or kept moving one way for longer, than it usually does."
        )
    if learn is not None:
        assumptions.append(f"The average and limits are set from the first {learn} points and carried forward: later points are judged against how things were then.")
    elif len(starts) > 1:
        assumptions.append(f"The average and limits are worked out afresh from each of the {len(starts) - 1} changes you gave.")
    else:
        assumptions.append(
            "The average and limits are set from every point, including any that are marked. After a real shift they sit "
            "between the old level and the new: pass the date in changes to give each its own."
        )
    if clipped:
        assumptions.append("The lower limit would be below zero, which the number cannot be, so it is drawn at zero.")
    if capped:
        assumptions.append("The upper limit would be above 1, which the average of a yes-or-no column cannot be, so it is drawn at 1.")
    if info["outside"]:
        assumptions.append(f"{info['outside']} rows fall outside the period or in a part {unit} at either end, and are left out.")
    if info["undated"]:
        assumptions.append(f"{info['undated']} rows have no date and are left out.")
    assumptions += info["notes"]

    checks = [
        Check(
            "enough points to set the limits from",
            fewest >= _MIN_POINTS,
            f"the limits rest on {fewest} points" + ("" if fewest >= _MIN_POINTS else f": with fewer than {_MIN_POINTS} they are rough, and 20 or more is better"),
        )
    ]
    residual = (out["value"] - out["average"]).to_numpy()
    tied = float(np.corrcoef(residual[:-1], residual[1:])[0, 1]) if np.ptp(residual) > 0 else 0.0
    checks.append(
        Check(
            "each point is free to differ from the last",
            tied < 0.5,
            f"correlation between neighbouring points is {tied:.2f}"
            + (
                ""
                if tied < 0.5
                else ". Either the level changed part-way (give the date in changes), or the number drifts by nature, "
                "as a waiting list or a bed count does. For a number that drifts the limits are too narrow and "
                "signals appear that mean nothing: chart the change from one point to the next instead, with chart='changes'"
            ),
        )
    )
    if freq == "D" and len(y) >= 28:
        weekday = pd.Series(residual).groupby(np.asarray(out["time"].dt.day_of_week)).transform("mean").to_numpy()
        explained = float(1 - ((residual - weekday) ** 2).sum() / max((residual**2).sum(), 1e-12))
        checks.append(
            Check(
                "no weekly pattern in daily points",
                explained < 0.25,
                f"the day of the week explains {explained:.0%} of the variation"
                + ("" if explained < 0.25 else ". Weekends and weekdays differ, so limits for daily points mean little: use freq='W'"),
            )
        )
    if below is not None and not rate_kind:
        spread = float(below.std() / below.mean())
        checks.append(
            Check(
                "the denominators are of similar size",
                spread < 0.25,
                f"{denominator!r} varies by {spread:.0%} of its average from one {unit} to another"
                + (
                    ""
                    if spread < 0.25
                    else f". A rate over a small denominator moves more than one over a large one, and these limits are the "
                    f"same for every {unit}: points from the smaller {unit}s are marked too readily"
                ),
            )
        )
    if how == "count" and below is None and chart == "values":
        checks.append(
            Check(
                "counts are large enough for this kind of chart",
                headline["average"] >= 5,
                f"the average is {headline['average']:.1f} per {unit}"
                + ("" if headline["average"] >= 5 else f". With counts this small the limits are unreliable: use a longer freq so that each point counts more"),
            )
        )
    copied = copied_rows_check(table, info["columns_used"])
    if copied:
        checks.append(copied)
    settings = record_settings(
        "spc", table, {"when": when, "value": value}, how=how, freq=freq, baseline=baseline,
        changes=", ".join(f"{as_moment(c, 'changes'):%Y-%m-%d}" for c in changes) or None, better=better, run=run, name=name,
        period_start=period_start, period_end=period_end, denominator=denominator, per=per, chart=chart,
    )
    return Result("spc", headline, out, assumptions, checks, settings=settings, _plotter=_plot)
