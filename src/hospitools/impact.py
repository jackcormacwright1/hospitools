"""Did the change work? The level after a date, against the level before it, with everything else allowed for.

One model is fitted to the whole series: its weekly pattern, its season, its
trend where the history is long enough to show one, a level that is allowed to
wander, and a single step at the date of the change. The step is the answer.

How far the level wanders is learned from the data, and it decides how much
the history can say. A series that keeps to its pattern gives a narrow range;
one that drifts, as a list size or a slowly shifting demand does, gives a wide
one, because it would have moved anyway. The same sum is repeated at earlier
dates, where nothing is claimed to have changed, to see whether the range can
be trusted on this series.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from hospitools import _ahead
from hospitools._core import record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import ColumnError, as_moment, copied_rows_check, is_share, whole_number
from hospitools.forecast import _LONG_GAP, _apply_holidays, _design, _holiday_counts, _holiday_effects, _when, _SEASON
from hospitools.results import Check, Result

_MIN_BEFORE = {"h": 336, "D": 28, "W": 8}  # fewer steps than this before a change and there is no "before" to speak of
_MIN_AFTER = {"h": 168, "D": 14, "W": 4}  # fewer steps than this after a change is too soon to judge it
_MOST_PLACEBOS = 6
_OWN = 0.25  # the share of the step's own movement that drivers must leave, or the two cannot really be told apart


_WANDER = np.r_[0.0, np.logspace(-6, 2, 17)]  # how far the level may wander each step, against the scatter around it


def _whitened(matrix: np.ndarray, wander: float) -> tuple[np.ndarray, float]:
    """Rows of step-to-step differences, turned into rows that are independent of each other and equally noisy.

    If a series is a level that wanders plus scatter, its step-to-step differences are tied to their neighbours in
    a known way. This undoes the tie, so that ordinary least squares on the result is the right fit. Returns the
    rows, and the log of the factor the transformation scales volume by (needed to compare values of ``wander``).
    """
    across = 2.0 + wander
    out = np.empty_like(matrix)
    out[0] = matrix[0]
    scale = np.empty(len(matrix))
    scale[0] = across
    for t in range(1, len(matrix)):
        out[t] = matrix[t] + out[t - 1] / scale[t - 1]
        scale[t] = across - 1.0 / scale[t - 1]
    return out / np.sqrt(scale)[:, None], float(np.log(scale).sum())


def _step(y, dates, freq, drivers, left_out, after, span=None):
    """Fit the pattern, a level that may wander, and one step. Returns the step and what is known about it.

    ``left_out`` marks rows the fit must not lean on (each is given a term of its own, which removes it); ``after``
    the rows the step applies to. The level is allowed to wander from one step to the next, by an amount learned
    from the data: none for a series that keeps to its pattern, a lot for one that drifts. The more it wanders,
    the less the history says about where the series would have been, and the wider the step's range.

    Returns a dictionary: the step, its standard error, degrees of freedom, the pattern without the step (no
    level), the scatter, and the wander as a share of the scatter.
    """
    span = span or (dates[-1] - dates[0]).days + 1  # how long a history the model is allowed terms for
    pattern = _design(dates, dates[0], freq, span)[:, 1:]  # the level itself drops out of step-to-step differences
    if drivers is not None:
        pattern = np.column_stack([pattern, drivers])
    apart = np.zeros((len(y), int(left_out.sum())))
    apart[np.flatnonzero(left_out), np.arange(apart.shape[1])] = 1.0
    design = np.column_stack([pattern, apart, after.astype(float)])
    moves = np.diff(np.column_stack([design, y]), axis=0)
    # Every column is put on one scale, once, and stays on it for every fit below. The units a driver is recorded in
    # then decide nothing: not whether it can be told apart from the step, and not how sure the step is.
    size = np.linalg.norm(moves[:, :-1], axis=0)
    scale = np.where(size > 0, size, 1.0)
    moves[:, :-1] /= scale
    terms = moves[:, :-1]
    # The step has to move in some way the other terms do not. If a driver (or anything else in the model) changes at
    # the same moment and at no other, the two cannot be told apart.
    others = terms[:, :-1]  # with under a year of weekly data there may be none, and older NumPy cannot rank an empty table
    if np.linalg.matrix_rank(terms) == (np.linalg.matrix_rank(others) if others.shape[1] else 0):
        return {"freedom": 0, "confounded": True}
    # A series the pattern reproduces exactly leaves only rounding error behind, and rounding error is not variation
    # to judge a step against. Looked for before anything is fitted to it.
    if moves.shape[0] - np.linalg.matrix_rank(terms) >= 10:
        target = moves[:, -1]
        exactly, *_ = np.linalg.lstsq(terms, target, rcond=None)
        if np.linalg.norm(target - terms @ exactly) <= np.finfo(float).eps * max(terms.shape) * np.linalg.norm(target):
            return {"freedom": 0, "exact": True}
    tried = {}

    def try_at(place: int):
        if place in tried or not 0 <= place < len(_WANDER):
            return
        rows, volume = _whitened(moves, _WANDER[place])
        terms, target = rows[:, :-1], rows[:, -1]
        coefficients, _, rank, sizes = np.linalg.lstsq(terms, target, rcond=None)
        freedom = len(target) - rank
        scatter = float(np.sum((target - terms @ coefficients) ** 2)) / freedom if freedom >= 1 else 0.0
        if scatter <= 0:
            tried[place] = None
            return
        # how well this much wander explains the data, with the terms fitted out (restricted likelihood)
        fit = -0.5 * (freedom * np.log(scatter) + volume + 2 * np.log(sizes[:rank]).sum())
        tried[place] = (fit, _WANDER[place], coefficients, terms, scatter, freedom)

    for place in range(0, len(_WANDER), 3):  # a coarse pass, then the values either side of the best
        try_at(place)
    found = {place: value for place, value in tried.items() if value is not None}
    if not found:
        return {"freedom": 0, "exact": moves.shape[0] - np.linalg.matrix_rank(terms) >= 10}
    centre = max(found, key=lambda place: found[place][0])
    for place in (centre - 2, centre - 1, centre + 1, centre + 2):
        try_at(place)
    _, wander, coefficients, terms, scatter, freedom = max((v for v in tried.values() if v is not None), key=lambda v: v[0])
    # The step's standard error is read off the terms themselves. Multiplying them together first, as the textbook
    # formula does, squares any difference in scale between columns and can lose the step altogether.
    inverse = np.linalg.pinv(terms, rcond=max(terms.shape) * np.finfo(float).eps)
    error = float(np.sqrt(scatter) * np.linalg.norm(inverse[-1])) / scale[-1]
    coefficients = coefficients / scale  # back in the units the columns came in

    def own(others: np.ndarray) -> float:
        """The share of the step's movement that the other terms cannot reproduce."""
        step = terms[:, -1]
        fitted_by_others, *_ = np.linalg.lstsq(others, step, rcond=None)
        return float(np.sum((step - others @ fitted_by_others) ** 2) / np.sum(step**2))

    crowded = 1.0  # how much of the step's own movement is left once the drivers are in, against without them
    if drivers is not None:
        apart_from_drivers = [i for i in range(terms.shape[1] - 1) if not pattern.shape[1] - drivers.shape[1] <= i < pattern.shape[1]]
        without = own(terms[:, apart_from_drivers])
        crowded = own(terms[:, :-1]) / without if without > 0 else 0.0
    return {
        "crowded": crowded,
        "step": float(coefficients[-1]),
        "error": error,
        "freedom": freedom,
        "pattern": pattern @ coefficients[: pattern.shape[1]],
        "scatter": float(np.sqrt(scatter)),
        "wander": float(wander),
    }


def _plot(result: Result) -> Chart:
    table = result.table
    after = table[table["expected"].notna()]
    shown = table.tail(max(4 * len(after), 60))
    chart = Chart(title=f"{result.headline['series']}: before and after {result.headline['change']}", ylabel=result.headline["series"])
    chart.layers = [
        Layer("band", "expected range without the change", after["time"], lower=after["lower"], upper=after["upper"], colour=None),
        Layer("line", "expected without the change", after["time"], after["expected"], colour=None, dashed=True),
        Layer("line", "what happened", shown["time"], shown["value"], colour=0),
    ]
    return chart


def impact(
    table: pd.DataFrame,
    when: str,
    change,
    value: str | None = None,
    how: str | None = None,
    freq: str = "W",
    level: float = 0.9,
    settle: int = 0,
    holidays: str | Iterable | Mapping | None = None,
    name: str | None = None,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
    drivers: pd.DataFrame | None = None,
    drivers_when: str | None = None,
) -> Result:
    """Measure what happened after a change against what would have been expected without it.

    A unit opened, a pathway changed, a rota was redrawn: did the number move,
    by how much, and is that more than it would have moved anyway? One model
    is fitted to the whole series (its weekly pattern, its season, a trend
    where there are two years to show one, and a level that may wander) with
    a single step at the date of the change. The step is the answer, and its
    range is wider the more the series wanders of its own accord.

    Parameters
    ----------
    table
        One row per event (to count them), or rows carrying a measurement.
    when
        Name of the column holding the date or time.
    change
        The date the change took effect.
    value
        Name of a column of numbers. Leave out to count rows.
    how
        How rows in the same hour, day or week are combined: ``"count"``,
        ``"sum"``, ``"mean"`` or ``"last"``. Defaults to ``"count"`` without
        ``value`` and ``"sum"`` with it. For a share (seen within four hours),
        use ``how="mean"`` on a column of ones and noughts.
    freq
        ``"h"`` for each hour, ``"D"`` each day, ``"W"`` whole weeks (Monday
        to Sunday).
    level
        Width of the range: 0.9 means a range that should hold the true
        difference nine times in ten.
    settle
        How many hours, days or weeks straight after the change to leave out
        of the judgement, for a change that took time to bed in.
    holidays
        ``"england"`` for bank holidays in England and Wales, a list of dates,
        or a dictionary of named lists.
    name
        What the series is, for the chart and the summary.
    period_start, period_end
        The span the table covers. ``period_end`` is exclusive.
    drivers
        A table of outside numbers that move the series and were not touched
        by the change, with a value for every step before and after it: the
        same measure at another site, temperature. They are allowed for, so
        that a rise everywhere is not read as the change. A driver that
        changes on the date of the change and at no other time is refused:
        the two cannot be told apart.
    drivers_when
        Name of the date column in ``drivers``. Defaults to the same as ``when``.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per hour, day or week: what happened, and
        after the change what would have been expected without it.
        ``.details["difference"]`` has the difference and its range as
        numbers; ``.details["placebo tests"]`` the same sum done at earlier
        dates, where the difference should be nothing.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=500, scale=0.3)
    >>> result = ht.impact(hospital.ed_attendances, when="arrived", change="2026-04-06", period_end=hospital.end)
    >>> difference = result.details["difference"]
    """
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    settle = whole_number(settle, "settle", minimum=0)
    moment = as_moment(change, "change")
    series = _ahead.read_series(table, when, value, how, freq, name, period_start, period_end)
    y, dates, unit, step = series.y, series.dates, series.unit, series.step

    before = int(np.searchsorted(dates + step, moment, side="right"))  # steps that had ended by the change
    first_after = int(np.searchsorted(dates, moment, side="left"))  # the first step to start at or after it
    if before == 0 or first_after >= len(dates):
        raise ColumnError(
            f"the change on {_when(moment, freq)} is not inside the data, which run from {_when(dates[0], freq)} to "
            f"{_when(dates[-1] + step, freq)}. There has to be history on both sides of it"
        )
    judged_from = first_after + settle
    if judged_from >= len(dates):
        raise ColumnError(
            f"settle={settle} leaves nothing to judge: there are only {len(dates) - first_after} whole {unit}s after the change"
        )
    if before < _MIN_BEFORE[freq]:
        raise ColumnError(
            f"there are only {before} whole {unit}s before the change on {_when(moment, freq)}; at least {_MIN_BEFORE[freq]} are "
            "needed to know what the series was doing before it"
        )
    steps_judged = len(dates) - judged_from
    position = np.arange(len(dates))
    after = position >= judged_from
    left_out = (position >= before) & ~after  # the step the change fell inside, and any settling time

    ctx = _ahead.context(series, dates, dates[:0], holidays, drivers, drivers_when, when)
    outside = None if ctx["drivers"] is None else ctx["drivers"].reindex(dates).to_numpy()
    counts = _holiday_counts(ctx["groups"], dates, freq)
    effects = _holiday_effects(y, counts, _SEASON[freq], series.never_negative)
    ordinary = _apply_holidays(y, counts, effects, series.never_negative, undo=True)  # holidays taken out

    fitted = _step(ordinary, dates, freq, outside, left_out, after)
    if fitted.get("confounded"):
        raise ColumnError(
            "the change cannot be told apart from "
            + ("a driver" if outside is not None else "the rest of the model")
            + f": something else in the model moves on {_when(moment, freq)} and at no other time, so the data cannot say how much "
            "of the difference belongs to which. "
            + ("If a driver is a second change made on the same date, leave it out: the answer is then the two together, "
               "which is all these data can give" if outside is not None else "Give more history either side of the change")
        )
    if fitted.get("exact"):
        raise ColumnError(
            "the series follows its pattern exactly, with nothing left over, so there is no ordinary variation to judge "
            "a difference against. This usually means the numbers are a plan or a formula and not a record of what happened"
        )
    if fitted["freedom"] < 10:
        raise ColumnError(
            f"{len(dates)} {unit}s is too few to fit the weekly pattern and a step and have anything left to judge the step "
            "by. Give more history"
        )
    difference, error, freedom, wander = fitted["step"], fitted["error"], fitted["freedom"], fitted["wander"]
    tail = (1 - level) / 2
    quantile = _ahead.t_quantile(1 - tail, freedom)
    reach = quantile * error
    observed = float(y[after].mean())
    counterfactual = observed - difference
    # the line that would have been expected: the pattern, at the level that makes its average what the step implies
    without = fitted["pattern"] + (ordinary[after].mean() - difference - fitted["pattern"][after].mean())
    expected = _apply_holidays(without, counts, effects, series.never_negative)
    since = np.clip(position - before + 1, 0, None)  # the further from the last step before the change, the less is known
    room = quantile * fitted["scatter"] * np.sqrt(1 + wander * since)
    lower, upper = expected - room, expected + room
    share = is_share(table, value, series.how)
    if series.never_negative:
        expected, lower, upper = (np.clip(a, 0, 1.0 if share else None) for a in (expected, lower, upper))
    excludes_zero = bool(abs(difference) > reach)

    # the same sum on the history before the change alone: stop the history early, and pretend the change came a
    # stretch before that, as long as the one judged. Done at several earlier dates; the answer should be nothing
    window = min(steps_judged, before // 3)
    placebos = []
    if window >= _MIN_AFTER[freq]:
        stop = before
        while stop - window >= max(window, _MIN_BEFORE[freq]) and len(placebos) < _MOST_PLACEBOS:
            rows = position[:stop]
            fake = _step(
                ordinary[rows], dates[rows], freq, None if outside is None else outside[rows], np.zeros(stop, dtype=bool),
                rows >= stop - window, span=(dates[-1] - dates[0]).days + 1,  # the same terms as the real fit
            )
            if fake["freedom"] >= 10:
                fake_reach = _ahead.t_quantile(1 - tail, fake["freedom"]) * fake["error"]
                clearly = abs(fake["step"]) > _ahead.t_quantile(0.995, fake["freedom"]) * fake["error"]  # stricter than the range shown
                placebos.append((dates[stop - window], fake["step"], fake["step"] - fake_reach, fake["step"] + fake_reach, bool(clearly)))
            stop -= window
    placebo = pd.DataFrame(placebos, columns=["pretend change on", f"difference per {unit}", "lower", "upper", "clearly a difference"])
    wrong = int(placebo["clearly a difference"].sum())
    placebo_fails = wrong >= 2 or (wrong == len(placebo) and wrong > 0)

    out = pd.DataFrame({"time": dates, "kind": "before", "value": y, "expected": np.nan, "lower": np.nan, "upper": np.nan, "difference": np.nan})
    out.loc[before:, "kind"] = "after"
    if judged_from > before:
        out.loc[before : judged_from - 1, "kind"] = "settling"
    out.loc[before:, "expected"], out.loc[before:, "lower"], out.loc[before:, "upper"] = expected[before:], lower[before:], upper[before:]
    out.loc[before:, "difference"] = (y - expected)[before:]

    changed = _when(moment, freq)
    headline = {
        "series": series.label,
        "change": changed,
        f"{unit}s judged after the change": steps_judged,
        f"mean per {unit} after the change": round(observed, 3),
        "expected without the change": round(counterfactual, 3),
        f"difference per {unit}": round(difference, 3),
        "difference range": _ahead.span(difference - reach, difference + reach),
        "difference as % of expected": round(100 * difference / counterfactual, 1) if counterfactual > 0 else float("nan"),
    }
    rows = [("per " + unit, difference, difference - reach, difference + reach)]
    if series.is_flow:
        headline["total difference"] = round(difference * steps_judged, 1)
        headline["total difference range"] = _ahead.span((difference - reach) * steps_judged, (difference + reach) * steps_judged)
        rows.append((f"total over {steps_judged} {unit}s", difference * steps_judged, (difference - reach) * steps_judged, (difference + reach) * steps_judged))
    headline["range excludes no difference"] = excludes_zero
    headline[f"level wanders each {unit} by"] = round(float(np.sqrt(wander) * fitted["scatter"]), 3)
    headline["placebo tests"] = len(placebo)
    headline["placebo tests that found a difference"] = wrong
    details = {"difference": pd.DataFrame(rows, columns=["measure", "difference", "lower", "upper"]), "placebo tests": placebo}
    if effects.size:
        details["holidays"] = pd.DataFrame({"holiday": list(ctx["groups"]), "effect": effects})

    span_days = (dates[-1] - dates[0]).days + 1
    pattern = "its weekly pattern" if _SEASON[freq] > 1 else "its level"
    pattern += (", its season (one smooth annual cycle)" if span_days >= 365 else "") + (" and a straight-line trend" if span_days >= 730 else "")
    assumptions = [
        f"The series is laid out by {unit}, from {_when(dates[0], freq)} to {_when(dates[-1], freq)}: {before} {unit}s before the change "
        f"on {changed} and {steps_judged} judged after it.",
        f"One model is fitted to all of it: {pattern}, a level, and one step at the change. The step is the difference "
        "reported. It is one figure for the whole time judged: a change that grew or faded is averaged.",
        (f"The level is allowed to wander from one {unit} to the next, and how much is learned from the data. Here it does not: "
         f"the series keeps to its pattern, so all the history before the change says where it would have been."
         if wander == 0 else
         f"The level is allowed to wander from one {unit} to the next, and how much is learned from the data. Here it does: "
         f"each {unit} the level moves by about {np.sqrt(wander) * fitted['scatter']:.3g}, against a scatter of {fitted['scatter']:.3g} around it. "
         f"A series that wanders says less about where it would have been, the more so the longer after the change, and "
         "the range is wider for it."),
        "What would have been expected is the same model with the step taken out.",
        "The difference is everything that was different after the date, not only the change you have in mind: anything "
        "else that began at about the same time is in it too, and nothing here can tell them apart.",
        "The range is not moved or narrowed to fit: if the placebo tests show the method finding changes that were not "
        "there, that is reported as a failed check and the difference is left as it came out.",
    ]
    if span_days < 730:
        assumptions.append(
            "Less than two years of data, so no trend is fitted: if the series was already rising or falling before the "
            "change, that movement is counted as part of the difference. The placebo tests are the guard against this."
        )
    if span_days < 365:
        assumptions.append("Less than a year of data, so no season could be allowed for.")
    if judged_from > before:
        parts = ([f"the {unit} the change fell inside"] if first_after > before else []) + ([f"the {settle} {unit}s after it given as settling time"] if settle else [])
        assumptions.append("Left out of the fit and the judgement: " + " and ".join(parts) + ".")
    if ctx["groups"]:
        assumptions.append("Holidays (" + ", ".join(ctx["groups"]) + ") are each given one effect and taken out before the model is fitted.")
    if outside is not None:
        assumptions.append(
            "Drivers (" + ", ".join(repr(c) for c in ctx["drivers"].columns) + ") are taken to be untouched by the change, and "
            "the difference is what is left once they are allowed for. If the change moved a driver too, some of its effect is hidden."
        )
    assumptions += series.info["notes"]
    if series.info["outside"]:
        assumptions.append(f"{series.info['outside']} rows were left out: they fall outside the period" + (", or in a week that is not complete." if freq == "W" else "."))
    if series.info["undated"]:
        assumptions.append(f"{series.info['undated']} rows had no date and were left out.")

    months_before = {d.month for d in dates[:before]}
    unseen = sorted({d.month for d in dates[after]} - months_before)
    gap = series.info["longest_gap"]
    gap_matters = gap > _LONG_GAP[freq] and (not series.is_flow or y.mean() > 5)
    checks = [
        Check(
            "enough time after the change to judge it",
            steps_judged >= _MIN_AFTER[freq],
            f"{steps_judged} {unit}s judged" + ("" if steps_judged >= _MIN_AFTER[freq] else f": fewer than {_MIN_AFTER[freq]} is too soon to tell a change from a good or bad spell"),
        ),
        Check(
            "the months judged were also seen before the change",
            not unseen,
            "every month judged is in the history before the change" if not unseen else
            "not seen before the change: " + ", ".join(pd.Timestamp(2000, m, 1).strftime("%B") for m in unseen)
            + ". What is usual for those months is unknown, so a seasonal rise or fall would be read as the change",
        ),
        Check(
            "placebo tests find no change where none was made",
            len(placebo) > 0 and not placebo_fails,
            "too little history before the change to run any: the range is untested on this series" if placebo.empty else
            f"{wrong} of {len(placebo)} pretend changes, each judged over {window} {unit}s of the history before the real one, came out as clearly a difference (beyond a 99% range)"
            + ("" if not placebo_fails else ": the series moves in ways the model does not capture (a trend, a season that is not "
               "smooth, a run of unusual weeks), so the real range is too narrow. See details['placebo tests']"),
        ),
        *([Check(
            "the change can be told apart from the drivers",
            fitted["crowded"] >= _OWN,
            f"{fitted['crowded']:.0%} of what marks out the change is left once the drivers are allowed for"
            + ("" if fitted["crowded"] >= _OWN else
               ": a driver moves at almost the same time as the change and hardly at any other, so the data can barely say "
               "which of the two did what. The range is far wider than it would be without that driver, and the figure "
               "in the middle of it means little"),
        )] if outside is not None else []),
        *([Check(
            "what would have been expected is a share that could happen",
            0 <= counterfactual <= 1,
            f"expected without the change: {counterfactual:.3g}"
            + ("" if 0 <= counterfactual <= 1 else
               ", which no share can be. One step of the same size is fitted however close the series is to 0 or 1; this "
               "near to the end of its range, the difference is overstated"),
        )] if share else []),
        Check(
            "no long gaps in the data",
            not gap_matters,
            f"longest run of empty {unit}s: {gap}" + (" (looks like missing data, which would be read as real)" if gap_matters else ""),
        ),
    ]
    if freq == "D" and period_end is None and series.info["last_day_ends_early"] is not None:
        last, _ = series.info["last_day_ends_early"]
        checks.append(Check(
            "the last day is complete", False,
            f"the last row is at {last:%H:%M} on {last:%Y-%m-%d}: if the extract was taken part-way through the day, "
            f"pass period_end='{last:%Y-%m-%d}' to leave that day out, or it counts as a quiet day after the change",
        ))
    copied = copied_rows_check(table, series.info["columns_used"])
    if copied:
        checks.append(copied)

    settings = record_settings(
        "impact", table, {"when": when, "value": value}, change=moment, how=series.how, freq=freq, level=level, settle=settle,
        name=name, period_start=period_start, period_end=period_end,
        holidays=holidays if isinstance(holidays, str) or holidays is None else "given",
        drivers=None if outside is None else list(ctx["drivers"].columns), drivers_when=drivers_when,
    )
    return Result("impact", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
