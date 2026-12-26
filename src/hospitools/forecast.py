"""Forecast an hourly, daily or weekly series, choosing the method by backtest.

Several methods are tried. Each is tested by pretending the last few blocks of
history have not happened yet, forecasting them, and comparing with what
actually happened (a rolling backtest). The method that did best is used, and
its misses set the width of the prediction interval.

Three simple methods are built in. Two more (gradient boosting and Prophet) are
used if you ask for them and the libraries are installed.
"""

from __future__ import annotations

import importlib.util
import time
import warnings
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from hospitools.calendars import holiday_groups
from hospitools.charts import Chart, Layer
from hospitools._core import monday_of, read_intervals, record_settings, steps, whole_weeks
from hospitools.columns import MISSING_GROUP, ColumnError, as_moment, is_share as _is_share, refuse_group_called_all, copied_rows_check, finite_numbers, resolve_columns, whole_number
from hospitools.results import Check, Result

_SEASON = {"h": 168, "D": 7, "W": 1}  # how many steps before the weekly pattern repeats
_STEP = {"h": pd.Timedelta(hours=1), "D": pd.Timedelta(days=1), "W": pd.Timedelta(days=7)}
_UNIT = {"h": "hour", "D": "day", "W": "week"}
_HORIZON = {"h": 168, "D": 28, "W": 13}
_MIN_HISTORY = {"h": 672, "D": 28, "W": 8}
_MIN_TRAIN = {"h": 1344, "D": 56, "W": 12}
_LONG_GAP = {"h": 48, "D": 7, "W": 4}
_MAX_FOLDS = 6
_BUILT_IN = ("recent average", "smoothing", "regression")
_OPTIONAL = {"boosting": ("sklearn", "scikit-learn", "boosting"), "prophet": ("prophet", "prophet", "prophet")}
_HOW = ("count", "sum", "mean", "last")
_SIMPLEST_FIRST = ("recent average", "smoothing", "regression", "boosting", "prophet")
_CLEAR_MARGIN = 0.03  # a more complicated method has to beat a simpler one by this much to be chosen


# ---- turning a table into a regular series ---------------------------------------------------


def _to_series(table, when, value, how, freq, period_start, period_end):
    read = read_intervals(
        table, when, values={"value": value}, period_start=period_start, period_end=period_end, drop_undated=True
    )
    undated = read.undated
    data = read.data.sort_values("start", kind="stable")
    stamp = data["start"]
    grain = "h" if freq == "h" else "D"  # the span is measured in hours or in days
    has_times = bool((stamp != stamp.dt.floor(grain)).any())

    start = read.period_start.floor(grain) if read.period_start is not None else stamp.min().floor(grain)
    if read.period_end is not None:
        end = read.period_end.floor(grain)
    elif freq == "h" and has_times:
        end = stamp.max().floor("h")  # the hour the extract was taken in is unfinished: leave it out
    else:
        end = stamp.max().floor(grain) + _STEP[grain]
    if end <= start:
        raise ColumnError("period_end must be after period_start")

    bucket = stamp.dt.floor(grain)
    # each total is labelled with the start of its step; weeks are whole, Monday to Sunday
    if freq == "W":
        bucket = monday_of(stamp)
        index = whole_weeks(start, end)
    else:
        index = steps(start, end, _STEP[freq])

    keep = (stamp >= start) & (stamp < end)
    outside = int((~(keep & bucket.isin(index))).sum())
    if value:
        amounts = finite_numbers(data["value"], value)
        if amounts.isna().any():
            raise ColumnError(
                f"column {value!r} is empty in {int(amounts.isna().sum())} rows that have a date. "
                "Remove those rows, or fill them in, so that it is clear what they mean"
            )
    else:
        amounts = pd.Series(1.0, index=data.index)
    grouped = amounts[keep].groupby(bucket[keep])
    series = {"count": grouped.size, "sum": grouped.sum, "mean": grouped.mean, "last": grouped.last}[how]()
    series = series.reindex(index).astype(float)

    empty = series.isna().to_numpy()
    if how in ("count", "sum"):
        series = series.fillna(0.0)
        empty = series.to_numpy() == 0
    else:
        series = series.interpolate(limit_direction="both")
    runs = pd.Series(empty.astype(int)).groupby((~empty).cumsum()).sum()
    info = {
        "undated": undated,
        "empty": int(empty.sum()),
        "longest_gap": int(runs.max()) if len(runs) else 0,
        "last_day_ends_early": None,
        "notes": read.notes,
        "outside": outside,
        "columns_used": read.columns_used,
        "all_midnight": bool((stamp == stamp.dt.normalize()).all()),
        "most_rows": int(grouped.size().max()) if len(grouped) else 0,
    }
    if freq == "D" and period_end is None and has_times and len(series) > 14:
        # if the extract was taken part-way through its last day, that day will look quiet
        hours = (stamp - stamp.dt.normalize()).dt.total_seconds() / 3600
        latest = hours.groupby(stamp.dt.normalize()).max()
        usual = float(latest.iloc[-29:-1].median())
        if latest.iloc[-1] < usual - 3:
            info["last_day_ends_early"] = (stamp.max(), usual)
    return series, info


def _position(dates, freq):
    """Where each step sits in the weekly pattern: hour of the week, day of the week, or nothing."""
    if freq == "h":
        return np.asarray(dates.day_of_week * 24 + dates.hour)
    if freq == "D":
        return np.asarray(dates.day_of_week)
    return np.zeros(len(dates), dtype=int)


# ---- holidays --------------------------------------------------------------------------------


def _resolve_holidays(holidays, first, last):
    """Turn the ``holidays`` argument into named groups of dates."""
    if holidays is None:
        return {}
    if isinstance(holidays, str):
        if holidays != "england":
            raise ValueError("holidays must be 'england', a list of dates, or a dictionary of named lists of dates")
        return holiday_groups(first.year, last.year)
    if not isinstance(holidays, Mapping):
        holidays = {"holiday": holidays}
    try:
        groups = {str(name): pd.DatetimeIndex(pd.to_datetime(list(days))).normalize() for name, days in holidays.items()}
    except (ValueError, TypeError) as err:
        raise ValueError(f"holidays must be dates, such as ['2026-12-25']: {err}") from err
    return {name: days for name, days in groups.items() if len(days)}


def _holiday_counts(groups, dates, freq):
    """For each step, how many holiday days of each group fall inside it."""
    counts = np.zeros((len(dates), len(groups)))
    for j, days in enumerate(groups.values()):
        if freq == "W":
            weeks = days - pd.to_timedelta(days.day_of_week, unit="D")
            counts[:, j] = pd.Series(1, index=weeks).groupby(level=0).sum().reindex(dates, fill_value=0).to_numpy()
        else:
            counts[:, j] = dates.normalize().isin(days)
    return counts


def _holiday_effects(y, counts, m, multiplicative):
    """How far holiday steps sit from ordinary steps at the same point in the week, per holiday group."""
    n, g = counts.shape
    effects = np.zeros(g)
    if g == 0:
        return effects
    is_holiday = counts.sum(axis=1) > 0
    rows, gaps = [], []
    for t in np.flatnonzero(is_holiday):
        near = [t + k * m for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
        near = [j for j in near if 0 <= j < n and not is_holiday[j]]
        if not near:
            continue
        usual = float(np.median(y[near]))
        if multiplicative and usual <= 0:
            continue
        rows.append(counts[t])
        gaps.append((y[t] - usual) / usual if multiplicative else y[t] - usual)
    if rows:
        effects, *_ = np.linalg.lstsq(np.array(rows), np.array(gaps), rcond=None)
    return effects


def _apply_holidays(values, counts, effects, multiplicative, undo=False):
    if not counts.shape[1]:
        return values
    if multiplicative:
        factor = np.clip(1 + counts @ effects, 0.05, None)
        return values / factor if undo else values * factor
    shift = counts @ effects
    return values - shift if undo else values + shift


# ---- the methods: each takes history and returns the next values ------------------------------


def _recent_average(y, dates, future, ctx):
    """The average of the last four values at the same point in the week."""
    pos, m = _position(dates, ctx["freq"]), _SEASON[ctx["freq"]]
    by_position = np.full(m, y[-4:].mean())
    for p in np.unique(pos):
        by_position[p] = y[pos == p][-4:].mean()
    return by_position[_position(future, ctx["freq"])]


def _smoothing_run(y, m, alpha, gamma):
    """Exponential smoothing with a level and (when m > 1) an additive weekly pattern."""
    level = y[:m].mean()
    season = list(y[:m] - level)
    sse = 0.0
    for t in range(m, len(y)):
        s = season[t % m]
        error = y[t] - (level + s)
        sse += error * error
        level += alpha * error
        season[t % m] = s + gamma * (1 - alpha) * error
    return sse, level, season


def _smoothing(y, dates, future, ctx):
    m = _SEASON[ctx["freq"]]
    y = y[-(len(y) - (len(y) - 4368) // m * m) :] if len(y) > 4368 else y  # recent history is all it uses
    gammas = (0.05, 0.1, 0.2, 0.4) if m > 1 else (0.0,)
    best = None
    for alpha in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        for gamma in gammas:
            sse, level, season = _smoothing_run(y, m, alpha, gamma)
            if best is None or sse < best[0]:
                best = (sse, level, season)
    _, level, season = best
    n = len(y)
    return np.array([level + season[(n + k) % m] for k in range(len(future))])


def _design(dates, origin, freq, span_days):
    m = _SEASON[freq]
    columns = [np.ones(len(dates))]
    if m > 1:
        pos = _position(dates, freq)
        dummies = np.zeros((len(dates), m - 1))
        rows = np.flatnonzero(pos > 0)
        dummies[rows, pos[rows] - 1] = 1.0
        columns.append(dummies)
    if span_days >= 365:  # at least one full year before an annual cycle can be seen
        angle = 2 * np.pi * np.asarray(dates.day_of_year) / 365.25
        columns += [np.sin(angle), np.cos(angle)]
    if span_days >= 730:  # two years before a trend can be told apart from the annual cycle
        columns.append(np.asarray((dates - origin) / pd.Timedelta(days=365.25)))
    return np.column_stack(columns)


def _regression(y, dates, future, ctx):
    """Least squares on the weekly pattern, annual cycle and trend, using whichever the history is long enough for."""
    span = (dates[-1] - dates[0]).days + 1
    coefficients, *_ = np.linalg.lstsq(_design(dates, dates[0], ctx["freq"], span), y, rcond=None)
    return _design(future, dates[0], ctx["freq"], span) @ coefficients


def _boosting_features(y, dates_all, origins, steps, m, freq):
    """One row per (forecast made at ``origin``, ``step`` ahead). Everything is relative to the recent level."""
    window = max(4 * m, 4)
    sums = np.concatenate([[0.0], np.cumsum(y)])
    o = np.repeat(origins, len(steps))
    k = np.tile(steps, len(origins))
    target = o + k - 1
    level = (sums[o] - sums[o - window]) / window
    back = target - m * np.ceil(k / m).astype(int)  # the latest step before the origin at the same point in the week
    profile = np.mean([y[back - i * m] for i in range(4)], axis=0) - level
    when = dates_all[target]
    features = np.column_stack(
        [k, _position(when, freq), np.asarray(when.day_of_year), profile, y[o - 1] - level, level]
    )
    return features, level, target


def _boosting(y, dates, future, ctx):
    """Gradient-boosted trees that learn how each step ahead differs from the recent level."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    freq, m, h, n = ctx["freq"], _SEASON[ctx["freq"]], len(future), len(y)
    window = max(4 * m, 4)
    steps = np.arange(1, h + 1)
    first = max(window, 4 * m)
    origins = np.arange(first, n - h + 1)
    if len(origins) < 20:
        raise ValueError("too little history for boosting")
    origins = origins[:: max(1, len(origins) * h // 30000)]  # cap the training table at about 30,000 rows
    dates_all = dates.append(future)
    x, level, target = _boosting_features(y, dates_all, origins, steps, m, freq)
    model = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False, random_state=0
    )
    model.fit(x, y[target] - level)
    x_new, level_new, _ = _boosting_features(np.concatenate([y, np.zeros(h)]), dates_all, np.array([n]), steps, m, freq)
    return level_new + model.predict(x_new)


def _prophet(y, dates, future, ctx):
    """Prophet: a trend with changepoints plus weekly and annual patterns."""
    import logging

    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    from prophet import Prophet

    freq = ctx["freq"]
    holidays = ctx["prophet_holidays"] if freq == "D" else None  # otherwise taken out beforehand
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(weekly_seasonality=freq != "W", daily_seasonality=freq == "h", holidays=holidays)
        model.fit(pd.DataFrame({"ds": dates, "y": y}))
        return model.predict(pd.DataFrame({"ds": future}))["yhat"].to_numpy()


_METHODS = {
    "recent average": _recent_average,
    "smoothing": _smoothing,
    "regression": _regression,
    "boosting": _boosting,
    "prophet": _prophet,
}


def _installed(name):
    return importlib.util.find_spec(_OPTIONAL[name][0]) is not None


def _resolve_methods(methods):
    if methods == "default":
        return list(_BUILT_IN)
    if methods == "all":
        return list(_BUILT_IN) + [name for name in _OPTIONAL if _installed(name)]
    names = [methods] if isinstance(methods, str) else list(methods)
    for name in names:
        if name not in _METHODS:
            raise ValueError(f"unknown method {name!r}: choose from {list(_METHODS)}, 'default' or 'all'")
        if name in _OPTIONAL and not _installed(name):
            _, package, extra = _OPTIONAL[name]
            raise ImportError(f"the {name!r} method needs {package}: pip install 'hospitools[{extra}]'")
    if not names:
        raise ValueError("methods cannot be empty")
    return list(dict.fromkeys(names))


def _run(name, y, dates, future, ctx):
    """Run one method, holding a share between nothing and all of them.

    The limit is applied here, so that a forecast made to test a method and the forecast that is reported are held
    in the same way, and a method is judged on what it would really have said.
    """
    values = _unbounded_run(name, y, dates, future, ctx)
    return np.clip(values, 0.0, 1.0) if ctx.get("share") else values


def _unbounded_run(name, y, dates, future, ctx):
    """Run one method, taking holidays out of the history first and putting them back into the forecast."""
    groups, freq = ctx["groups"], ctx["freq"]
    if not groups or (name == "prophet" and freq == "D"):  # Prophet handles daily holidays itself
        return _with_drivers(name, y, dates, future, ctx)
    counts = _holiday_counts(groups, dates, freq)
    effects = _holiday_effects(y, counts, _SEASON[freq], ctx["multiplicative"])
    cleaned = _apply_holidays(y, counts, effects, ctx["multiplicative"], undo=True)
    ahead = _with_drivers(name, cleaned, dates, future, ctx)
    return _apply_holidays(ahead, _holiday_counts(groups, future, freq), effects, ctx["multiplicative"])


# ---- drivers: outside numbers whose future values the caller supplies -------------------------


def _read_drivers(drivers, drivers_when, when, freq, dates, future):
    """The drivers laid out one row per step, over the history and the forecast. Refuses any step without a value."""
    if not isinstance(drivers, pd.DataFrame):
        raise ColumnError("drivers must be a table (a pandas DataFrame) with a date column and one column per driver")
    date_column = drivers_when or (when if when in drivers.columns else None)
    if date_column is None or date_column not in drivers.columns:
        raise ColumnError(
            f"the drivers table has no column called {drivers_when or when!r}. Say which column holds its dates with drivers_when="
        )
    names = [c for c in drivers.columns if c != date_column]
    if not names:
        raise ColumnError("the drivers table has a date column and nothing else: add one column per driver")
    stamp = resolve_columns(drivers, ["when"], {"when": date_column}, datetimes=["when"])["when"]
    if stamp.isna().any():
        raise ColumnError(f"{int(stamp.isna().sum())} rows of the drivers table have no date")
    values = pd.DataFrame({str(n): finite_numbers(drivers[n], str(n)).to_numpy() for n in names})
    step = stamp.dt.floor("h" if freq == "h" else "D").to_numpy()
    if freq == "W":
        step = monday_of(stamp).to_numpy()
    laid = values.groupby(step).mean()  # several rows in one step (hourly weather for a daily forecast) are averaged
    laid = laid.reindex(dates.append(future))
    for n in laid.columns:
        gaps = laid.index[laid[n].isna().to_numpy()]
        if len(gaps):
            where = "the forecast" if gaps[0] > dates[-1] else "the history"
            raise ColumnError(
                f"driver {n!r} has no value for {len(gaps)} {_UNIT[freq]}s, the first being {gaps[0]:%Y-%m-%d %H:%M} in {where}. "
                "A driver needs a value for every step of the history and of the forecast: its future values are yours "
                "to supply, from a plan or from someone else's forecast"
            )
        if np.ptp(laid[n].to_numpy()[: len(dates)]) == 0:
            raise ColumnError(
                f"driver {n!r} has the same value throughout the history, so there is nothing to learn its effect from. "
                "For a change with no precedent, forecast without it and adjust the result by an assumption of your own"
            )
    return laid


def _driver_effects(y, dates, ctx):
    """What each driver adds per unit, beyond the weekly pattern, the season and the trend, and the history's averages."""
    matrix = ctx["drivers"].reindex(dates).to_numpy()
    centre = matrix.mean(axis=0)
    span = (dates[-1] - dates[0]).days + 1
    design = _design(dates, dates[0], ctx["freq"], span)
    coefficients, *_ = np.linalg.lstsq(np.column_stack([design, matrix - centre]), y, rcond=None)
    return coefficients[design.shape[1] :], centre


def _with_drivers(name, y, dates, future, ctx):
    """Run one method on the history with known changes and the drivers' effects taken out, then put them back."""
    assumed = ctx.get("assumed")
    if assumed is not None:
        # a change whose size was stated: take it out of the history it covers, and add it to the future it covers
        ctx = ctx | {"assumed": None}
        return _with_drivers(name, y - assumed.reindex(dates).to_numpy(), dates, future, ctx) + assumed.reindex(future).to_numpy()
    if ctx.get("drivers") is None:
        return _METHODS[name](y, dates, future, ctx)
    effects, centre = _driver_effects(y, dates, ctx)
    if ctx.get("record") is not None:
        ctx["record"]["effects"] = effects  # the ones the forecast is built on, to be reported and no others
    cleaned = y - (ctx["drivers"].reindex(dates).to_numpy() - centre) @ effects
    ahead = _METHODS[name](cleaned, dates, future, ctx)
    return ahead + (ctx["drivers"].reindex(future).to_numpy() - centre) @ effects


def _read_changes(changes, dates, future, freq):
    """Known steps in the level: those to learn, as columns that are 0 before and 1 after; those stated, as one offset."""
    everything = dates.append(future)
    learned = pd.DataFrame(index=everything)
    if changes is None:
        return learned, None
    stated = pd.Series(0.0, index=everything)
    seen_at = set()
    room = 2 * _SEASON[freq]
    for change in changes:
        moment = as_moment(change, "changes")
        if moment in seen_at:
            raise ValueError(f"the change at {_when(moment, freq)} is given twice")
        seen_at.add(moment)
        position = int(np.searchsorted(everything, moment))
        if isinstance(changes, Mapping):
            size = changes[change]
            if isinstance(size, bool) or not isinstance(size, (int, float)) or not np.isfinite(size):
                raise ValueError(f"the size of the change on {moment:%Y-%m-%d} must be a number, got {size!r}")
            if not 0 < position < len(everything):
                raise ValueError(
                    f"the change on {moment:%Y-%m-%d} is outside the history and the forecast ({everything[0]:%Y-%m-%d} to "
                    f"{everything[-1]:%Y-%m-%d}), so it would change nothing"
                )
            stated.iloc[position:] += float(size)
            continue
        if position >= len(dates):
            raise ValueError(
                f"the change on {moment:%Y-%m-%d} is after the history ends ({dates[-1]:%Y-%m-%d}), so its size cannot be learned. "
                "State it yourself: changes={" + f"'{moment:%Y-%m-%d}'" + ": size per " + _UNIT[freq] + "}"
            )
        if position < room or len(dates) - position < room:
            raise ValueError(
                f"the change on {moment:%Y-%m-%d} has fewer than {room} {_UNIT[freq]}s of history on one side of it: too few to "
                "tell a step from an ordinary run of high or low values. State its size yourself, or leave it out"
            )
        learned[f"change on {_when(moment, freq)}"] = (np.arange(len(everything)) >= position).astype(float)
    return learned, (stated if isinstance(changes, Mapping) and len(changes) else None)


def _when(moment: pd.Timestamp, freq: str) -> str:
    """A moment as text, to the hour when forecasting by the hour: two changes on one day are two changes."""
    return f"{moment:%Y-%m-%d %H:%M}" if freq == "h" else f"{moment:%Y-%m-%d}"


def _t_quantile(p: float, df: int) -> float:
    """A quantile of Student's t, to allow for a spread worked out from only a handful of values."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(p)
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def _by_group(table, group, **arguments):
    """Forecast the whole, then each group over the same span, and put them in one result."""
    if not isinstance(table, pd.DataFrame) or group not in table.columns:
        raise ColumnError(f"the table has no column called {group!r} to forecast by")
    labels = table[group].astype(object).where(table[group].notna(), MISSING_GROUP).astype(str)
    refuse_group_called_all(labels, group)
    names = sorted(labels.unique())
    if len(names) > 50:
        raise ColumnError(f"{group!r} has {len(names)} different values: too many to forecast one by one. Use a broader grouping")
    whole = forecast(table, **arguments)
    step = _STEP[arguments["freq"]]
    seen = whole.table.loc[whole.table["kind"] == "observed", "time"]
    span = {"period_start": seen.iloc[0], "period_end": seen.iloc[-1] + step}  # every group over exactly the whole's span
    unit, is_flow = _UNIT[arguments["freq"]], "forecast total" in whole.headline
    parts, rows, failed, refused = [], [], [], []
    for name_ in names:
        row = {"group": name_, "rows": int((labels == name_).sum())}
        try:
            one = forecast(table[(labels == name_).to_numpy()], **(arguments | span))
        except ColumnError as problem:
            refused.append(name_)
            rows.append(row | {"method": "not forecast", "why": str(problem)})
            continue
        part = one.table.copy()
        part.insert(0, "group", name_)
        parts.append(part)
        row |= {"method": one.headline["method"], f"forecast mean per {unit}": one.headline[f"forecast mean per {unit}"]}
        if is_flow:
            row |= {"forecast total": one.headline["forecast total"], "forecast total range": one.headline.get("forecast total range", "")}
        row |= {
            "typical miss (mean absolute error)": one.headline.get("typical miss (mean absolute error)", np.nan),
            "checks passed": f"{sum(c.passed for c in one.checks)} of {len(one.checks)}",
            "failed checks": "; ".join(c.name for c in one.checks if not c.passed),
        }
        if not one.ok:
            failed.append(name_)
        rows.append(row)
    everything = whole.table.copy()
    everything.insert(0, "group", "all")
    by_group = pd.DataFrame(rows)
    headline = dict(whole.headline) | {"groups": len(names)}
    checks = list(whole.checks)
    assumptions = list(whole.assumptions) + [
        f"Each of the {len(names)} values of {group!r} is forecast on its own, over the same span as the whole, by whichever "
        "method did best for it. The whole is forecast directly too, and is not the groups added up: the two need not "
        "agree, and for the whole the direct forecast is the one to use."
    ]
    if is_flow and not refused:
        added = float(by_group["forecast total"].sum())
        headline["sum of the groups' forecast totals"] = round(added, 1)
        gap = abs(added - whole.headline["forecast total"]) / max(abs(whole.headline["forecast total"]), 1e-9)
        checks.append(
            Check(
                "the groups add up to about the whole",
                bool(gap <= 0.05),
                f"the groups' forecasts add to {added:,.0f} against {whole.headline['forecast total']:,.0f} for the whole, {gap:.1%} apart"
                + ("" if gap <= 0.05 else ". Some groups are being forecast badly: see which in .details['by group']"),
            )
        )
    checks.append(
        Check(
            "every group could be forecast and passed its own checks",
            not failed and not refused,
            "all of them"
            if not failed and not refused
            else "; ".join(
                text for text in (
                    f"not forecast: {', '.join(refused)}" if refused else "",
                    f"failed a check: {', '.join(failed)}" if failed else "",
                ) if text
            ) + ". See .details['by group']",
        )
    )
    if MISSING_GROUP in names:
        checks.append(Check("every row has a group", False, f"{int((labels == MISSING_GROUP).sum())} rows have no {group!r}. They are forecast under {MISSING_GROUP!r}"))
    settings = dict(whole.settings) | {f"column used as group": group}
    return Result(
        "forecast", headline, pd.concat([*parts, everything], ignore_index=True), assumptions, checks,
        details={"by group": by_group} | dict(whole.details), settings=settings,
        _plotter=lambda result: _plot(Result("forecast", whole.headline, whole.table, [], [])),
    )


def _add_up(result: Result, total, group, unit, level) -> Result:
    """Scale a finished forecast so that it meets an agreed total, and so that its groups add up to the whole.

    Nothing is refitted. The whole keeps the shape it was forecast with and is moved up or down to the agreed
    total; each group then keeps its own shape and its share of each step, and is moved to meet the whole.
    """
    table = result.table.copy()
    ahead = (table["kind"] == "forecast").to_numpy()
    numbers = [c for c in ("value", "lower", "upper", "plan") if c in table.columns]
    whole = ahead & (table["group"] == "all").to_numpy() if group else ahead
    headline, details = dict(result.headline), dict(result.details)
    assumptions, checks = list(result.assumptions), list(result.checks)
    free_total = float(table.loc[whole, "value"].sum())
    if total != "whole" and not free_total > 0:
        raise ValueError(
            f"the forecast from the history comes to {free_total:g} over the period ahead, so there is no pattern to spread a total "
            f"of {float(total):g} over. An agreed total scales a forecast, and zero cannot be scaled: forecast a series that has activity in it"
        )

    if total != "whole":
        factor = float(total) / free_total
        table.loc[whole, numbers] = table.loc[whole, numbers].to_numpy(dtype=float) * factor
        headline["forecast total before the agreed total"] = round(free_total, 1)
        headline["forecast total"] = round(float(total), 1)
        headline[f"forecast mean per {unit}"] = round(float(table.loc[whole, "value"].mean()), 1)
        for key in (f"plan-to mean per {unit}", "plan-to total"):
            if key in headline:
                headline[key] = round(headline[key] * factor, 1)
        supported = None
        if "total" in details:
            low, high = float(details["total"]["low"].iloc[0]), float(details["total"]["high"].iloc[0])
            supported = low <= float(total) <= high
            headline["forecast total range"] = f"{low * factor:,.0f} to {high * factor:,.0f}"
            details["total"] = details["total"].assign(**{"forecast total": float(total), "low": low * factor, "high": high * factor, "before the agreed total": free_total})
        checks.append(
            Check(
                "the agreed total is one the history supports",
                bool(supported),  # with no range to set it beside, it has not been shown to be
                f"the history alone gives {free_total:,.0f}"
                + (
                    f", and {float(total):,.0f} was agreed. No range could be worked out for the history's own total (too little "
                    "history to test the method on), so nothing here shows that the agreed figure is one the history supports"
                    if supported is None
                    else f" ({low:,.0f} to {high:,.0f}), and {float(total):,.0f} was agreed"
                    + ("" if supported else f": outside that range. The forecast is the agreed figure spread over the {unit}s, not what the history expects")
                ),
            )
        )
        assumptions.append(
            f"You gave a total of {float(total):,.0f} for the period ahead. The forecast from the history alone came to {free_total:,.0f}; "
            f"every {unit} of it, and its range, is multiplied by {factor:.3f} to meet your figure. The pattern from {unit} to {unit} is "
            "the history's; the level is yours."
        )

    if group:
        by_group = details["by group"].copy()
        refused = by_group.loc[by_group["method"] == "not forecast", "group"].tolist()
        if refused:
            raise ColumnError(
                f"the groups cannot be made to add up, because {', '.join(map(str, refused))} could not be forecast at all "
                "(see why with total left out, in .details['by group']). Leave those rows out, or merge them into another group"
            )
        parts = ahead & ~whole
        target = table.loc[whole].set_index("time")["value"]
        added = table.loc[parts].groupby("time")["value"].sum()
        # where the groups' forecasts for a step come to nothing, there are no shares to split by: use their shares of the period
        shares = table.loc[parts].groupby("group")["value"].sum()
        even = shares / shares.sum() if shares.sum() > 0 else pd.Series(1 / len(shares), index=shares.index)
        times, names = table.loc[parts, "time"], table.loc[parts, "group"]
        step_total, step_added = target.reindex(times).to_numpy(), added.reindex(times).to_numpy()
        before = table.loc[parts, "value"].to_numpy(dtype=float)
        scale = np.where(step_added > 0, step_total / np.where(step_added > 0, step_added, 1.0), np.nan)
        for column in numbers:
            old = table.loc[parts, column].to_numpy(dtype=float)
            table.loc[parts, column] = np.where(step_added > 0, old * scale, step_total * even.reindex(names).to_numpy())
        after = table.loc[parts].groupby("group")["value"]
        by_group["forecast total before adding up"] = by_group["forecast total"]
        by_group["forecast total"] = by_group["group"].map(after.sum()).round(1)
        by_group[f"forecast mean per {unit}"] = by_group["group"].map(after.mean()).round(1)
        by_group = by_group.drop(columns="forecast total range")  # it was the range before adding up; each group's range by step is in the table
        by_group["multiplied by"] = (by_group["forecast total"] / by_group["forecast total before adding up"]).round(3)
        details["by group"] = by_group
        headline["sum of the groups' forecast totals"] = round(float(table.loc[parts, "value"].sum()), 1)
        gap = float(np.abs(table.loc[parts].groupby("time")["value"].sum() - target).max())
        checks.append(
            Check(
                f"the groups add up to the whole in every {unit}",
                bool(gap <= 1e-6 * max(abs(float(target.sum())), 1.0)),
                f"the largest difference in any {unit} is {gap:.2g}",
            )
        )
        drift = float(np.nanmax(np.abs(scale - 1))) if np.isfinite(scale).any() else 0.0
        assumptions.append(
            f"The groups are made to add up to the whole in every {unit}. The whole is forecast directly, which is the more "
            f"reliable of the two; each group's forecast and range for a {unit} are multiplied by whatever makes the groups "
            f"meet it, so every group keeps its share of that {unit}. The largest change to any {unit} was {drift:.1%}. "
            "The check 'the groups add up to about the whole' shows how far apart they were before."
        )
    settings = dict(result.settings) | {"total": total}
    def plotter(made: Result) -> Chart:
        drawn = made.table[made.table["group"] == "all"].drop(columns="group") if group else made.table
        return _plot(Result("forecast", made.headline, drawn, [], []))

    return Result("forecast", headline, table, assumptions, checks, details=details, settings=settings, _plotter=plotter)


# ---- backtest, intervals and choosing --------------------------------------------------------


def _backtest(y, dates, horizon, names, ctx):
    """Errors (actual minus forecast) for each method: one row per fold, one column per step ahead."""
    folds = min(_MAX_FOLDS, (len(y) - _MIN_TRAIN[ctx["freq"]]) // horizon)
    if folds < 2:
        return {}, {}
    errors = {name: np.zeros((folds, horizon)) for name in names}
    seconds = dict.fromkeys(names, 0.0)
    for i, k in enumerate(range(folds, 0, -1)):
        cut = len(y) - k * horizon
        for name in names:
            began = time.perf_counter()
            errors[name][i] = y[cut : cut + horizon] - _run(name, y[:cut], dates[:cut], dates[cut : cut + horizon], ctx)
            seconds[name] += time.perf_counter() - began
    return errors, seconds


def _spread(errors):
    """How big a miss to expect at each step ahead. Flat unless the backtest shows misses growing with distance."""
    mean_square = (errors**2).mean(axis=0)
    flat = np.full(errors.shape[1], max(np.sqrt(mean_square.mean()), 1e-9))
    if errors.shape[1] < 6 or errors.shape[0] < 3:
        return flat
    steps = np.arange(1, errors.shape[1] + 1)
    slope, intercept = np.polyfit(steps, mean_square, 1)
    near, far = intercept + slope, intercept + slope * steps[-1]
    if slope <= 0 or near <= 0 or far / near < 1.5:
        return flat
    if np.corrcoef(steps, mean_square)[0, 1] < 0.5:  # one noisy step, not a steady rise
        return flat
    return np.sqrt(intercept + slope * steps)


def _quantiles(errors, probabilities):
    """Quantiles of the misses, as an offset from the forecast at each step ahead."""
    spread = _spread(errors)
    return [q * spread for q in np.quantile((errors / spread).ravel(), probabilities)]


def _cost(miss, under_cost):
    """Average cost of a set of misses (actual minus the figure planned to), in units of over-predicting by one."""
    return float(np.mean(np.where(miss > 0, under_cost * miss, -miss)))


def _held_out(errors, level, under_cost):
    """Test the interval and the planning figure on each fold, having set them from the other folds only."""
    tail = (1 - level) / 2
    plan_at = under_cost / (1 + under_cost)
    inside, costs = [], []
    for i in range(len(errors)):
        low, high, plan = _quantiles(np.delete(errors, i, axis=0), [tail, 1 - tail, plan_at])
        inside.append(np.mean((errors[i] >= low) & (errors[i] <= high)))
        costs.append(_cost(errors[i] - plan, under_cost))
    return float(np.mean(inside)), float(np.mean(costs))


def _plot(result: Result) -> Chart:
    table = result.table
    seen = table[table["kind"] == "observed"]
    ahead = table[table["kind"] == "forecast"]
    recent = seen.tail(max(8 * len(ahead), 60))
    series, method = result.headline["series"], result.headline["method"]
    chart = Chart(title=f"Forecast of {series} ({method})", ylabel=series)
    chart.layers = [
        Layer("line", "observed", recent["time"], recent["value"]),
        Layer("band", "prediction interval", ahead["time"], lower=ahead["lower"], upper=ahead["upper"], colour=0),
        Layer("line", "forecast", ahead["time"], ahead["value"], colour=0),
    ]
    if "plan" in ahead.columns:
        chart.layers.append(Layer("line", "plan to", ahead["time"], ahead["plan"], colour=1, dashed=True))
    return chart


def forecast(
    table: pd.DataFrame,
    when: str,
    value: str | None = None,
    how: str | None = None,
    freq: str = "D",
    horizon: int | None = None,
    level: float = 0.9,
    methods: str | Iterable[str] = "default",
    holidays: str | Iterable | Mapping | None = None,
    under_cost: float = 1.0,
    name: str | None = None,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
    drivers: pd.DataFrame | None = None,
    drivers_when: str | None = None,
    changes=None,
    group: str | None = None,
    total=None,
) -> Result:
    """Forecast any series that can be laid out by hour, day or week.

    Parameters
    ----------
    table
        Either one row per event (an admission, an attendance, a referral), or
        rows carrying a measurement (beds occupied at midnight, a daily cost).
    when
        Name of the column holding the date or time.
    value
        Name of a column of numbers. Leave out to count rows.
    how
        How rows that fall in the same hour, day or week are combined:
        ``"count"`` (count the rows), ``"sum"`` (add ``value`` up: for flows
        such as bed days or cost), ``"mean"`` (average ``value``: for levels
        such as occupancy or a waiting time) or ``"last"`` (take the latest
        ``value``: for a balance such as a waiting list size). Defaults to
        ``"count"`` without ``value`` and ``"sum"`` with it.
    freq
        ``"h"`` to forecast each hour, ``"D"`` each day, ``"W"`` whole weeks
        (Monday to Sunday).
    horizon
        How many steps ahead to forecast. Defaults to a week of hours, 28 days
        or 13 weeks.
    level
        Width of the prediction interval: 0.9 means the future value should
        fall inside it nine times in ten.
    methods
        ``"default"`` tries the three built-in methods (``"recent average"``,
        ``"smoothing"``, ``"regression"``). ``"all"`` adds ``"boosting"`` and
        ``"prophet"`` if scikit-learn and prophet are installed. Or give a
        list of names; a single name uses that method without a contest.
        The method that did best in the backtest is used, unless a simpler
        one came within 3% of it, in which case the simpler one is.
    holidays
        ``"england"`` for bank holidays in England and Wales, a list of dates,
        or a dictionary of named lists (each name gets its own effect).
    under_cost
        How much worse it is to forecast one too few than one too many. At 1
        the method with the smallest average miss wins. At 3, say, methods are
        judged on that lopsided cost, and the output gains a ``plan`` column:
        the figure to plan to, set above the central forecast so that falling
        short is as rare as its cost deserves. Below 1 works the other way.
    name
        What the series is, for the chart and the summary: ``"ED attendances"``.
    period_start, period_end
        The span the table covers. ``period_end`` is exclusive. If left out,
        the span runs from the first to the last date in the table, and the
        last day is taken to be complete.
    drivers
        A second table of outside numbers that move the series and whose
        future values you can supply: temperature, a planned number of clinics,
        staff on shift. One row per day (or hour, or week) with a date column
        and one column per driver, covering the whole history **and** every
        step of the forecast. The forecast is then for those future values, so
        changing them answers "what would we expect if...". The effect is what
        has gone with each driver in the past, which is not always what
        changing it would cause: see the result's assumptions.
    drivers_when
        Name of the date column in ``drivers``. Defaults to the same name as
        ``when``.
    changes
        Dates on which the level of the series stepped up or down for good: a
        ward opened, a pathway changed, counting rules changed. A list of
        dates in the history has the size of each step worked out from the
        data, so the old level stops pulling the forecast towards it. A
        dictionary states the size yourself, as an amount per day (or hour, or
        week), for a change the history cannot show: ``{"2027-02-01": -12}``
        is twelve fewer a day from February.
    group
        Name of a column to forecast each value of separately, as well as the
        whole. Every group is forecast by the method that did best for it.
    total
        ``"whole"`` makes the groups add up to the forecast of the whole in
        every day (or hour, or week): each group keeps its share and is
        scaled to meet it. A number is a total you have agreed for the
        period ahead, such as a planning figure: the forecast keeps its
        pattern and is scaled to that total, and with ``group`` the groups
        are then made to add up to it. Counts and sums only.

    Returns
    -------
    Result
        ``.to_frame()`` holds the history and the forecast with its interval;
        ``.details["backtest"]`` compares the methods that were tried, and
        ``.details["holidays"]`` gives the holiday effects when they are used,
        and ``.details["drivers"]`` what each driver adds per unit.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=200)
    >>> result = ht.forecast(hospital.ed_attendances, when="arrived", name="ED attendances",
    ...                      holidays="england", period_end=hospital.end)
    >>> next_four_weeks = result.to_frame().query("kind == 'forecast'")
    >>> methods_tried = result.details["backtest"]

    Beds occupied are a level, not a count, so they are averaged:

    >>> occupied = ht.occupancy(hospital.spells, period_start=hospital.start).to_frame()
    >>> result = ht.forecast(occupied, when="time", value="occupied", how="mean", horizon=14)
    """
    if freq not in _SEASON:
        raise ValueError("freq must be 'h' (hourly), 'D' (daily) or 'W' (weekly)")
    horizon = _HORIZON[freq] if horizon is None else whole_number(horizon, "horizon", minimum=1)
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if under_cost <= 0:
        raise ValueError("under_cost must be positive")
    how = how or ("sum" if value else "count")
    if how not in _HOW:
        raise ValueError(f"how must be one of {list(_HOW)}")
    if how != "count" and not value:
        raise ValueError(f"how={how!r} needs a value column")
    names = _resolve_methods(methods)
    if isinstance(changes, (str, pd.Timestamp, np.datetime64)) or hasattr(changes, "isoformat"):
        changes = [changes]  # one date on its own
    if total is not None:
        if isinstance(total, str) and total != "whole":
            raise ValueError("total must be 'whole', to make the groups add up to the forecast of the whole, or a number: a total you have agreed for the period ahead")
        if not isinstance(total, str) and (isinstance(total, bool) or not isinstance(total, (int, float, np.integer, np.floating)) or not np.isfinite(total) or total <= 0):
            raise ValueError(f"total must be 'whole' or a positive number, got {total!r}")
        if total == "whole" and group is None:
            raise ValueError("total='whole' makes groups add up to the whole, so it needs group= as well")
        if how not in ("count", "sum"):
            raise ValueError(f"only counts and sums add up to a total, and how={how!r} is neither")
        free = forecast(
            table, when, value, how, freq, horizon, level, methods, holidays, under_cost, name, period_start, period_end,
            drivers, drivers_when, changes, group,
        )
        return _add_up(free, total, group, _UNIT[freq], level)
    if group is not None:
        return _by_group(
            table, group, when=when, value=value, how=how, freq=freq, horizon=horizon, level=level, methods=methods,
            holidays=holidays, under_cost=under_cost, name=name, period_start=period_start, period_end=period_end,
            drivers=drivers, drivers_when=drivers_when, changes=changes,
        )

    series, info = _to_series(table, when, value if how != "count" else None, how, freq, period_start, period_end)
    unit = _UNIT[freq]
    if len(series) < _MIN_HISTORY[freq]:
        raise ColumnError(f"need at least {_MIN_HISTORY[freq]} {unit}s of history, found {len(series)}")

    y = series.to_numpy()
    if np.isnan(y).any():
        # a measurement with no row at all inside the period: there is nothing to fill the gaps in from
        raise ColumnError(f"no row with a value falls inside the period ({series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d}), so there is nothing to forecast")
    dates = series.index
    future = pd.date_range(dates[-1] + _STEP[freq], periods=horizon, freq=_STEP[freq])
    never_negative = bool((y >= 0).all())
    is_flow = how in ("count", "sum")
    label = name or {"count": "rows", "sum": value, "mean": f"average {value}", "last": value}[how]
    label = f"{label} per {unit}" if is_flow else f"{label} ({unit} by {unit})"

    groups = _resolve_holidays(holidays, dates[0], future[-1] + _STEP[freq])
    ctx = {"freq": freq, "groups": groups, "multiplicative": never_negative, "prophet_holidays": None, "drivers": None}
    if drivers is not None:
        ctx["drivers"] = _read_drivers(drivers, drivers_when, when, freq, dates, future)
    elif drivers_when is not None:
        raise ValueError("drivers_when names the date column of a drivers table, and no drivers table was given")
    ctx["share"] = _is_share(table, value, how)
    supplied_drivers = [] if ctx["drivers"] is None else list(ctx["drivers"].columns)
    learned, stated = _read_changes(changes, dates, future, freq)
    if len(learned.columns):
        ctx["drivers"] = learned if ctx["drivers"] is None else pd.concat([ctx["drivers"], learned], axis=1)
    ctx["assumed"] = stated
    if groups:
        ctx["prophet_holidays"] = pd.DataFrame(
            {"holiday": np.repeat(list(groups), [len(d) for d in groups.values()]),
             "ds": np.concatenate([d.to_numpy() for d in groups.values()])}
        )

    weighted = under_cost != 1
    plan_at = under_cost / (1 + under_cost)
    tail = (1 - level) / 2
    errors, seconds = _backtest(y, dates, horizon, names, ctx)
    if errors:
        mae = {n: float(np.abs(e).mean()) for n, e in errors.items()}
        held = {n: _held_out(e, level, under_cost) for n, e in errors.items()}
        score = {n: held[n][1] for n in names} if weighted else mae
        best = min(names, key=lambda n: score[n])
        # the simplest method that is within a whisker of the best: a 1% win in a backtest is noise
        method = next(n for n in _SIMPLEST_FIRST if n in names and score[n] <= score[best] * (1 + _CLEAR_MARGIN))
        chosen_errors = errors[method]
        coverage = held[method][0]
        folds = len(chosen_errors)
        backtest = pd.DataFrame(
            {
                "method": names,
                "mean absolute error": [mae[n] for n in names],
                "bias": [float(-errors[n].mean()) for n in names],
                "seconds": [round(seconds[n], 2) for n in names],
                "chosen": [n == method for n in names],
            }
        )
        if weighted:
            backtest.insert(3, "cost when planning", [held[n][1] for n in names])
    else:
        # too little history to test anything: use the simplest method asked for, and its one-step misses
        # (of the methods asked for: never one the caller did not name)
        method = next(n for n in _SIMPLEST_FIRST if n in names)
        folds, coverage, best = 0, float("nan"), None
        m = _SEASON[freq]
        first = max(2 * m, min(4 * m, len(y) // 2))  # leave each method something to learn from
        try:
            chosen_errors = np.array(
                [y[t] - _run(method, y[:t], dates[:t], dates[t : t + 1], ctx)[0] for t in range(first, len(y))]
            ).reshape(1, -1)
        except (ValueError, IndexError, np.linalg.LinAlgError) as err:
            raise ColumnError(
                f"{len(y)} {unit}s is too little history for the {method!r} method. Give more history, "
                "or let the tool choose with methods='default'"
            ) from err
        mae = {method: float(np.abs(chosen_errors).mean())}
        backtest = pd.DataFrame(columns=["method", "mean absolute error", "bias", "seconds", "chosen"])

    used: dict = {}
    point = _run(method, y, dates, future, ctx | {"record": used})
    if folds:
        low, high, plan_shift = _quantiles(chosen_errors, [tail, 1 - tail, plan_at])
        widens = bool(np.ptp(_spread(chosen_errors)) > 0)
    else:
        low, high, plan_shift = np.quantile(chosen_errors.ravel(), [tail, 1 - tail, plan_at])
        widens = False
    lower, upper, plan = point + low, point + high, point + plan_shift
    if never_negative:
        ceiling = 1.0 if ctx["share"] else None
        point, lower, upper, plan = (np.clip(a, 0, ceiling) for a in (point, lower, upper, plan))

    observed = pd.DataFrame({"time": dates, "kind": "observed", "value": y, "lower": np.nan, "upper": np.nan})
    ahead = pd.DataFrame({"time": future, "kind": "forecast", "value": point, "lower": lower, "upper": upper})
    if weighted:
        observed["plan"] = np.nan
        ahead["plan"] = plan
    out = pd.concat([observed, ahead], ignore_index=True)

    typical = float(y[-8 * _SEASON[freq] :].mean())
    total_range = None
    headline = {
        "series": label,
        "method": method,
        f"forecast mean per {unit}": round(float(point.mean()), 1),
    }
    if is_flow:
        headline["forecast total"] = round(float(point.sum()), 1)
        if folds >= 3:
            # how far the total over a whole horizon was out, fold by fold: errors on single steps partly cancel,
            # so this is much narrower than adding the steps' own ranges up
            out_by = float(np.sqrt(np.mean(chosen_errors.sum(axis=1) ** 2)))
            reach = _t_quantile(1 - (1 - level) / 2, folds) * out_by
            bottom = point.sum() - reach
            headline["forecast total range"] = f"{max(bottom, 0.0) if never_negative else bottom:,.0f} to {point.sum() + reach:,.0f}"
            total_range = (max(bottom, 0.0) if never_negative else bottom, point.sum() + reach)
    if weighted:
        headline[f"plan-to mean per {unit}"] = round(float(plan.mean()), 1)
        if is_flow:
            headline["plan-to total"] = round(float(plan.sum()), 1)
    headline["typical miss (mean absolute error)"] = round(mae[method], 2)
    headline["typical miss as % of recent level"] = round(100 * mae[method] / typical, 1) if typical > 0 else float("nan")
    headline[f"{level:.0%} interval coverage in backtest"] = round(coverage, 2)

    built = {
        "count": "rows counted",
        "sum": f"amounts in {value!r} added up",
        "mean": f"the average of {value!r}",
        "last": f"the latest {value!r}",
    }[how]
    assumptions = [f"The series is {built} per {unit}, from {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}."]
    if is_flow:
        assumptions.append(f"A {unit} with no rows counts as zero, and the last {unit} is taken to be complete.")
    elif info["empty"]:
        assumptions.append(f"{info['empty']} {unit}s had no rows and were filled in on a straight line between their neighbours.")
    assumptions.append(
        "The future is assumed to behave like the past: the same weekly pattern, the same season, "
        "no new service changes. One-off events are not modelled."
    )
    if groups:
        assumptions.append(
            "Holidays (" + ", ".join(groups) + ") are each given one effect, "
            + ("as a percentage of an ordinary day." if never_negative else "as an amount added to an ordinary day.")
        )
    else:
        assumptions.append("Holidays are not modelled: pass holidays='england' or your own dates if they matter.")
    if len(learned.columns):
        assumptions.append(
            f"The level is taken to have stepped on {', '.join(c[len('change on '):] for c in learned.columns)}, and to have stayed "
            "there. The size of each step is worked out from the history on either side, alongside the weekly pattern, the "
            "season and the trend, and carried into the forecast."
        )
    if stated is not None:
        steps_stated = np.diff(np.r_[0.0, stated.to_numpy()])
        when_stated = stated.index[steps_stated != 0]
        assumptions.append(
            "A change of your own is applied as given, not learned: "
            + "; ".join(f"{steps_stated[stated.index.get_loc(t)]:+g} per {unit} from {_when(t, freq)}" for t in when_stated)
            + ". The forecast is right about it only if you are, and the interval allows nothing for its size being wrong."
        )
    if supplied_drivers:
        listed = ", ".join(repr(n) for n in supplied_drivers)
        assumptions += [
            f"Drivers ({listed}): each is given one effect per unit, the same all year, worked out alongside the weekly "
            "pattern, the season and the trend. The effect is what a driver adds beyond those: a driver that follows the "
            "calendar, as temperature does, shares its effect with the season and cannot be fully told apart from it.",
            "The forecast is for the future driver values you supplied. If those are themselves forecasts, their "
            "uncertainty is not in the interval here, which is then too narrow.",
            "The backtest used the driver values in the table for the periods it held out. If those are what turned "
            "out, and your future values are forecasts, the backtest flatters the method: to test fairly, give past "
            "forecasts as they were issued.",
            "A driver's effect is what has gone with it in the past. For something nobody chooses, such as weather, that is "
            "a fair guide to what it does. For something the hospital sets in response to demand, such as staffing, it "
            "is not: more staff are rostered when more patients are expected, so the two rise together whatever "
            "staff do to the number. Changing such a driver's future values shows what usually goes with that "
            "staffing, not what adding staff would cause.",
        ]
    if folds:
        assumptions.append(
            f"The {level:.0%} interval is set from how far the method missed in the backtest, "
            + ("and widens with distance because the misses did." if widens else "and is the same width at every step: "
               "the misses did not grow with distance.")
        )
    else:
        assumptions.append(
            f"There was too little history for a backtest, so the {level:.0%} interval is set from how far the method "
            f"missed one {unit} ahead on the history itself. That is a rough guide and likely too narrow, "
            f"more so the further ahead you look."
        )
    if best is not None and best != method:
        assumptions.append(
            f"{best} did best in the backtest, but by less than {_CLEAR_MARGIN:.0%}, which is within noise, "
            f"so the simpler {method} was used."
        )
    if weighted:
        assumptions.append(
            f"Forecasting one too few is taken to cost {under_cost:g} times as much as one too many, so the plan "
            f"column is set to be exceeded about {1 - plan_at:.0%} of the time, and methods were judged on that cost."
        )
    span = (dates[-1] - dates[0]).days + 1
    if span < 365:
        assumptions.append("Less than a year of history, so no annual cycle could be estimated.")
    elif span < 730:
        assumptions.append("Less than two years of history: an annual cycle is estimated from a single year, and no trend.")
    assumptions += info["notes"]
    if info["outside"]:
        assumptions.append(
            f"{info['outside']} rows were left out: they fall outside the period"
            + (", or in a week that is not complete." if freq == "W" else ".")
        )
    if info["undated"]:
        assumptions.append(f"{info['undated']} rows had no date and were left out.")
    if never_negative:
        assumptions.append("The history is never negative, so forecasts and intervals are held at zero or above.")

    if ctx["share"]:
        assumptions.append(
            "The series is the average of a yes-or-no column, so it is a share: forecasts, intervals and the planning "
            "figure are held between 0 and 1, when methods are tested as well as in the forecast itself."
        )

    gap = info["longest_gap"]
    mostly_empty = gap > max(_LONG_GAP[freq], len(y) // 4)  # a quarter of the history with nothing in it, in one stretch
    gap_matters = (gap > _LONG_GAP[freq] and (not is_flow or y.mean() > 5)) or mostly_empty
    checks = [
        Check(
            "enough history to test the methods",
            folds >= 2,
            f"{folds} backtests of {horizon} {unit}s each"
            if folds >= 2
            else f"too little history for a backtest of {horizon} {unit}s: {method} was used untested",
        ),
        Check(
            "no long gaps in the data",
            not gap_matters,
            f"longest run of empty {unit}s: {gap}"
            + (" (looks like missing data" + (", which the methods will treat as real zeros)" if is_flow else ")") if gap_matters else "")
            + (". Much of the period is empty: set period_start to where the data really begin" if mostly_empty else ""),
        ),
    ]
    if how == "count" and info["most_rows"] <= 1:
        checks.append(
            Check(
                "rows are events to be counted",
                False,
                f"no {unit} has more than one row, so counting rows gives a series of ones and noughts. If each row "
                f"already holds a {unit}'s total, pass the column that holds it as value=",
            )
        )
    if freq == "h" and info["all_midnight"]:
        checks.append(
            Check(
                "the times have a time of day",
                False,
                "every time is exactly midnight, so the data look daily. An hourly forecast of them puts everything "
                "in one hour of each day: use freq='D'",
            )
        )
    copied = copied_rows_check(table, info["columns_used"])
    if copied and how != "count":  # for events, identical rows are ordinary: two arrivals in the same minute
        checks.append(copied)
    if freq == "D" and period_end is None and info["last_day_ends_early"] is not None:
        last, usual = info["last_day_ends_early"]
        checks.append(
            Check(
                "the last day is complete",
                False,
                f"the last row is at {last:%H:%M} on {last:%Y-%m-%d}, but days usually run to about "
                f"{int(usual):02d}:{int(usual % 1 * 60):02d}. If the extract was taken part-way through the day, "
                f"pass period_end='{last:%Y-%m-%d}' to leave that day out",
            )
        )
    if folds >= 2:
        checks.append(
            Check(
                "prediction interval held up in the backtest",
                coverage >= level - 0.1,
                f"{coverage:.0%} of held-out values fell inside the {level:.0%} interval",
            )
        )

    details = {"backtest": backtest}
    if total_range is not None:
        details["total"] = pd.DataFrame({"forecast total": [float(point.sum())], "low": [total_range[0]], "high": [total_range[1]], "level": [level], "folds": [folds]})
        assumptions.append(
            f"The range for the total comes from how far the total over {horizon} {unit}s was out in each of the {folds} "
            "backtests. Misses on single steps partly cancel over a period, so it is narrower than the steps' own "
            "ranges added together. With so few backtests it is rough, and is widened to allow for that."
        )
    if ctx["drivers"] is not None:
        laid = ctx["drivers"]
        # the effects reported are the very ones the forecast used: worked out once, after holidays and any change
        # of stated size had been taken out. Working them out again here, by another route, once gave a different
        # and wrong figure for a forecast that was itself right.
        effects = used["effects"]
        past, coming = laid.iloc[: len(dates)], laid.iloc[len(dates) :]
        swing = past.std().to_numpy()
        beyond = ((coming.min() < past.min()) | (coming.max() > past.max())).to_numpy()
        details["drivers" if supplied_drivers else "changes"] = pd.DataFrame(
            {
                "driver": list(laid.columns),
                "effect per unit": effects,
                "typical swing": swing,
                "effect of a typical swing": effects * swing,
                "lowest in history": past.min().to_numpy(),
                "highest in history": past.max().to_numpy(),
                "lowest in forecast": coming.min().to_numpy(),
                "highest in forecast": coming.max().to_numpy(),
                "forecast goes beyond the history": beyond,
            }
        )
        used = coming[supplied_drivers].reset_index(names="time")
        used.insert(1, "forecast", point)
        if supplied_drivers:
            details["driver values used"] = used
        beyond = beyond & np.isin(laid.columns, supplied_drivers)  # a step that has happened is not beyond anything
        if supplied_drivers:
            checks.append(
                Check(
                    "future driver values are within what the history has seen",
                    not beyond.any(),
                    "every future value lies inside its driver's range in the history"
                    if not beyond.any()
                    else ", ".join(laid.columns[beyond]) + ": some future values are outside anything in the history. The forecast "
                    "carries the straight-line effect on past where it has been seen to hold",
                )
          )
        alike = past.corr().abs().to_numpy().copy() if laid.shape[1] > 1 else np.zeros((1, 1))
        np.fill_diagonal(alike, 0)
        if laid.shape[1] > 1:
            pair = np.unravel_index(alike.argmax(), alike.shape)
            checks.append(
                Check(
                    "the drivers can be told apart",
                    bool(alike.max() < 0.95),
                    f"the two most alike are {laid.columns[pair[0]]!r} and {laid.columns[pair[1]]!r} (correlation {alike.max():.2f})"
                    + ("" if alike.max() < 0.95 else ": they move together so closely that their separate effects mean nothing. Keep one"),
                )
            )
        if folds:
            plain, _ = _backtest(y, dates, horizon, [method], ctx | {"drivers": None})
            without = float(np.abs(plain[method]).mean())
            effects_table = details["drivers" if supplied_drivers else "changes"]
            told = "the drivers" if supplied_drivers else "the changes"
            effects_table[f"typical miss with {told}"] = mae[method]
            effects_table[f"typical miss without {'them' if supplied_drivers else 'being told'}"] = without
            # a step well in the past is no news to a method that follows the recent level, so a change that
            # does not improve the backtest is not a fault: the comparison is shown, and only drivers are judged
            if supplied_drivers:
                checks.append(
                    Check(
                        "the drivers improve the forecast",
                        bool(mae[method] <= without * (1 - _CLEAR_MARGIN)),
                        f"typical miss {mae[method]:.2f} with the drivers against {without:.2f} without, by the {method} method"
                        + (
                            ""
                            if mae[method] <= without * (1 - _CLEAR_MARGIN)
                            else f": not the {_CLEAR_MARGIN:.0%} better that would show they help. Leave them out, or the forecast is "
                            "following noise in them"
                        ),
                    )
              )
    if groups:
        counts = _holiday_counts(groups, dates, freq)
        effects = _holiday_effects(y, counts, _SEASON[freq], never_negative)
        details["holidays"] = pd.DataFrame(
            {
                "holiday": list(groups),
                "days in history": counts.sum(axis=0).astype(int),
                "days in forecast": _holiday_counts(groups, future, freq).sum(axis=0).astype(int),
                "effect": np.round(100 * effects, 1) if never_negative else effects,
                "unit": "% of an ordinary day" if never_negative else "added to an ordinary day",
            }
        )
    supplied = {} if isinstance(holidays, str) or holidays is None else groups
    settings = record_settings(
        "forecast", table, {"when": when, "value": value}, how=how, freq=freq, horizon=horizon, level=level,
        methods=names, method_used=method, holidays=holidays if isinstance(holidays, str) or holidays is None else "dates supplied",
        # a calendar of the caller's own cannot be found again from its name, so the dates themselves are kept
        **{f"holiday dates: {group}": ", ".join(f"{day:%Y-%m-%d}" for day in sorted(set(days))) for group, days in supplied.items()},
        under_cost=under_cost, name=name, period_start=period_start, period_end=period_end,
        drivers=supplied_drivers or None, drivers_when=drivers_when,
        changes=None if changes is None else "; ".join(
            _when(as_moment(c, "changes"), freq) + (f": {changes[c]:+g}" if isinstance(changes, Mapping) else "") for c in changes
        ),
    )
    return Result("forecast", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
