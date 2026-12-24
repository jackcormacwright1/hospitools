"""How long until something happens, when some people have not got there yet."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from hospitools._core import read_intervals, record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import MISSING_GROUP, ColumnError, copied_rows_check, refuse_group_called_all
from hospitools.results import Check, Result

_UNITS = {"hours": pd.Timedelta(hours=1), "days": pd.Timedelta(days=1), "weeks": pd.Timedelta(days=7)}
_MIN_EVENTS = 20
_MIN_FOLLOWED = 10  # a share resting on fewer people than this still being followed is too rough to lean on
ALL = "all"


def _curve(length: np.ndarray, happened: np.ndarray, level: float) -> pd.DataFrame:
    """The share still waiting after each length of time at which something happened (Kaplan-Meier).

    At each such time, the share who get there is counted only among those
    known to be still waiting just before it. Someone whose wait is still
    going on counts among the waiting up to the length of their wait so far,
    and then drops out without being counted as having got there.
    """
    order = np.lexsort((~happened, length))  # at a tie, events come before waits still going on
    length, happened = length[order], happened[order]
    times, first = np.unique(length, return_index=True)
    waiting_before = len(length) - first
    events = np.add.reduceat(happened.astype(int), first)
    keep = events > 0
    times, waiting_before, events = times[keep], waiting_before[keep], events[keep]
    still = np.cumprod(1 - events / waiting_before)
    # Greenwood's formula for the uncertainty, with the range worked out on a scale that keeps it between 0 and 1
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = np.cumsum(events / (waiting_before * (waiting_before - events)))
        z = NormalDist().inv_cdf(1 - (1 - level) / 2)
        spread = z * np.sqrt(growth) / np.abs(np.log(still))
        low, high = still ** np.exp(spread), still ** np.exp(-spread)
    done = still <= 0  # everyone got there: nothing left to be unsure about
    low, high = np.where(done, 0.0, low), np.where(done, 0.0, high)
    return pd.DataFrame({"time": times, "waiting before": waiting_before, "events": events, "share still waiting": still,
                         "low": np.nan_to_num(low, nan=1.0), "high": np.nan_to_num(high, nan=1.0)})


def _time_reached(curve: pd.DataFrame, column: str, share_left: float) -> float:
    """The first time at which no more than ``share_left`` are still waiting. NaN if the curve never gets there."""
    reached = np.flatnonzero(curve[column].to_numpy() <= share_left + 1e-12)
    return float(curve["time"].iloc[reached[0]]) if len(reached) else np.nan


def _share_at(curve: pd.DataFrame, column: str, time: float) -> float:
    position = np.searchsorted(curve["time"].to_numpy(), time, side="right") - 1
    return 1.0 if position < 0 else float(curve[column].iloc[position])


def _plot(result: Result) -> Chart:
    curves = result.table
    unit = result.settings.get("unit", "days")
    chart = Chart(title="Share still waiting", xlabel=unit, ylabel="share still waiting")
    names = list(dict.fromkeys(curves["group"]))
    for i, name in enumerate(names):
        part = curves[curves["group"] == name]
        if len(names) == 1:
            chart.layers.append(Layer("band", "range", part["time"], lower=part["low"], upper=part["high"], colour=0))
        chart.layers.append(Layer("line", str(name), part["time"], part["share still waiting"], colour=i))
    # stop where the last curve has all but run out: the few longest waits would otherwise squash everything else to the left
    ends = [_time_reached(curves[curves["group"] == name], "share still waiting", 0.02) for name in names]
    last = float(curves["time"].max())
    reach = max((end for end in ends if not np.isnan(end)), default=last) if not any(np.isnan(end) for end in ends) else last
    if reach * 1.1 < last:
        chart.x_end = reach * 1.1
    return chart


def _followed(length: np.ndarray, happened: np.ndarray, time: float) -> dict:
    """Where everyone stands at one length of time: still being followed, finished by then, or lost sight of before it."""
    still = int((length >= time).sum())
    done = int((happened & (length < time)).sum())
    return {"still followed": still, "finished before": done, "no longer followed": len(length) - still - done}


def event_times(
    table: pd.DataFrame,
    start: str,
    end: str,
    group: str | None = None,
    unit: str = "days",
    at=(),
    level: float = 0.95,
    period_end: str | pd.Timestamp | None = None,
) -> Result:
    """Summarise how long things take, counting the ones that have not finished yet.

    The usual shortcut is to drop the rows with no end and average the rest.
    That is biased short, because the rows with no end are disproportionately
    the long ones. This uses every row: a wait still going on is known to be
    at least as long as it is so far.

    Parameters
    ----------
    table
        One row per stay, wait, referral or pathway.
    start, end
        Names of the columns holding when it began and when it ended. An empty
        ``end`` means it has not ended yet.
    group
        Optional column to give separate figures for.
    unit
        ``"hours"``, ``"days"`` or ``"weeks"``.
    at
        Lengths of time to report the share still waiting at, in ``unit``:
        ``at=[7, 21]`` gives the share of stays lasting more than 7 and more
        than 21 days.
    level
        Width of the ranges: 0.95 for 95%.
    period_end
        When the extract was taken. Rows with no end are counted as still
        waiting at this moment. Defaults to the latest time in the table.

    Returns
    -------
    Result
        ``.to_frame()`` is the curve: the share still waiting after each
        length of time. ``.details["summary"]`` has one row per group with
        the median, quartiles and the shares asked for.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=120, scale=0.3)
    >>> result = ht.event_times(hospital.spells, start="admitted", end="discharged", group="ward_group",
    ...                         at=[7, 21], period_end=hospital.end)
    >>> by_ward = result.details["summary"]
    """
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {list(_UNITS)}")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    at = [at] if isinstance(at, (int, float)) and not isinstance(at, bool) else list(at)
    if any(isinstance(a, bool) or not isinstance(a, (int, float)) or not np.isfinite(a) or a <= 0 for a in at):
        raise ValueError(f"at must be positive lengths of time in {unit}, such as [7, 21]")
    read = read_intervals(table, start, end, streams={"group": group}, period_end=period_end)
    data = read.data
    ungrouped = read.missing_streams.get("group", 0)

    latest = max(data["start"].max(), data["end"].max()) if data["end"].notna().any() else data["start"].max()
    taken = read.period_end if read.period_end is not None else latest
    after = int(((data["start"] > taken) | (data["end"] > taken)).sum())
    if after:
        raise ColumnError(
            f"{after} rows start or end after period_end ({taken}). period_end is when the extract was taken, so nothing "
            "in it can be later"
        )
    happened = data["end"].notna().to_numpy()
    length = ((data["end"].fillna(taken) - data["start"]) / _UNITS[unit]).to_numpy(dtype=float)
    if not happened.any():
        raise ColumnError(f"no row has a value in {end!r}: nothing has finished, so there is nothing to learn how long it takes from")

    if group:
        refuse_group_called_all(data["group"], group)
    names = sorted(data["group"].unique()) if group else []
    parts = ([(name, (data["group"] == name).to_numpy()) for name in names] if len(names) > 1 else []) + [(ALL, np.ones(len(data), dtype=bool))]
    curves, rows, thin, unreached, beyond, few, followed = [], [], [], [], [], [], []
    for name, rows_in in parts:
        n, events = int(rows_in.sum()), int(happened[rows_in].sum())
        row = {"group": name, "rows": n, "finished": events, "still waiting": n - events}
        if events == 0:
            thin.append(str(name))
            rows.append(row)
            continue
        curve = _curve(length[rows_in], happened[rows_in], level)
        curve.insert(0, "group", name)
        curves.append(curve)
        if events < _MIN_EVENTS:
            thin.append(str(name))
        for label, share_left in (("lower quartile", 0.75), ("median", 0.5), ("upper quartile", 0.25)):
            row[label] = _time_reached(curve, "share still waiting", share_left)
            if label == "median":
                # the range for the median is where the range for the curve crosses a half
                row["median low"] = _time_reached(curve, "low", share_left)
                row["median high"] = _time_reached(curve, "high", share_left)
                if np.isnan(row["median"]):
                    unreached.append(str(name))
        longest = float(length[rows_in].max())
        row["longest seen"] = longest
        # Past the longest time anyone in the group was followed for, the data say nothing, unless everyone had
        # finished by then. The curve's last value is where it stopped being measured, not where it stays.
        open_ended = float(curve["share still waiting"].iloc[-1]) > 0
        for a in at:
            known = a <= longest or not open_ended
            if not known:
                beyond.append(f"{a:g} {unit} in {name!r} (followed for at most {longest:.3g})")
            row[f"share longer than {a:g} {unit}"] = _share_at(curve, "share still waiting", a) if known else np.nan
            # the curve's low and high are for the share still waiting, so they carry straight over
            row[f"share longer than {a:g} {unit} low"] = _share_at(curve, "low", a) if known else np.nan
            row[f"share longer than {a:g} {unit} high"] = _share_at(curve, "high", a) if known else np.nan
            # how many people the figure rests on: those whose wait had reached this length, finished or not
            standing = _followed(length[rows_in], happened[rows_in], a)
            row[f"still followed at {a:g} {unit}"] = standing["still followed"]
            # with nobody lost sight of before this time the share is a plain count of everyone, however few are left
            if known and standing["no longer followed"] and standing["still followed"] < _MIN_FOLLOWED:
                few.append(f"{a:g} {unit} in {name!r} ({row[f'still followed at {a:g} {unit}']} still followed)")
        # the same count along the whole curve, at the times asked about and at even steps to the longest wait seen
        marks = sorted({float(a) for a in at} | {float(t) for t in np.linspace(0, longest, 6)})
        followed += [{"group": name, f"time ({unit})": float(f"{t:.4g}")} | _followed(length[rows_in], happened[rows_in], t) for t in marks]
        rows.append(row)
    summary = pd.DataFrame(rows)
    out = pd.concat(curves, ignore_index=True)
    overall = summary.iloc[-1]

    finished_only = float(np.median(length[happened]))
    headline = {
        f"median ({unit})": float(overall["median"]),
        "median range": f"{overall['median low']:.3g} to " + ("not reached" if np.isnan(overall["median high"]) else f"{overall['median high']:.3g}"),
        f"lower quartile ({unit})": float(overall["lower quartile"]),
        f"upper quartile ({unit})": float(overall["upper quartile"]),
    }
    for a in at:
        headline[f"share longer than {a:g} {unit}"] = float(overall[f"share longer than {a:g} {unit}"])
    headline |= {"rows": int(len(data)), "still waiting": int((~happened).sum())}

    open_share = float((~happened).mean())
    assumptions = [
        f"{int((~happened).sum())} of {len(data)} rows have no end. Each is counted as still waiting at {taken:%Y-%m-%d %H:%M}, "
        "and as known only to take at least that long.",
        f"The median of the finished rows alone is {finished_only:.3g} {unit}. That figure leaves out the ones still waiting, "
        f"which are mostly the long ones, and is too short whenever any are. The median here, {overall['median']:.3g}, uses every row.",
        "Whether a row has ended yet is assumed to depend only on when it began, not on how long it was always going "
        "to take. That fails if, say, the longest waiters were moved to another list and dropped from the table.",
        "Everything in the table is treated as one period: if things got faster or slower during it, this is the blend.",
        f"Ranges are {level:.0%} ranges for the curve at each time, from Greenwood's formula. A range for a median is "
        "where the range for the curve crosses one half.",
        *read.notes,
    ]
    if unreached:
        assumptions.append(
            "No median can be given for " + ", ".join(unreached) + ": fewer than half have finished within the time "
            "the table covers. The median is longer than the longest time seen."
        )
    checks = [
        Check(
            "every figure rests on enough finished rows",
            not thin,
            f"the smallest group has {int(summary['finished'].min())} finished rows"
            + (f"; fewer than {_MIN_EVENTS} in: {', '.join(thin)}. Their figures are rough" if thin else ""),
        ),
        Check(
            "the median is reached",
            not unreached,
            "at least half have finished in every group" if not unreached else f"not reached in: {', '.join(unreached)}",
        ),
    ]
    if at:
        checks.append(
            Check(
                "every time asked about is within the time people were followed for",
                not beyond,
                "all of them"
                if not beyond
                else "no figure is given for " + "; ".join(beyond) + ". Nobody was followed that long and some were still "
                "waiting when the extract was taken, so the data cannot say what share are still waiting by then",
            )
        )
        checks.append(
            Check(
                "every share asked for rests on enough people still being followed",
                not few,
                f"at least {_MIN_FOLLOWED} people were still being followed at every time asked about"
                if not few
                else f"fewer than {_MIN_FOLLOWED} at " + "; ".join(few) + ". The figure is given, but it rests on that handful "
                "of people: read its range, and see .details['numbers followed']",
            )
        )
        assumptions.append(
            "A share still waiting is given only up to the longest time anyone in that group was followed for. Beyond it "
            "the data are silent, unless everyone had finished by then, and no figure is given."
        )
    assumptions.append(
        ".details['numbers followed'] shows how many people each part of the curve rests on: those whose wait had "
        "reached that length (still followed), those who finished before it, and those lost sight of before it because "
        "the extract was taken while they were still waiting. The far end of a curve always rests on few people."
    )
    zero = int((length[happened] == 0).sum())
    if zero:
        assumptions.append(f"{zero} rows end at the moment they start and are counted as taking no time.")
    if group:
        checks.append(
            Check(
                "every row has a group",
                ungrouped == 0,
                f"{ungrouped} rows have no {group!r}. They are counted under {MISSING_GROUP!r}" if ungrouped else "",
            )
        )
    whole_days = bool((data["start"] == data["start"].dt.normalize()).all() and (data["end"].dropna() == data["end"].dropna().dt.normalize()).all())
    if unit == "hours":
        checks.append(
            Check(
                "the times have a time of day",
                not whole_days,
                "every start and end is at midnight: these are dates, and lengths in hours are only good to the day"
                if whole_days
                else "",
            )
        )
    copied = copied_rows_check(table, read.columns_used)
    if copied:
        checks.append(copied)
    settings = record_settings(
        "event_times", table, {"start": start, "end": end, "group": group}, unit=unit, at=at, level=level,
        period_end=period_end, period_end_used=taken,
    )
    details = {"summary": summary, "numbers followed": pd.DataFrame(followed)}
    if open_share:
        details["still waiting, by how long so far"] = _open_table(length[~happened], unit)
    return Result("event_times", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)


def _open_table(so_far: np.ndarray, unit: str) -> pd.DataFrame:
    """The waits still going on, in bands: who is in the queue now is a different question from how long it takes."""
    edges = np.unique(np.quantile(so_far, [0, 0.25, 0.5, 0.75, 0.9, 1.0]))
    if len(edges) < 2:
        return pd.DataFrame({f"waiting so far ({unit})": [f"{edges[0]:.3g}"], "rows": [len(so_far)]})
    bands = pd.cut(so_far, edges, include_lowest=True)
    counts = pd.Series(bands).value_counts(sort=False)
    return pd.DataFrame({f"waiting so far ({unit})": [f"{b.left:.3g} to {b.right:.3g}" for b in counts.index], "rows": counts.to_numpy()})
