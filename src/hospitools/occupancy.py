"""Bed occupancy over time, counted from stays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hospitools._core import moments, read_capacity, read_intervals, record_settings, to_step
from hospitools.columns import MISSING_GROUP, ColumnError, copied_rows_check
from hospitools.charts import Chart, Layer
from hospitools.results import Check, Result


def _census(starts: np.ndarray, ends: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Number of stays in progress at each time: started on or before it, not yet ended."""
    begun = np.searchsorted(np.sort(starts), times, side="right")
    finished = np.searchsorted(np.sort(ends), times, side="right")
    return begun - finished


def _plot(result: Result) -> Chart:
    table = result.table
    chart = Chart(title="Bed occupancy", ylabel="beds occupied")
    if "group" in table.columns:
        for i, (name, part) in enumerate(table.groupby("group", sort=True)):
            chart.layers.append(Layer("line", str(name), part["time"], part["occupied"], colour=i))
    else:
        chart.layers.append(Layer("line", "occupied", table["time"], table["occupied"], colour=0))
    return chart


def _describe(capacity):
    """A capacity argument as text, so that a result records exactly what it was given."""
    if isinstance(capacity, pd.DataFrame):
        return "; ".join(
            ", ".join(f"{column}: {'' if pd.isna(value) else value}" for column, value in row.items()) for row in capacity.to_dict("records")
        )
    return capacity


def occupancy(
    table: pd.DataFrame,
    start: str = "admitted",
    end: str = "discharged",
    group: str | None = None,
    freq: str = "D",
    period_start: str | pd.Timestamp | None = None,
    capacity=None,
    full_at: float = 0.92,
) -> Result:
    """Count how many stays were in progress at regular times.

    Parameters
    ----------
    table
        One row per stay.
    start, end
        Names of the columns holding the start and end of each stay. An empty
        ``end`` means the patient is still in hospital.
    group
        Optional column to split the count by (ward, specialty, site).
    freq
        How often to count: ``"D"`` for midnight each day, ``"h"`` for every hour.
    period_start
        The first moment the table is meant to cover. Give this whenever you
        can. Counting starts here, and the tool checks that stays already in
        progress at this moment are in the table. If they are missing (the usual
        result of selecting on admission date), early counts are too low and
        the result says so.

    capacity
        How many beds there are, to get percentages. A number for the whole;
        ``{"Medical": 120, "Surgical": 80}`` for each group; or a table with a
        ``capacity`` column and optionally ``from`` (the date each number
        starts to hold, for beds that open and close) and ``group``.
    full_at
        The share occupied that counts as full: 0.92 for 92%. The result says
        how much of the time occupancy was above it.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per time (and group) with the number
        occupied, and with ``capacity``, the beds given and the percentage.
        ``.details`` has the usual shape of a week: the mean count on each
        weekday, and with an hourly ``freq`` at each hour of each weekday.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=60, scale=0.3)
    >>> result = ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start)
    >>> daily = result.to_frame()
    >>> all_passed = result.ok

    Against the beds there are:

    >>> result = ht.occupancy(hospital.spells, period_start=hospital.start, capacity=160)
    >>> share_of_time_full = result.headline["share of counts above 92%"]
    """
    if isinstance(full_at, bool) or not isinstance(full_at, (int, float)) or not 0 < full_at <= 1:
        raise ValueError("full_at must be a share between 0 and 1, such as 0.92")
    step = to_step(freq)
    read = read_intervals(table, start, end, streams={"group": group}, period_start=period_start)
    data, notes = read.data, read.notes
    ungrouped = read.missing_streams.get("group", 0)

    open_stays = int(data["end"].isna().sum())
    last = max(data["start"].max(), data["end"].max()) if data["end"].notna().any() else data["start"].max()
    if period_start is None:
        first = data["start"].min()
        in_progress_at_start = 0
    else:
        first = read.period_start
        if first > last:
            raise ColumnError(f"period_start {first} is after the last time in the data ({last})")
        in_progress_at_start = int(((data["start"] < first) & ~(data["end"] <= first)).sum())  # ending exactly then is already gone, as in the count
    times = moments(first, last, step)  # each count is labelled with the moment it is taken at
    if len(times) == 0:
        raise ColumnError(f"the data covers less than one step of freq={freq!r}")
    time_values = times.to_numpy()

    def count(part: pd.DataFrame) -> np.ndarray:
        ends = part["end"].dropna().to_numpy()
        return _census(part["start"].to_numpy(), ends, time_values)

    if group:
        pieces = [
            pd.DataFrame({"time": times, "group": name, "occupied": count(part)})
            for name, part in data.groupby("group", sort=True)
        ]
        out = pd.concat(pieces, ignore_index=True)
        total = out.groupby("time", sort=True)["occupied"].sum()
    else:
        out = pd.DataFrame({"time": times, "occupied": count(data)})
        total = out.set_index("time")["occupied"]

    assumptions = [
        "A stay occupies a bed from its start until its end; the bed is free from the end time onwards.",
        f"{open_stays} stays have no end and are counted as still in hospital to the end of the data.",
        *notes,
    ]
    checks = [Check("no stay ends before it starts", True)]
    if group:
        checks.append(
            Check(
                "every stay has a group",
                ungrouped == 0,
                f"{ungrouped} stays have no {group!r}. They are counted under {MISSING_GROUP!r} so that totals stay right"
                if ungrouped
                else "",
            )
        )

    if in_progress_at_start > 0:
        # the table holds the patients who were already in a bed, so every count is complete
        settled = total
        assumptions.append(
            f"{in_progress_at_start} stays were already in progress at {first:%Y-%m-%d %H:%M} and are counted from then."
        )
        checks.append(
            Check("stays in progress at the period start are in the table", True, f"{in_progress_at_start} found")
        )
    else:
        typical_stay = (data["end"] - data["start"]).dropna().quantile(0.95)
        warm_up_ends = first + typical_stay if pd.notna(typical_stay) else first
        settled = total.loc[total.index >= warm_up_ends]
        if settled.empty:
            settled = total
        assumptions.append(
            "Stays that began before the first row of data are unknown, so early counts are too low. "
            f"Headline figures use counts from {warm_up_ends:%Y-%m-%d} onwards (95% of stays are shorter than the gap)."
        )
        if period_start is not None:
            checks.append(
                Check(
                    "stays in progress at the period start are in the table",
                    False,
                    "none found: the table was probably selected on start date. Select stays that overlap the period "
                    "instead (start before the period end, and end on or after the period start or still open).",
                )
            )
        else:
            # A table that does include earlier stays, used without period_start, shows up as a
            # long thin tail of early starts: the few survivors of the weeks before the period.
            span = data["start"].max() - data["start"].min()
            early = data["start"] < data["start"].min() + span / 4
            thin_start = span > pd.Timedelta(days=28) and early.sum() * 3 < (~early).sum() * 0.5
            checks.append(
                Check(
                    "starts are spread evenly from the first row",
                    not thin_start,
                    "few stays start in the first quarter of the data: if the table includes stays that were "
                    "already in progress, pass period_start so that counting begins at the right moment"
                    if thin_start
                    else "",
                )
            )

    available = None
    if capacity is not None:
        beds_there = read_capacity(capacity, sorted(data["group"].unique()) if group else None)
        if group and beds_there.by_group:
            out["capacity"] = np.concatenate([beds_there.at(time_values, name) for name, _ in data.groupby("group", sort=True)])
            out["percent occupied"] = 100 * out["occupied"] / out["capacity"]
        elif not group:
            out["capacity"] = beds_there.at(time_values)
            out["percent occupied"] = 100 * out["occupied"] / out["capacity"]
        available = pd.Series(beds_there.at(total.index.to_numpy()), index=total.index)
        if available.isna().any():
            raise ColumnError(
                f"the capacity table starts after the data do: no capacity is given for {available.index[available.isna()][0]:%Y-%m-%d}. "
                "Add a row for the beds at the start, with 'from' left empty or set to an earlier date"
            )

    headline = {
        "mean occupied": round(float(settled.mean()), 1),
        "peak occupied": int(settled.max()),
        "peak time": settled.idxmax(),
        "95th percentile occupied": round(float(settled.quantile(0.95)), 1),
        "stays counted": int(len(data)),
    }
    if available is not None:
        share = (settled / available.loc[settled.index]).to_numpy()
        above = share > full_at
        longest, current = 0, 0
        for flag in above:
            current = current + 1 if flag else 0
            longest = max(longest, current)
        over = int((share > 1).sum())
        over_by_group = []
        if group and beds_there.by_group:
            # the whole can be well within its beds while one ward is over its own
            in_period = out[out["time"].isin(settled.index)]
            for name, part in in_period.groupby("group", sort=True):
                excess = (part["occupied"] - part["capacity"]).to_numpy()
                if (excess > 0).any():
                    over_by_group.append(f"{name}: {int((excess > 0).sum())} counts above its capacity, by up to {int(np.ceil(excess.max()))} beds")
        headline |= {
            "mean percent occupied": round(100 * float(share.mean()), 1),
            "peak percent occupied": round(100 * float(share.max()), 1),
            f"share of counts above {full_at:.0%}": round(float(above.mean()), 3),
            f"longest run of counts above {full_at:.0%}": longest,
        }
        if group and beds_there.by_group:
            headline["groups above their own capacity at some count"] = len(over_by_group)
        assumptions.append(
            "Percentages are beds occupied over the beds given as capacity at that moment. With groups they are "
            + ("worked out for each group, and for the whole against the sum of the groups' beds." if group and beds_there.by_group
               else "for the whole only, because one figure was given for capacity: give it by group for each group's percentage." if group
               else "for the whole.")
        )
        if freq.upper() == "D":
            assumptions.append("Counts are at midnight, when a hospital is usually at its emptiest: occupancy through the day runs higher than these percentages.")
        checks.append(
            Check(
                "occupancy never exceeds the beds given",
                over == 0 and not over_by_group,
                ("every count is at or below capacity" + (", in every group and for the whole" if group and beds_there.by_group else ""))
                if over == 0 and not over_by_group
                else "; ".join(
                    ([f"the whole: {over} counts above capacity, by up to {int(np.ceil((settled - available.loc[settled.index]).max()))} beds"] if over else [])
                    + over_by_group
                )
                + ". Either "
                "extra beds were open that the capacity leaves out, or the capacity is too low, or the table holds stays "
                "that were not in these beds",
            )
        )
    checks.append(
        Check(
            "enough counts for a stable average",
            len(settled) >= 28 if freq.upper() == "D" else len(settled) >= 2,
            f"{len(settled)} counts used for the headline figures",
        )
    )
    copied = copied_rows_check(table, read.columns_used)
    if copied:
        checks.append(copied)
    settings = record_settings(
        "occupancy", table, {"start": start, "end": end, "group": group}, freq=str(freq), period_start=period_start,
        capacity=_describe(capacity), full_at=full_at,
    )
    # the usual shape of a week: the mean count on each weekday, and at each hour of it when counting by the hour
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = pd.Categorical.from_codes(settled.index.day_of_week, days)
    hourly = pd.Timedelta(to_step(freq)) < pd.Timedelta(days=1)
    if hourly and settled.index.hour.nunique() > 1:
        pattern = settled.groupby([settled.index.hour, weekday], observed=False).mean().unstack().round(1)
        pattern.index.name = "hour"
        pattern = pattern.reset_index()
    else:
        pattern = settled.groupby(weekday, observed=False).agg(["mean", "max", "count"]).round(1)
        pattern.columns = ["mean occupied", "peak occupied", "counts"]
        pattern = pattern.rename_axis("weekday").reset_index()
    weeks = len(settled) * pd.Timedelta(to_step(freq)) / pd.Timedelta(days=7)
    details = {"by weekday and hour" if "hour" in pattern.columns else "by weekday": pattern} if weeks >= 2 else {}
    return Result("occupancy", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
