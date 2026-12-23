"""Bed occupancy over time, counted from stays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hospitools.columns import (
    MISSING_GROUP,
    ColumnError,
    as_moment,
    check_interval,
    copied_rows_check,
    label_groups,
    resolve_columns,
)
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


def occupancy(
    table: pd.DataFrame,
    start: str = "admitted",
    end: str = "discharged",
    group: str | None = None,
    freq: str = "D",
    period_start: str | pd.Timestamp | None = None,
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

    Returns
    -------
    Result
        ``.to_frame()`` has one row per time (and group) with the number occupied.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=60, scale=0.3)
    >>> result = ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start)
    >>> daily = result.to_frame()
    >>> all_passed = result.ok
    """
    try:
        step = pd.Timedelta(pd.tseries.frequencies.to_offset(freq))
    except (ValueError, TypeError) as err:
        raise ValueError(f"freq must be a fixed step such as 'D' (daily), 'h' (hourly) or '15min'; got {freq!r}") from err
    if step <= pd.Timedelta(0):
        raise ValueError(f"freq must be a positive step, got {freq!r}")
    roles = ["start", "end"] + (["group"] if group else [])
    mapping = {"start": start, "end": end} | ({"group": group} if group else {})
    data = resolve_columns(table, roles, mapping, datetimes=["start", "end"])
    notes = data.attrs.get("notes", [])
    if data.empty:
        raise ColumnError("the table has no rows")
    check_interval(data, "start", "end")
    ungrouped = 0
    if group:
        data["group"], ungrouped = label_groups(data["group"])

    open_stays = int(data["end"].isna().sum())
    last = max(data["start"].max(), data["end"].max()) if data["end"].notna().any() else data["start"].max()
    if period_start is None:
        first = data["start"].min()
        in_progress_at_start = 0
    else:
        first = as_moment(period_start, "period_start")
        if first > last:
            raise ColumnError(f"period_start {first} is after the last time in the data ({last})")
        in_progress_at_start = int(((data["start"] < first) & ~(data["end"] < first)).sum())
    times = pd.date_range(first.ceil(freq), last.floor(freq), freq=freq)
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

    headline = {
        "mean occupied": round(float(settled.mean()), 1),
        "peak occupied": int(settled.max()),
        "peak time": settled.idxmax(),
        "95th percentile occupied": round(float(settled.quantile(0.95)), 1),
        "stays counted": int(len(data)),
    }
    checks.append(
        Check(
            "enough counts for a stable average",
            len(settled) >= 28 if freq.upper() == "D" else len(settled) >= 2,
            f"{len(settled)} counts used for the headline figures",
        )
    )
    copied = copied_rows_check(table, len(roles))
    if copied:
        checks.append(copied)
    return Result("occupancy", headline, out, assumptions, checks, _plotter=_plot)
