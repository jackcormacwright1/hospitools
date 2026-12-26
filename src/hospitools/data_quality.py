"""Is this table fit to use? Every fault the tools look for, and some they cannot, in one report.

Each tool checks what it needs and stops at the first thing it cannot work
with, so a table with five faults is met one refusal at a time. This looks for
all of them at once, refuses nothing, and says what each one would do to an
answer.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from hospitools._core import DAY, WEEK, monday_of, record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import ColumnError, _example_rows, _to_datetimes, as_moment
from hospitools.results import Check, Result

_LATE_GROUP = pd.Timedelta(days=28)  # a group that starts this long after the table does, or stops this long before
_HANDOVER = pd.Timedelta(days=7)  # one group stopping and another starting this close together looks like a renaming
_MIN_GROUP_ROWS = 30
_THIN_WEEK = 0.5  # a week with under this share of the usual rows looks incomplete
_FAR = 10  # times the middle half's width beyond it, for a value to be called far outside the rest


def _plot(result: Result) -> Chart:
    weeks = result.details["rows by week"]
    chart = Chart(title="Rows by week", ylabel="rows")
    chart.layers = [Layer("line", "rows", weeks["week"], weeks["rows"], colour=0)]
    thin = weeks[weeks["looks incomplete"]]
    if len(thin):
        chart.layers.append(Layer("points", "looks incomplete", thin["week"], thin["rows"], lower=thin["rows"], upper=thin["rows"], colour=1))
    return chart


def _read_dates(table, column, role):
    """A date column as dates, or the reason the tools would refuse it."""
    try:
        dates, _ = _to_datetimes(table[column], column, role)
        return dates, None
    except ColumnError as err:
        return None, str(err)


def _plain(label) -> str:
    """A group's name with case, spacing and punctuation taken out, to find one group spelt two ways."""
    return re.sub(r"[^a-z0-9]+", "", str(label).casefold())


def data_quality(
    table: pd.DataFrame,
    start: str,
    end: str | None = None,
    id: str | None = None,  # noqa: A002 - the word an analyst would use
    person: str | None = None,
    group: str | None = None,
    value: str | None = None,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
) -> Result:
    """Look over a table for everything that would mislead an analysis, before running one.

    Nothing is refused and nothing is changed. Each fault is counted, example
    rows are given, and the report says what the fault would do to an answer.

    Parameters
    ----------
    table
        One row per stay, attendance, referral or other event.
    start
        Name of the column holding when each one began (or simply happened).
    end
        Name of the column holding when each one ended, if the table has one.
        Empty means not yet ended.
    id
        Name of a column that should be different on every row: a spell or
        attendance number.
    person
        Name of a column identifying the patient. With ``end``, one person in
        two places at once is looked for.
    group
        Name of a column the table would be split by: ward, site, specialty.
    value
        Name of a column of numbers that would be added up or averaged.
    period_start, period_end
        The span the table is meant to cover. ``period_end`` is the moment the
        extract was taken.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per check: whether it passed, how many
        rows are affected, and what to do. ``.details["rows by week"]`` shows
        where rows are thin; ``.plot()`` draws it.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=120, scale=0.3)
    >>> report = ht.data_quality(hospital.spells, start="admitted", end="discharged", id="spell_id",
    ...                          group="ward_group", period_end=hospital.end)
    >>> report.ok
    True
    """
    if not isinstance(table, pd.DataFrame):
        raise ColumnError(f"expected a pandas DataFrame, got {type(table).__name__}")
    named = {"start": start, "end": end, "id": id, "person": person, "group": group, "value": value}
    missing = {role: column for role, column in named.items() if column is not None and column not in table.columns}
    if missing:
        raise ColumnError(
            "the table has no column called " + ", ".join(f"{column!r} (given as {role}=)" for role, column in missing.items())
            + f". It has: {list(table.columns)}"
        )
    if table.empty:
        raise ColumnError("the table has no rows")
    begin = as_moment(period_start, "period_start") if period_start is not None else None
    finish = as_moment(period_end, "period_end") if period_end is not None else None
    if begin is not None and finish is not None and finish <= begin:
        raise ColumnError("period_end must be after period_start")

    n = len(table)
    found: list[tuple[str, bool, int, str]] = []  # check, passed, rows affected, detail
    not_rows: set[str] = set()  # checks whose count is of something other than rows, and so has no share of rows

    def report(name: str, mask=None, bad: str = "", good: str = "", passed: bool | None = None, rows: int | None = None):
        """Record one check. ``mask`` marks the rows at fault; a check with no rows to mark gives ``passed`` itself."""
        count = int(mask.sum()) if mask is not None else int(rows or 0)
        fine = count == 0 if passed is None else passed
        where = f" Rows {_example_rows(mask)}." if mask is not None and count and not fine else ""
        found.append((name, fine, count, (good if fine else bad) + where))

    # ---- dates ---------------------------------------------------------------------------
    starts, refused = _read_dates(table, start, "start")
    report(f"{start!r} can be read as dates", passed=refused is None, bad=f"Every tool will refuse this column: {refused}", good="read as dates")
    ends = None
    if end:
        ends, refused = _read_dates(table, end, "end")
        report(f"{end!r} can be read as dates", passed=refused is None, bad=f"Every tool will refuse this column: {refused}", good="read as dates")

    weeks = pd.DataFrame(columns=["week", "rows", "usual", "looks incomplete"])
    if starts is not None:
        undated = starts.isna()
        report(f"every row has a value in {start!r}", undated, f"{int(undated.sum())} rows have none. occupancy and beds refuse them; the series tools leave them out.", "none missing")
        dated = starts[~undated]
        first, last = dated.min(), dated.max()
        if finish is not None:
            late = starts >= finish
            report("no row starts after the period ends", late, f"{int(late.sum())} rows start on or after period_end ({finish:%Y-%m-%d %H:%M}). They are left out by the tools; check the extract date.", "none")
        if begin is not None and not end:
            early = starts < begin
            report("no row starts before the period begins", early, f"{int(early.sum())} rows start before period_start ({begin:%Y-%m-%d}).", "none")

        # rows by week: a week with far fewer rows than its neighbours is usually a week of missing data
        week_of = monday_of(dated[(dated >= (begin if begin is not None else first)) & (dated < (finish if finish is not None else last + DAY))])
        counts = week_of.value_counts().sort_index()
        if len(counts):
            # Explicit extract bounds can include whole weeks with no records.
            left = counts.index[0] if begin is None else begin.normalize() - begin.day_of_week * DAY
            last_day = None if finish is None else (finish - pd.Timedelta(1, unit="ns")).normalize()
            right = counts.index[-1] if last_day is None else last_day - last_day.day_of_week * DAY
            every = pd.date_range(left, right, freq=WEEK)
            counts = counts.reindex(every, fill_value=0)
            # What is usual for a week is the middle of the weeks around it that have rows in them. Empty weeks are
            # left out of that, or a run of missing weeks would become the new normal and pass. Where too few weeks
            # nearby have anything in them, the middle of all the weeks that do is used.
            whole = np.ones(len(counts), dtype=bool)
            whole[0] = (begin if begin is not None else first) <= counts.index[0]  # the first and last weeks may be part-weeks
            whole[-1] &= (finish if finish is not None else last + DAY) >= counts.index[-1] + WEEK
            active = counts.where(whole & (counts.to_numpy() > 0))
            usual = active.rolling(9, center=True, min_periods=3).median()
            # Weeks are judged only inside the span the table is meant to cover: the stated period, or without one,
            # from the first ordinary week to the last. A table of stays begins with a thin scatter of long stays
            # that started months before the rest, building up to the period, and those weeks are missing nothing.
            inside = np.zeros(len(counts), dtype=bool)
            if active.notna().sum() >= 3:
                typical = active.median()
                ordinary = np.flatnonzero(counts.to_numpy() >= _THIN_WEEK * typical)
                if len(ordinary):
                    inside[(0 if begin is not None else ordinary[0]) : (len(counts) if finish is not None else ordinary[-1] + 1)] = True
                usual = usual.where(~(usual.isna() & inside), typical)
            thin = whole & inside & (usual.to_numpy() >= 20) & (counts.to_numpy() < _THIN_WEEK * usual.to_numpy())
            weeks = pd.DataFrame({"week": counts.index, "rows": counts.to_numpy(), "usual": usual.to_numpy(), "looks incomplete": thin})
            weeks = weeks[whole].reset_index(drop=True)  # a part-week at either end is not a thin week, and is not shown as one
            listed = ", ".join(f"{w:%Y-%m-%d}" for w in counts.index[thin][:6]) + (f" and {int(thin.sum()) - 6} more" if thin.sum() > 6 else "")
            not_rows.add("every week has about the usual number of rows")  # it counts weeks
            report(
                "every week has about the usual number of rows", passed=not thin.any(), rows=int(thin.sum()),
                bad=f"{int(thin.sum())} weeks have under half the usual number of rows: weeks starting {listed}. If data are "
                    "missing, every tool reads those weeks as quiet: forecasts are pulled down, spc marks a shift, beds are under-counted.",
                good=f"{int(whole.sum())} whole weeks, none thin" if (usual >= 20).any() else f"{int(whole.sum())} whole weeks; too few rows a week to tell a thin one",
            )

        clock = dated - dated.dt.normalize()
        at_midnight = float((clock == pd.Timedelta(0)).mean())
        mixed = 0.02 < at_midnight < 0.98
        report(
            f"{start!r} has a time of day on every row, or on none", passed=not mixed, rows=int((clock == pd.Timedelta(0)).sum()) if mixed else 0,
            bad=f"{at_midnight:.0%} of rows are at exactly midnight and the rest have a time: some rows probably carry a date only. "
                "Hourly results (occupancy by hour, the daytime peak in beds, ed) would put those rows at midnight.",
            good="dates only: use daily results, not hourly" if at_midnight >= 0.98 else "times of day throughout",
        )

    if starts is not None and ends is not None:
        backwards = ends < starts
        report(f"no row has {end!r} before {start!r}", backwards, f"{int(backwards.sum())} rows end before they start. Every tool that uses both columns refuses the table.", "none")
        both = starts.notna() & ends.notna() & ~backwards
        length = (ends - starts)[both]
        nothing = (ends == starts) & both
        report(
            "few rows last no time at all", passed=nothing.mean() <= 0.01, rows=int(nothing.sum()),
            bad=f"{int(nothing.sum())} rows ({nothing.mean():.1%}) start and end at the same moment. If dates were recorded without times, "
                "same-day stays look like this, and occupancy counts them as never there.",
            good=f"{int(nothing.sum())} rows",
        )
        over_a_year = both & ((ends - starts) > pd.Timedelta(days=365))
        report("no row lasts more than a year", over_a_year, f"{int(over_a_year.sum())} rows last over a year. If they are not real, they hold a bed in every count and stretch every average.", "none")

        open_rows = starts.notna() & ends.isna()
        taken = finish if finish is not None else max(starts.max(), ends.max())
        if open_rows.any() and len(length) >= 100:
            # some rows are open because the stay is a long one. How many to expect follows from how long the longest
            # finished rows lasted: more than that, by a margin chance does not explain, are ends that were never recorded
            long_for_here = length.quantile(0.99)
            old = open_rows & ((taken - starts) > long_for_here) & ((taken - starts) > pd.Timedelta(days=2))
            covered = max((taken - starts.min()) / DAY, 1.0)
            beyond = (length[length > long_for_here] - long_for_here) / DAY
            expected = float(beyond.sum() / covered)
            # the figure is rough, and low if anything (the longest stays are the ones not yet finished), so it is
            # doubled before anything is called too many
            too_many = int(old.sum()) > 2 * expected + 3 * np.sqrt(2 * expected) + 2
            report(
                f"rows with no {end!r} are recent enough to be still open", old if too_many else None, passed=not too_many,
                bad=f"{int(old.sum())} rows have no end and began more than {long_for_here / DAY:.0f} days before the table ends, which is "
                    f"longer than 99% of finished rows lasted. From the long stays there really are, somewhere between {expected:.0f} and "
                    f"{2 * expected:.0f} would be expected. The rest are probably ends that were never recorded, and each is counted "
                    "as still there: occupancy and beds are over-counted by that many.",
                good=f"{int(open_rows.sum())} open rows; {int(old.sum())} are old, and {expected:.0f} to {2 * expected:.0f} would be expected to be",
            )
        end_clock = ends[both] - ends[both].dt.normalize()
        if len(end_clock):
            end_midnight = float((end_clock == pd.Timedelta(0)).mean())
            start_midnight = float((starts[both] == starts[both].dt.normalize()).mean())
            stamped = end_midnight > 0.02 and end_midnight < 0.98 or (end_midnight >= 0.98 and start_midnight < 0.98)
            report(
                f"{end!r} has a time of day on every row, or on none", passed=not stamped,
                rows=int((end_clock == pd.Timedelta(0)).sum()) if stamped else 0,
                bad=f"{end_midnight:.0%} of ends are at exactly midnight while starts have times: ends were probably stamped with a date only. "
                    "A stay then ends at the start of its last day, so occupancy by hour and the daytime peak are too low.",
                good="dates only" if end_midnight >= 0.98 else "times of day throughout",
            )
            timed = end_clock[end_clock != pd.Timedelta(0)]
            if len(timed) >= 100:
                commonest = timed.value_counts()
                share = float(commonest.iloc[0] / len(timed))
                moment = commonest.index[0]
                report(
                    f"no one time of day is overused in {end!r}", passed=share <= 0.05, rows=int(commonest.iloc[0]) if share > 0.05 else 0,
                    bad=f"{share:.0%} of ends that have a time are at exactly {int(moment / pd.Timedelta(hours=1)):02d}:{moment.components.minutes:02d}: "
                        "a time entered by default, not the real one. Results by hour of the day are distorted at that hour.",
                    good="none stands out",
                )
        if person:
            people = table[person]
            # a row with no end is still open, and anything that starts after it overlaps it
            still_open = starts.notna() & ends.isna()
            usable = (both | still_open) & people.notna()
            until = ends.where(~still_open, pd.Timestamp.max.floor("D"))
            ordered = pd.DataFrame({"person": people[usable], "start": starts[usable], "end": until[usable]}).sort_values(["person", "start"], kind="stable")
            overlapping = (ordered["person"] == ordered["person"].shift()) & (ordered["start"] < ordered.groupby("person")["end"].cummax().shift())
            flagged = pd.Series(False, index=table.index)
            flagged.loc[ordered.index[overlapping.to_numpy()]] = True
            report(
                "nobody is in two places at once", flagged,
                f"{int(flagged.sum())} rows begin while an earlier row for the same {person!r} is still open. A join that duplicated "
                "stays, or ward moves recorded as separate stays, look like this; each is counted as an extra occupied bed.",
                "no overlaps",
            )

    # ---- whole rows and identifiers ------------------------------------------------------
    try:
        copies = table.duplicated()
        report("no row is an exact copy of another", copies, f"{int(copies.sum())} rows repeat an earlier row in every column. Each is counted again by every tool: remove them with table.drop_duplicates().", "none")
    except TypeError:  # a column of lists or dictionaries cannot be compared
        pass
    if id:
        blank = table[id].isna()
        report(f"every row has a value in {id!r}", blank, f"{int(blank.sum())} rows have none.", "none missing")
        repeated = table[id].duplicated() & ~blank
        report(f"no value of {id!r} appears twice", repeated, f"{int(repeated.sum())} rows repeat an earlier {id!r}. If a join has multiplied rows, everything counted is too high.", "all different")

    # ---- groups --------------------------------------------------------------------------
    if group:
        labels = table[group]
        empty = labels.isna() | (labels.astype("string").str.strip() == "").fillna(False)
        report(f"every row has a value in {group!r}", empty, f"{int(empty.sum())} rows have none. The tools keep them as a group called '(missing)'.", "none missing")
        names = labels[~empty].astype(str)
        spellings = names.groupby(names.map(_plain)).unique()
        twice = [sorted(v) for v in spellings if len(v) > 1]
        report(
            f"each value of {group!r} is spelt one way", passed=not twice, rows=int(names.map(_plain).isin([_plain(v[0]) for v in twice]).sum()),
            bad="the same name spelt differently: " + "; ".join(" / ".join(repr(x) for x in v) for v in twice[:5]) + ". Each spelling is treated as its own group.",
            good=f"{names.nunique()} groups",
        )
        if starts is not None and starts.notna().any():
            dated_names = pd.DataFrame({"group": names, "start": starts[~empty]}).dropna()
            spans = dated_names.groupby("group")["start"].agg(["min", "max", "size"])
            spans = spans[spans["size"] >= _MIN_GROUP_ROWS]
            # the span most rows fall in: a few long stays that began well before the rest do not set it
            whole_first, whole_last = dated_names["start"].quantile(0.01), dated_names["start"].quantile(0.99)
            begins_late = spans[spans["min"] > whole_first + _LATE_GROUP]
            stops_early = spans[spans["max"] < whole_last - _LATE_GROUP]
            notes = []
            for stopped, row in stops_early.iterrows():
                heirs = begins_late[(begins_late["min"] - row["max"]).abs() <= _HANDOVER]
                if len(heirs):
                    notes.append(f"{stopped!r} stops on {row['max']:%Y-%m-%d} and {heirs.index[0]!r} starts on {heirs['min'].iloc[0]:%Y-%m-%d}: possibly one group renamed")
            partial = sorted(set(begins_late.index) | set(stops_early.index))
            others = [g for g in partial if not any(repr(g) in note for note in notes)]
            if others:
                notes.append("not present throughout: " + ", ".join(repr(g) for g in others[:6]))
            report(
                f"every value of {group!r} runs the whole length of the table", passed=not partial, rows=int(names.isin(partial).sum()),
                bad="; ".join(notes) + ". A group that starts or stops part-way looks like a step change to forecast and spc, and a renamed group is treated as two.",
                good=f"all {len(spans)} groups with {_MIN_GROUP_ROWS} rows or more",
            )

    # ---- values --------------------------------------------------------------------------
    if value:
        raw = table[value]
        numbers = pd.to_numeric(raw, errors="coerce") if not pd.api.types.is_datetime64_any_dtype(raw) else pd.Series(np.nan, index=raw.index)
        if pd.api.types.is_bool_dtype(numbers):
            numbers = numbers.astype(float)
        not_numbers = numbers.isna() & raw.notna()
        report(f"every value in {value!r} is a number", not_numbers, f"{int(not_numbers.sum())} values are not numbers. forecast, spc and compare refuse the column.", "all numbers")
        absent = raw.isna()
        report(f"no value in {value!r} is missing", absent, f"{int(absent.sum())} rows have none. forecast and spc refuse rows that have a date and no value.", "none missing")
        endless = np.isinf(numbers)
        present = numbers[numbers.notna() & ~endless]
        if len(present) >= 20:
            q1, q3 = present.quantile([0.25, 0.75])
            width = q3 - q1
            far = (numbers.notna() & ~endless & ((numbers > q3 + _FAR * width) | (numbers < q1 - _FAR * width))) if width > 0 else pd.Series(False, index=numbers.index)
            far = far | endless
            report(
                f"no value in {value!r} is far outside the rest", far,
                f"{int(far.sum())} values lie more than {_FAR} times the width of the middle half beyond it (the middle half runs {q1:g} to {q3:g}). "
                "One impossible value moves every average and total it is part of.",
                "none",
            )

    out = pd.DataFrame(found, columns=["check", "passed", "rows", "what it means"])
    out.insert(3, "share of rows", (out["rows"] / n).where(~out["check"].isin(not_rows)))
    checks = [Check(name, passed, detail) for name, passed, _, detail in found]
    failed = int((~out["passed"]).sum())
    headline = {
        "rows": n,
        "checks run": len(out),
        "checks failed": failed,
    }
    if starts is not None and starts.notna().any():
        headline["first start"] = f"{starts.min():%Y-%m-%d}"
        headline["last start"] = f"{starts.max():%Y-%m-%d}"
    assumptions = [
        "Nothing was changed and nothing was left out: this is a report on the table as it was given.",
        "A passed check means that fault was not found, not that the column is right. Whether a ward name or a date is the "
        "true one cannot be told from the table.",
        "Thin weeks are judged against the weeks around them that have rows in them, so a run of empty weeks cannot "
        "pass for normal. A service that really was quiet (a closure, a strike) is marked too. You will know which it was.",
        "The checks here are the ones a table can answer for itself. A table can pass them all and still be the wrong "
        "extract: check its totals against a figure you already trust.",
    ]
    settings = record_settings("data_quality", table, named, period_start=period_start, period_end=period_end)
    return Result("data_quality", headline, out, assumptions, checks, details={"rows by week": weeks}, settings=settings, _plotter=_plot)
