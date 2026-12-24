"""What every tool means by a period, a step and an interval.

Internal: nothing here is part of the public interface, and it may change
before 1.0. The conventions it implements are written up in
``dev/core-conventions.md``.

The short version:

- Time is local clock time with no zone.
- A period includes its start and excludes its end. The end is the moment
  the extract was taken: anything not finished by then is still open.
- A count taken at a moment is labelled with that moment. A total over a step
  is labelled with the start of the step.
- An interval is something that starts, may end, and belongs to streams.
  An empty end means "still open", never "unknown".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hospitools.columns import ColumnError, _example_rows, as_flags, as_moment, label_groups, resolve_columns

DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
WEEK = pd.Timedelta(days=7)


def record_settings(tool: str, table, columns: dict, **arguments) -> dict:
    """What a result needs to carry so that someone else can see how it was produced, and repeat it.

    ``columns`` maps what each column was used as to the caller's column name;
    ``arguments`` are the tool's other arguments. Everything is reduced to
    plain text, numbers and dates, so that it can be shown or saved anywhere.
    """
    import sys

    import numpy

    import hospitools

    def plain(value):
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, pd.Timestamp):
            return value.floor("us").to_pydatetime()  # a plain date and time holds nothing finer
        if isinstance(value, dict):
            return ", ".join(f"{k}: {plain(v)}" for k, v in value.items()) or None
        if isinstance(value, (list, tuple, set, pd.Index)):
            return ", ".join(str(plain(v)) for v in value) or None
        if hasattr(value, "item"):
            return value.item()
        return str(value)

    settings = {
        "tool": tool,
        "hospitools version": hospitools.__version__,
        "run at": pd.Timestamp.now().floor("s").to_pydatetime(),
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "pandas": pd.__version__,
        "numpy": numpy.__version__,
        "rows in table": len(table),
    }
    settings |= {f"column used as {role}": name for role, name in columns.items() if name}
    settings |= {name: plain(value) for name, value in arguments.items()}
    return settings


@dataclass
class Capacity:
    """How many there are of something (beds, staff, slots) over time, for the whole and for each group.

    Capacity is always a schedule: each value holds from its date until the
    next one. A single number is the schedule with one row.
    """

    schedules: dict  # group, or None for the whole -> (dates each value starts from, values)

    @property
    def by_group(self) -> bool:
        return None not in self.schedules

    def at(self, times, group=None) -> np.ndarray:
        """The capacity at each time. With ``group`` left out: the whole, which is the sum of the groups if they were given."""
        if group is None and self.by_group:
            return np.sum([self.at(times, g) for g in self.schedules], axis=0)
        starts, values = self.schedules[group]
        position = np.searchsorted(starts, np.asarray(times, dtype="datetime64[ns]"), side="right") - 1
        return np.where(position >= 0, values[np.maximum(position, 0)], np.nan)


def read_capacity(capacity, groups=None) -> Capacity:
    """Read ``capacity=`` in any of the forms a tool accepts.

    - a number: that many throughout;
    - ``{group: number}``: that many in each group throughout;
    - a table with a ``capacity`` column, and optionally ``from`` (the date
      each value starts to hold; one row with no ``from`` holds throughout)
      and ``group``.

    ``groups`` are the groups in the data. Capacity given by group must cover
    every one of them.
    """
    def number(value, what):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"capacity must be a positive number, got {value!r} for {what}")
        return float(value)

    always = np.array([np.datetime64("1677-09-22", "ns")])  # before any date that can be held
    if isinstance(capacity, Mapping):
        schedules = {str(g): (always, np.array([number(v, g)])) for g, v in capacity.items()}
    elif isinstance(capacity, pd.DataFrame):
        if "capacity" not in capacity.columns:
            raise ValueError("a capacity table needs a column called 'capacity', and may have 'from' and 'group'")
        unknown = sorted(set(capacity.columns) - {"capacity", "from", "group"})
        if unknown:
            raise ValueError(f"a capacity table has columns 'capacity', 'from' and 'group' only; found {unknown}")
        table = capacity.copy()
        table["capacity"] = [number(v, "a row of the table") for v in table["capacity"]]
        if "from" in table.columns:
            table["from"] = [np.datetime64("1677-09-22", "ns") if pd.isna(v) else np.datetime64(as_moment(v, "from"), "ns") for v in table["from"]]
        else:
            table["from"] = always[0]
        table["group"] = table["group"].astype(str) if "group" in table.columns else None
        schedules = {}
        for g, part in table.groupby("group", sort=True, dropna=False) if "group" in capacity.columns else [(None, table)]:
            part = part.sort_values("from")
            if part["from"].duplicated().any():
                raise ValueError("a capacity table has two rows starting on the same date" + (f" for {g!r}" if g is not None else ""))
            schedules[g] = (part["from"].to_numpy(dtype="datetime64[ns]"), part["capacity"].to_numpy(dtype=float))
    else:
        schedules = {None: (always, np.array([number(capacity, "capacity")]))}
    if None not in schedules:
        if groups is None:
            raise ValueError("capacity was given by group, so the tool needs group= as well")
        missing = sorted(set(groups) - set(schedules))
        extra = sorted(set(schedules) - set(groups))
        if missing or extra:
            raise ValueError(
                "capacity by group must name the groups in the data"
                + (f"; no capacity for {missing}" if missing else "")
                + (f"; not in the data: {extra}" if extra else "")
            )
    return Capacity(schedules)


def flag_column(name: str) -> str:
    """The name a caller's yes/no column is held under inside a tool."""
    return f"flag:{name}"


def to_step(freq) -> pd.Timedelta:
    """A fixed length of time from a frequency such as ``"D"``, ``"h"`` or ``"15min"``."""
    try:
        step = pd.Timedelta(pd.tseries.frequencies.to_offset(freq))
    except (ValueError, TypeError) as err:
        raise ValueError(f"freq must be a fixed step such as 'D' (daily), 'h' (hourly) or '15min'; got {freq!r}") from err
    if pd.isna(step):
        raise ValueError(f"freq must be a fixed step such as 'D' (daily), 'h' (hourly) or '15min'; got {freq!r}")
    if step <= pd.Timedelta(0):
        raise ValueError(f"freq must be a positive step, got {freq!r}")
    return step


def steps(first: pd.Timestamp, end: pd.Timestamp, step: pd.Timedelta) -> pd.DatetimeIndex:
    """The start of every whole step from ``first`` up to, but not reaching past, ``end``."""
    count = max(int((end - first) // step), 0)
    return pd.date_range(first, periods=count, freq=step)


def whole_weeks(first: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """The Monday of every week that lies wholly inside the period (weeks run Monday to Sunday)."""
    monday = first.normalize() + pd.Timedelta(days=(-first.day_of_week) % 7)
    return steps(monday, end, WEEK)


def moments(first: pd.Timestamp, last: pd.Timestamp, step: pd.Timedelta) -> pd.DatetimeIndex:
    """Every moment on the ``step`` grid from ``first`` to ``last``, both included: the times a count is taken at."""
    return pd.date_range(first.ceil(step), last.floor(step), freq=step)


def monday_of(times: pd.Series) -> pd.Series:
    """The Monday that starts the week each time falls in."""
    days = times.dt.normalize()
    return days - pd.to_timedelta(days.dt.day_of_week, unit="D")


@dataclass
class Intervals:
    """A table of things that start and may end, read once and checked, for any tool to use.

    ``data`` has a ``start`` column, an ``end`` column when the table has one
    (empty where the interval is still open), one text column per stream, one
    true/false column per flag (named by ``flag_column``, so that it cannot
    collide with anything else), and any value columns asked for.
    """

    data: pd.DataFrame
    period_start: pd.Timestamp | None
    period_end: pd.Timestamp | None
    sources: dict[str, str]  # role -> the caller's column name
    notes: list[str] = field(default_factory=list)  # things done to the data that the reader should be told
    missing_streams: dict[str, int] = field(default_factory=dict)  # stream role -> rows with no value
    empty_flags: dict[str, int] = field(default_factory=dict)  # flag column -> rows with no value
    undated: int = 0  # rows left out because they had no start
    columns_used: int = 0

    @property
    def has_end(self) -> bool:
        return "end" in self.data.columns


def read_intervals(
    table,
    start: str,
    end: str | None = None,
    streams: dict[str, str | None] | None = None,
    flags=(),
    values: dict[str, str | None] | None = None,
    period_start=None,
    period_end=None,
    drop_undated: bool = False,
) -> Intervals:
    """Read a caller's table as intervals, applying every shared rule in one place.

    Parameters
    ----------
    start, end
        The caller's column names. ``end`` may be left out for events that
        only have a time.
    streams
        ``{role: column}`` for columns that split the rows into groups.
        A role whose column is None is skipped.
    flags
        Yes/no columns.
    values
        ``{role: column}`` for other columns to carry along unchanged.
    drop_undated
        Leave out rows with no start and count them, instead of refusing them.
    """
    streams = {role: column for role, column in (streams or {}).items() if column}
    values = {role: column for role, column in (values or {}).items() if column}
    flags = list(flags)
    # a caller's own column names are kept apart from the names used here, so a flag called "finished" or
    # "start" cannot land on top of a column a tool works with
    roles = ["start"] + (["end"] if end else []) + list(streams) + [flag_column(f) for f in flags] + list(values)
    mapping = {"start": start} | ({"end": end} if end else {}) | streams | {flag_column(f): f for f in flags} | values
    data = resolve_columns(table, roles, mapping, datetimes=["start", "end"] if end else ["start"])
    notes = list(data.attrs.get("notes", []))
    if data.empty:
        raise ColumnError("the table has no rows")

    undated = 0
    no_start = data["start"].isna()
    if no_start.any():
        if not drop_undated:
            raise ColumnError(f"{start!r} is missing at rows {_example_rows(no_start)}. Remove those rows or fill them in")
        undated = int(no_start.sum())
        data = data[~no_start]
        if data.empty:
            raise ColumnError(f"no row has a value in {start!r}")
    if end:
        backwards = data["end"] < data["start"]
        if backwards.any():
            raise ColumnError(f"{end!r} is before {start!r} at rows {_example_rows(backwards)}")

    missing_streams, empty_flags = {}, {}
    for role in streams:
        data[role], missing_streams[role] = label_groups(data[role])
    for flag in flags:
        data[flag_column(flag)], empty = as_flags(data[flag_column(flag)], flag)
        if empty:
            empty_flags[flag] = empty

    begin = as_moment(period_start, "period_start") if period_start is not None else None
    finish = as_moment(period_end, "period_end") if period_end is not None else None
    if begin is not None and finish is not None and finish <= begin:
        raise ColumnError("period_end must be after period_start")
    return Intervals(data, begin, finish, mapping, notes, missing_streams, empty_flags, undated, len(set(mapping.values())))
