"""Map a user's own column names onto the roles a tool needs, and check them.

A *role* is what a tool needs a column for ("admitted", "discharged", "group").
The user supplies a mapping from role to the name of their own column.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


class ColumnError(ValueError):
    """Raised when a table does not provide what a tool needs."""


def _example_rows(mask: pd.Series, limit: int = 5) -> str:
    rows = list(mask.index[mask][:limit])
    more = int(mask.sum()) - len(rows)
    return f"{rows}" + (f" and {more} more" if more > 0 else "")


def resolve_columns(
    table: pd.DataFrame,
    roles: Iterable[str],
    columns: Mapping[str, str] | None = None,
    datetimes: Iterable[str] = (),
) -> pd.DataFrame:
    """Return a copy of ``table`` holding only the requested roles, named by role.

    Parameters
    ----------
    table
        The user's data.
    roles
        The roles the calling tool needs.
    columns
        Mapping from role to the user's column name. A role left out of the
        mapping is looked for under its own name.
    datetimes
        Roles whose values must be dates or times. They are converted, and any
        value that cannot be read as a date raises a ``ColumnError``.
    """
    if not isinstance(table, pd.DataFrame):
        raise ColumnError(f"expected a pandas DataFrame, got {type(table).__name__}")

    roles = list(roles)
    columns = dict(columns or {})

    unknown = sorted(set(columns) - set(roles))
    if unknown:
        raise ColumnError(f"columns= names roles this tool does not use: {unknown}. It uses: {roles}")

    sources = {role: columns.get(role, role) for role in roles}
    missing = {role: source for role, source in sources.items() if source not in table.columns}
    if missing:
        detail = ", ".join(f"{role!r} (looked for column {source!r})" for role, source in missing.items())
        raise ColumnError(f"missing column for role {detail}. The table has: {list(table.columns)}")

    out = pd.DataFrame({role: table[source] for role, source in sources.items()}, index=table.index)

    zoned = {}
    for role in datetimes:
        if role not in out.columns:
            raise ColumnError(f"datetimes= names {role!r}, which is not one of the roles {roles}")
        out[role], zoned[role] = _to_datetimes(out[role], sources[role], role)
    if len(set(zoned.values())) > 1:
        with_zone = sorted(sources[r] for r, z in zoned.items() if z)
        without = sorted(sources[r] for r, z in zoned.items() if not z)
        raise ColumnError(
            f"{with_zone} carry a time zone and {without} do not, so they cannot be compared safely. "
            "Put them all on the same clock first"
        )
    notes = []
    if any(zoned.values()):
        notes.append(
            "The dates carried a time zone. Each is read as the clock time in its own zone, and the zone is then dropped, "
            "so midnight means midnight on that clock."
        )
    out.attrs["notes"] = notes
    return out


_NUMBERS_ONLY_DATE = re.compile(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}(?!\d)")


def _to_datetimes(values: pd.Series, source: str, role: str) -> tuple[pd.Series, bool]:
    """Read a column as dates, refusing anything that would have to be guessed. Returns the dates and whether they had a time zone."""
    values = _out_of_arrow(values)
    if pd.api.types.is_datetime64_any_dtype(values):
        converted = values
    elif pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        raise ColumnError(
            f"column {source!r} (role {role!r}) holds numbers, not dates. If they are Excel day numbers, convert them "
            "first with pd.to_datetime(column, unit='D', origin='1899-12-30')"
        )
    else:
        is_text = values.map(lambda v: isinstance(v, str))
        text = values.where(is_text).astype("string").str.strip()
        present = values.notna() & ~(is_text & (text == "")).fillna(False)  # a blank cell is an empty date
        dayfirst = False
        split = text[present & is_text].str.extract(_NUMBERS_ONLY_DATE)
        if split[0].notna().any():
            # 03/04/2026 is 3 April in the UK and 4 March in the US: only read it if the column itself settles which
            first, second = split[0].dropna().astype(int), split[1].dropna().astype(int)
            day_first, month_first = bool((first > 12).any()), bool((second > 12).any())
            if day_first and month_first:
                raise ColumnError(f"column {source!r} (role {role!r}) mixes day-first and month-first dates")
            if not day_first and not month_first:
                raise ColumnError(
                    f"column {source!r} (role {role!r}) has dates such as {text[present & is_text].iloc[0]!r} that could be "
                    "day-first or month-first, and nothing in the column settles which. Convert it yourself first: "
                    "pd.to_datetime(column, dayfirst=True) for UK dates"
                )
            dayfirst = day_first
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                converted = pd.to_datetime(values.where(present), errors="coerce", dayfirst=dayfirst, format="mixed")
            except (ValueError, TypeError) as err:
                raise ColumnError(f"column {source!r} (role {role!r}) could not be read as dates: {err}") from err
        if not pd.api.types.is_datetime64_any_dtype(converted):
            raise ColumnError(f"column {source!r} (role {role!r}) mixes dates with and without a time zone, or with different zones")
        bad = converted.isna() & present
        if bad.any():
            raise ColumnError(
                f"column {source!r} (role {role!r}) has values that are not dates, at rows {_example_rows(bad)}"
            )
    zone = getattr(converted.dt, "tz", None) is not None
    if zone:
        converted = converted.dt.tz_localize(None)
    return converted, zone


def copied_rows_check(table: pd.DataFrame, used: int):
    """A failed check if rows are exact copies of each other, which usually means a join has duplicated the extract.

    Only looked for when the table has columns beyond the ones the tool uses
    (an identifier, say): two patients can share the same dates, but not every
    column. Returns None when there is nothing to report.
    """
    from hospitools.results import Check

    if table.shape[1] <= used:
        return None
    try:
        copies = int(table.duplicated().sum())
    except TypeError:  # a column of lists or dictionaries cannot be compared
        return None
    if copies == 0:
        return None
    return Check(
        "no row is an exact copy of another",
        False,
        f"{copies} rows are identical to an earlier row in every column, and each is counted. "
        "If a join has duplicated the extract, remove them with table.drop_duplicates()",
    )


def _out_of_arrow(values: pd.Series) -> pd.Series:
    """Dates and text held in pyarrow form, as ordinary pandas dates and text.

    Some versions of pandas do not recognise a pyarrow timestamp as a date, so
    it is converted here instead of being left to chance.
    """
    kind = getattr(values.dtype, "pyarrow_dtype", None)
    if kind is None:
        return values
    import pyarrow as pa

    if pa.types.is_timestamp(kind):
        return values.astype(pd.DatetimeTZDtype("ns", kind.tz) if kind.tz else "datetime64[ns]")
    if pa.types.is_date(kind):
        return values.astype("datetime64[ns]")
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return values.astype(object).where(values.notna(), None)
    return values


def as_moment(value, name: str) -> pd.Timestamp:
    """Read an argument such as ``period_start`` as a moment in time, on the same footing as the data's dates."""
    try:
        moment = pd.Timestamp(value)
    except (ValueError, TypeError) as err:
        raise ValueError(f"{name} must be a date or time, such as '2026-04-01'; got {value!r}") from err
    if pd.isna(moment):
        raise ValueError(f"{name} must be a date or time, such as '2026-04-01'; got {value!r}")
    return moment.tz_localize(None) if moment.tzinfo is not None else moment


def whole_number(value, name: str, minimum: int = 0) -> int:
    """Read an argument that has to be a whole number (30 and 30.0 are fine; 30.5, None and "30" are not)."""
    is_number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not is_number or not np.isfinite(value) or value != int(value):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {int(value)}")
    return int(value)


def finite_numbers(values: pd.Series, name: str) -> pd.Series:
    """Read a column as numbers, refusing dates, text that is not a number, and infinities. Empty stays empty."""
    if pd.api.types.is_datetime64_any_dtype(values) or pd.api.types.is_timedelta64_dtype(values):
        raise ColumnError(f"column {name!r} holds dates or durations, not numbers")
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    not_numbers = numbers.isna() & values.notna()
    if not_numbers.any():
        raise ColumnError(f"column {name!r} has values that are not numbers, at rows {_example_rows(not_numbers)}")
    endless = np.isinf(numbers)
    if endless.any():
        raise ColumnError(f"column {name!r} has infinite values, at rows {_example_rows(endless)}")
    return numbers


_YES = {"y", "yes", "true", "t", "1"}
_NO = {"n", "no", "false", "f", "0"}
MISSING_GROUP = "(missing)"


def as_flags(values: pd.Series, name: str) -> tuple[pd.Series, int]:
    """Read a yes/no column as true/false, and count how many values were empty.

    Accepts real booleans, 1 and 0, and the words Y/N, yes/no, true/false in
    any case. An empty value (missing, blank or only spaces) counts as no.
    Anything else is an error, because guessing would silently flag the wrong
    patients.
    """
    empty = values.isna()
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool), int(empty.sum())
    if pd.api.types.is_numeric_dtype(values):
        odd = ~values.isin([0, 1]) & ~empty
        if odd.any():
            raise ColumnError(f"column {name!r} should be yes/no but has other numbers, such as {values[odd].iloc[0]!r}")
        return (values == 1).fillna(False).astype(bool), int(empty.sum())
    words = values.astype("string").str.strip().str.lower()
    empty = empty | (words == "")  # a blank cell in a spreadsheet is empty too, not an unknown word
    odd = ~words.isin(_YES | _NO) & ~empty
    if odd.any():
        raise ColumnError(
            f"column {name!r} should be yes/no but has values such as {sorted(set(values[odd].astype(str)))[:3]}. "
            "Use true/false, 1/0, Y/N or yes/no"
        )
    return words.isin(_YES).fillna(False).astype(bool), int(empty.sum())


def label_groups(values: pd.Series) -> tuple[pd.Series, int]:
    """Group labels as text, with empty ones kept under ``"(missing)"`` so that no row is silently dropped."""
    empty = values.isna() | (values.astype("string").str.strip() == "")
    return values.astype("string").where(~empty, MISSING_GROUP).astype(str), int(empty.sum())


def refuse_group_called_all(labels, column: str) -> None:
    """Refuse a group whose name is the one a result gives to all groups together.

    A tool that reports each group and the whole in one table calls the whole
    ``"all"``. A group of that name could not be told from it.
    """
    if (pd.Series(labels).astype(str) == "all").any():
        raise ColumnError(
            f"{column!r} has a group called 'all', which is the name the result gives to every group together, so the two "
            "could not be told apart. Rename that group, for example to 'all wards'"
        )


def check_interval(table: pd.DataFrame, start: str, end: str, allow_open: bool = True) -> None:
    """Check that ``end`` is never before ``start``.

    A missing ``end`` means the interval is still open (a patient still in
    hospital, a pathway still waiting). Set ``allow_open=False`` to forbid that.
    A missing ``start`` is always an error.
    """
    for name in (start, end):
        if name not in table.columns:
            raise ColumnError(f"no column {name!r} in the table")

    no_start = table[start].isna()
    if no_start.any():
        raise ColumnError(f"{start!r} is missing at rows {_example_rows(no_start)}")

    open_rows = table[end].isna()
    if open_rows.any() and not allow_open:
        raise ColumnError(f"{end!r} is missing at rows {_example_rows(open_rows)}")

    backwards = (table[end] < table[start]) & ~open_rows
    if backwards.any():
        raise ColumnError(f"{end!r} is before {start!r} at rows {_example_rows(backwards)}")


def length_of_stay(table: pd.DataFrame, start: str, end: str, unit: str = "days") -> pd.Series:
    """Length of each interval, in ``unit`` ("days" or "hours"). Open intervals give NaN.

    Dates held as text are read first, by the same rules the tools use.
    """
    seconds = {"days": 86400.0, "hours": 3600.0}
    if unit not in seconds:
        raise ValueError(f"unit must be 'days' or 'hours', got {unit!r}")
    data = resolve_columns(table, ["start", "end"], {"start": start, "end": end}, datetimes=["start", "end"])
    check_interval(data, "start", "end")
    return (data["end"] - data["start"]).dt.total_seconds() / seconds[unit]


def is_share(table: pd.DataFrame, value: str | None, how: str) -> bool:
    """Whether a series is the average of a yes-or-no column, and so can never be below 0 or above 1.

    That is known for certain only when every value is True or False, or 0 or 1. A percentage held as a number out
    of a hundred is not recognised: nothing in the numbers says that 90 is a percentage and not a count.
    """
    if how != "mean" or not value or value not in table.columns:
        return False
    column = table[value].dropna()
    return bool(len(column)) and (pd.api.types.is_bool_dtype(column) or bool(column.isin([0, 1]).all()))
