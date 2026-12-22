"""Map a user's own column names onto the roles a tool needs, and check them.

A *role* is what a tool needs a column for ("admitted", "discharged", "group").
The user supplies a mapping from role to the name of their own column.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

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

    for role in datetimes:
        if role not in out.columns:
            raise ColumnError(f"datetimes= names {role!r}, which is not one of the roles {roles}")
        converted = pd.to_datetime(out[role], errors="coerce")
        bad = converted.isna() & out[role].notna()
        if bad.any():
            raise ColumnError(
                f"column {sources[role]!r} (role {role!r}) has values that are not dates, at rows {_example_rows(bad)}"
            )
        out[role] = converted

    return out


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
    """Length of each interval, in ``unit`` ("days" or "hours"). Open intervals give NaN."""
    seconds = {"days": 86400.0, "hours": 3600.0}
    if unit not in seconds:
        raise ValueError(f"unit must be 'days' or 'hours', got {unit!r}")
    check_interval(table, start, end)
    return (table[end] - table[start]).dt.total_seconds() / seconds[unit]
