"""Bank holidays, worked out by rule so that no download is needed.

England and Wales only for now. Dates up to 2028 match the published GOV.UK
list. Later years follow the standing rules, so a one-off holiday announced in
future (a coronation, a jubilee) will be missing until this file is updated:
pass your own dates to a tool if that matters.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

# one-off changes to the standing rules: year -> dates to remove and dates to add
_MOVED = {
    2002: ({"spring"}, {dt.date(2002, 6, 3): "Golden Jubilee", dt.date(2002, 6, 4): "Spring bank holiday"}),
    2012: ({"spring"}, {dt.date(2012, 6, 4): "Spring bank holiday", dt.date(2012, 6, 5): "Diamond Jubilee"}),
    2020: ({"early may"}, {dt.date(2020, 5, 8): "Early May bank holiday (VE day)"}),
    2022: ({"spring"}, {dt.date(2022, 6, 2): "Spring bank holiday", dt.date(2022, 6, 3): "Platinum Jubilee"}),
}
_EXTRA = {
    dt.date(2011, 4, 29): "Royal wedding",
    dt.date(2022, 9, 19): "State funeral of Queen Elizabeth II",
    dt.date(2023, 5, 8): "Coronation of King Charles III",
}


def _easter_sunday(year: int) -> dt.date:
    """Easter Sunday in the Gregorian calendar (the anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * el) // 433
    month = (h + el - 7 * m + 90) // 25
    day = (h + el - 7 * m + 33 * month + 19) % 32
    return dt.date(year, month, day)


def _first_monday(year: int, month: int) -> dt.date:
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(-first.weekday()) % 7)


def _last_monday(year: int, month: int) -> dt.date:
    last = dt.date(year, month, 31)
    return last - dt.timedelta(days=last.weekday())


def bank_holidays(first_year: int, last_year: int) -> pd.DataFrame:
    """Bank holidays in England and Wales, one row each, with columns ``date`` and ``name``.

    Where a holiday falls on a weekend the row is the substitute weekday, as in
    the official list.

    Examples
    --------
    >>> from hospitools.calendars import bank_holidays
    >>> bank_holidays(2027, 2027)["date"].dt.strftime("%d %b").tolist()
    ['01 Jan', '26 Mar', '29 Mar', '03 May', '31 May', '30 Aug', '27 Dec', '28 Dec']
    """
    if first_year < 2000:
        raise ValueError("bank holidays are only worked out from the year 2000 onwards")
    rows: dict[dt.date, str] = {}
    for year in range(first_year, last_year + 1):
        removed, added = _MOVED.get(year, (set(), {}))
        new_year = dt.date(year, 1, 1)
        shift = {5: 2, 6: 1}.get(new_year.weekday(), 0)
        rows[new_year + dt.timedelta(days=shift)] = "New Year's Day" + (" (substitute day)" if shift else "")
        easter = _easter_sunday(year)
        rows[easter - dt.timedelta(days=2)] = "Good Friday"
        rows[easter + dt.timedelta(days=1)] = "Easter Monday"
        if "early may" not in removed:
            rows[_first_monday(year, 5)] = "Early May bank holiday"
        if "spring" not in removed:
            rows[_last_monday(year, 5)] = "Spring bank holiday"
        rows[_last_monday(year, 8)] = "Summer bank holiday"
        weekday = dt.date(year, 12, 25).weekday()
        if weekday <= 3:  # Monday to Thursday: both on their own dates
            christmas, boxing = (25, "Christmas Day"), (26, "Boxing Day")
        elif weekday == 4:  # Friday: Boxing Day is a Saturday
            christmas, boxing = (25, "Christmas Day"), (28, "Boxing Day (substitute day)")
        elif weekday == 5:  # Saturday: both move
            christmas, boxing = (27, "Christmas Day (substitute day)"), (28, "Boxing Day (substitute day)")
        else:  # Sunday: Boxing Day is the Monday, Christmas Day moves to the Tuesday
            christmas, boxing = (27, "Christmas Day (substitute day)"), (26, "Boxing Day")
        rows[dt.date(year, 12, christmas[0])] = christmas[1]
        rows[dt.date(year, 12, boxing[0])] = boxing[1]
        rows.update(added)
    rows.update({day: name for day, name in _EXTRA.items() if first_year <= day.year <= last_year})
    days = sorted(rows)
    return pd.DataFrame({"date": pd.to_datetime(days), "name": [rows[d] for d in days]})


def holiday_groups(first_year: int, last_year: int) -> dict[str, pd.DatetimeIndex]:
    """Holidays split into the two kinds that behave differently in a hospital.

    ``"Christmas Day"`` is every 25 December, whatever day it falls on.
    ``"bank holiday"`` is every other bank holiday, including substitute days.
    """
    christmas = pd.DatetimeIndex([pd.Timestamp(year, 12, 25) for year in range(first_year, last_year + 1)])
    others = pd.DatetimeIndex(bank_holidays(first_year, last_year)["date"]).difference(christmas)
    return {"bank holiday": others, "Christmas Day": christmas}
