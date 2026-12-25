"""The reviewer's two cases against 0.5.2, as given, and two more beside them (0.5.3).

ED regression tests for hospitools 0.5.2. Run with python -m pytest -q test_hospitools_052.py.

All data are synthetic. The hourly volume is fixed, so only the stream mix
can push a whole-week resample over capacity.
"""
import numpy as np
import pandas as pd

import hospitools as ht


def _department(**kwargs):
    rng = np.random.default_rng(32)
    start = pd.Timestamp("2025-01-06")
    hour = np.arange(28 * 24).repeat(8)
    arrived = start + pd.to_timedelta(hour + rng.random(len(hour)), unit="h")
    # In weeks 1 and 2 stream B accounts for 2 of 8 arrivals each hour.
    # In weeks 3 and 4 it accounts for 6 of 8.
    b_per_hour = np.where(hour < 14 * 24, 2, 6)
    data = pd.DataFrame({
        "arrived": arrived,
        "departed": arrived + pd.to_timedelta(rng.lognormal(0.7, 0.52, len(hour)), unit="h"),
        "stream": np.where(np.arange(len(hour)) % 8 < b_per_hour, "B", "A"),
    })
    return ht.ed(data, group="stream", staff=4, weeks=8, seed=0, refits=100,
                 period_start=start, period_end=start + pd.Timedelta(days=28), **kwargs)


def test_growth_uses_the_stream_mix_in_each_refit():
    # With 40% more B arrivals, work rises from 231.36 minutes/hour at
    # the original 50% mix to 241 minutes/hour at 62.5% B. Capacity is 240.
    # Three or four B-heavy weeks occur with probability 5/16 per resample.
    result = _department(minutes=24.1, scenarios=[ht.Scenario("more B", admissions=1.4, groups="B")])
    row = result.details["compared"].set_index("scenario").loc["more B"]
    lost = row["refits where the queue never settles"]
    assert result.settings["refits_usable"] == 100
    # Leave room for changes in the random number stream. The original seed loses 32.
    assert 5 < lost < 90, row.to_dict()
    assert row["refits its range comes from"] == 100 - lost
    assert not result.ok


def test_baseline_uses_the_stream_mix_in_each_refit():
    # With different consultation times, even the baseline needs 245
    # clinician minutes/hour at 62.5% B, compared with 212 at 50% B.
    result = _department(minutes={"A": 10, "B": 43})
    assert 10 < result.settings["refits_usable"] < 95, result.settings


# ---- beside the reviewer's cases ---------------------------------------------------------------------


def test_the_middle_row_of_the_sensitivity_table_is_the_main_answer():
    d = ht.synthetic.make_ed(seed=1, days=56, scale=0.5)
    scenarios = [ht.Scenario("one more", staff=1), ht.Scenario("evening", staff=[0] * 16 + [1] * 8)]
    for settings, name, by in (
        (dict(staff=d.staff, minutes=36), "if the minutes were different", "minutes multiplied by"),
        (dict(seen="seen", staff=d.staff), "if the headcount were different", "clinicians multiplied by"),
    ):
        made = ht.ed(d.attendances, weeks=9, refits=0, scenarios=scenarios, **settings)
        middle = made.details[name].query(f"`{by}` == 1.0").set_index("scenario")
        main = made.details["compared"].set_index("scenario")
        for column in ("change in mean wait (minutes)", "change in share leaving within 4 hours"):
            assert middle[column].to_dict() == main.loc[["one more", "evening"], column].to_dict()


def test_a_department_with_the_same_mix_every_week_loses_no_copies():
    """The other side of the reviewer's case: the same volumes, with stream B a steady half of them."""
    rng = np.random.default_rng(32)
    start = pd.Timestamp("2025-01-06")
    hour = np.arange(28 * 24).repeat(8)
    arrived = start + pd.to_timedelta(hour + rng.random(len(hour)), unit="h")
    data = pd.DataFrame({
        "arrived": arrived,
        "departed": arrived + pd.to_timedelta(rng.lognormal(0.7, 0.52, len(hour)), unit="h"),
        "stream": np.where(np.arange(len(hour)) % 8 < 4, "B", "A"),
    })
    made = ht.ed(data, group="stream", staff=4, weeks=8, seed=0, refits=40, minutes=24.1,
                 period_start=start, period_end=start + pd.Timedelta(days=28),
                 scenarios=[ht.Scenario("more B", admissions=1.4, groups="B")])
    row = made.details["compared"].set_index("scenario").loc["more B"]
    assert made.settings["refits_usable"] == 40 and row["refits where the queue never settles"] == 0
