"""Synthetic regression cases for hospitools 0.6.0.

Run with python -m pytest -q test_hospitools_060.py
"""
import numpy as np
import pandas as pd
import pytest

import hospitools as ht


def _weekly():
    return pd.DataFrame({
        "week": pd.date_range("2023-01-02", periods=156, freq="7D"),
        "n": np.random.default_rng(0).poisson(400, 156),
    })


def _trajectory(t, target, window):
    end = t.week.max() + pd.Timedelta(weeks=1)
    return ht.trajectory(t, when="week", value="n", direction="at most",
                         target=target, window=window, period_end=end,
                         by=end + pd.Timedelta(weeks=9))


def test_course_needed_reaches_the_target_over_the_judgement_window():
    # The four-week target is judged on a mean, not on the last week alone.
    r = _trajectory(_weekly(), target=300, window=4)
    ahead = r.to_frame().query("kind == 'forecast'")
    assert ahead.needed.tail(4).mean() == pytest.approx(300)
    start = r.headline["recent level (last 4 weeks)"]
    slope = r.headline["change needed per week"]
    assert np.mean(start + np.arange(7, 11) * slope) == pytest.approx(300, abs=0.0001)


def test_at_most_includes_equality_when_forecast_error_is_zero():
    t = _weekly().assign(n=400)
    r = _trajectory(t, target=400, window=1)
    assert r.headline["forecast for the target period"] == 400
    assert r.headline["chance of meeting the target"] == 1.0


def test_impact_cannot_separate_a_driver_identical_to_the_step():
    t = _weekly()
    after = (t.index >= 130).astype(int)
    t["n"] += 50 * after
    # A simultaneous policy with exactly the same start date has no
    # independent variation. Its coding must not decide the effect size.
    for scale in (1, 10):
        drivers = pd.DataFrame({"week": t.week, "policy": scale * after})
        try:
            r = ht.impact(t, when="week", value="n", change=t.week.iloc[130],
                          period_end=t.week.max() + pd.Timedelta(weeks=1), drivers=drivers)
        except (ht.ColumnError, ValueError) as err:
            assert any(word in str(err).lower() for word in
                       ("step", "separate", "change", "driver", "confound", "identif"))
            continue
        assert not r.ok, r.headline


def test_data_quality_accepts_a_boolean_indicator():
    t = _weekly().assign(flag=np.arange(156) % 2 == 0)
    binary = ht.data_quality(t.assign(flag=t.flag.astype(int)), start="week", value="flag")
    boolean = ht.data_quality(t, start="week", value="flag")
    assert boolean.ok == binary.ok
    assert boolean.headline["rows"] == len(t)


@pytest.mark.parametrize("missing", [0, 9])
def test_data_quality_sees_an_absent_week_at_either_end(missing):
    start = pd.Timestamp("2025-01-06")
    dates = pd.date_range(start + pd.Timedelta(minutes=17), periods=420, freq="4h")
    # Each of ten whole weeks has 42 arrivals, except for the missing week.
    t = pd.DataFrame({"arrived": dates}).drop(index=range(42 * missing, 42 * (missing + 1)))
    r = ht.data_quality(t, start="arrived", period_start=start,
                        period_end=start + pd.Timedelta(weeks=10))
    assert not r.ok, r.headline
    weeks = r.details["rows by week"].set_index("week")
    empty = start + pd.Timedelta(weeks=missing)
    assert weeks.loc[empty, "rows"] == 0
    assert weeks.loc[empty, "looks incomplete"]


# ---- the same faults, looked for in the places next to where they were found --------------------


def _step_table():
    t = _weekly()
    t["n"] += 50 * (t.index >= 130)
    return t, t.week.max() + pd.Timedelta(weeks=1)


def _impact(t, end, driver=None):
    drivers = None if driver is None else pd.DataFrame({"week": t.week, "x": driver})
    return ht.impact(t, when="week", value="n", change=t.week.iloc[130], period_end=end, drivers=drivers)


def test_the_refusal_names_the_date_and_says_what_can_still_be_had():
    t, end = _step_table()
    with pytest.raises(ht.ColumnError, match="cannot be told apart from a driver.*2025-06-30.*the two together"):
        _impact(t, end, (t.index >= 130).astype(int))


@pytest.mark.parametrize("scale", [0.01, 1000.0])
def test_the_units_a_driver_is_recorded_in_never_change_the_answer(scale):
    t, end = _step_table()
    wobble = np.cumsum(np.random.default_rng(1).normal(0, 1, len(t)))
    one, other = _impact(t, end, wobble), _impact(t, end, scale * wobble)
    assert one.headline["difference per week"] == pytest.approx(other.headline["difference per week"], abs=0.01)
    assert one.headline["difference range"] == other.headline["difference range"]
    assert one.ok and other.ok


def test_a_driver_that_moves_a_week_after_the_change_fails_a_check():
    # Not identical to the step, so an answer can be worked out, but only one week tells the two apart.
    t, end = _step_table()
    alone, crowded = _impact(t, end), _impact(t, end, (t.index >= 131).astype(int))
    width = lambda r: float(np.diff(r.details["difference"].iloc[0][["lower", "upper"]])[0])  # noqa: E731
    assert width(crowded) > 2.5 * width(alone)
    check = next(c for c in crowded.checks if c.name == "the change can be told apart from the drivers")
    assert not check.passed and "can barely say which of the two did what" in check.detail
    assert not crowded.ok and alone.ok
    assert all(c.name != "the change can be told apart from the drivers" for c in alone.checks)


def test_a_series_with_nothing_left_over_is_refused_not_given_an_empty_range():
    t = _weekly().assign(n=400)
    with pytest.raises(ht.ColumnError, match="follows its pattern exactly"):
        ht.impact(t, when="week", value="n", change=t.week.iloc[130], period_end=t.week.max() + pd.Timedelta(weeks=1))


@pytest.mark.parametrize("direction, target, chance", [("at least", 400, 1.0), ("at least", 401, 0.0), ("at most", 400, 1.0), ("at most", 399, 0.0)])
def test_with_no_forecast_error_the_target_is_met_exactly_when_it_is_reached(direction, target, chance):
    t = _weekly().assign(n=400)
    end = t.week.max() + pd.Timedelta(weeks=1)
    r = ht.trajectory(t, when="week", value="n", direction=direction, target=target, period_end=end, by=end + pd.Timedelta(weeks=9))
    assert r.headline["chance of meeting the target"] == chance
    assert r.headline["forecast first meets the target"].startswith("not by") == (chance == 0.0)


@pytest.mark.parametrize("window, freq", [(1, "W"), (4, "W"), (10, "W"), (7, "D")])
@pytest.mark.parametrize("direction", ["at least", "at most"])
def test_following_the_course_needed_always_meets_the_target(window, freq, direction):
    t = _weekly()
    days = pd.DataFrame({"week": pd.date_range("2024-01-01", periods=400, freq="D"), "n": np.random.default_rng(2).poisson(60, 400)})
    table, step = (t, pd.Timedelta(weeks=1)) if freq == "W" else (days, pd.Timedelta(days=1))
    end = table.week.max() + step
    r = ht.trajectory(table, when="week", value="n", freq=freq, direction=direction, target=77.0, window=window,
                      period_end=end, by=end + 9 * step)
    ahead = r.to_frame().query("kind == 'forecast'")
    assert ahead.needed.tail(window).mean() == pytest.approx(77.0)
    steps = np.diff(np.r_[r.to_frame().query("kind == 'observed'").needed.iloc[-1], ahead.needed])
    # For a nonnegative series, the course can run out of patients.
    recent = r.to_frame().query("kind == 'observed'").needed.iloc[-1]
    expected = np.maximum(0, recent + steps[0] * np.arange(1, len(ahead) + 1))
    assert np.allclose(ahead.needed, expected)
    assert r.headline[f"change needed per {'week' if freq == 'W' else 'day'}"] == pytest.approx(steps[0], abs=1e-5)
    assert any("average over the target period equals the target" in line for line in r.assumptions)


def test_the_presentation_example_needs_a_little_more_each_week_than_0_6_0_said():
    hospital = ht.synthetic.make_hospital(seed=1, days=730, start="2025-04-01")
    seen = hospital.ed_attendances.assign(in_time=lambda x: ((x["departed"] - x["arrived"]).dt.total_seconds() <= 4 * 3600).astype(int))
    r = ht.trajectory(seen, when="arrived", value="in_time", how="mean", window=4, target=0.57, by="2027-06-13",
                      direction="at least", period_end=hospital.end)
    assert r.headline["chance of meeting the target"] == 0.04  # unchanged
    assert r.headline["change needed per week"] == pytest.approx(0.00119, abs=1e-5)  # it was 0.00103
    ahead = r.to_frame().query("kind == 'forecast'")
    assert ahead.needed.iloc[-1] == pytest.approx(0.5718, abs=1e-4) and ahead.needed.tail(4).mean() == pytest.approx(0.57)


@pytest.mark.parametrize("missing", [[0], [9], [0, 9], [0, 1]])
def test_absent_weeks_at_the_ends_are_seen_only_when_the_period_is_given(missing):
    start = pd.Timestamp("2025-01-06")
    dates = pd.date_range(start + pd.Timedelta(minutes=17), periods=420, freq="4h")
    gone = [i for week in missing for i in range(42 * week, 42 * (week + 1))]
    t = pd.DataFrame({"arrived": dates}).drop(index=gone)
    told = ht.data_quality(t, start="arrived", period_start=start, period_end=start + pd.Timedelta(weeks=10))
    weeks = told.details["rows by week"]
    assert len(weeks) == 10 and list(np.flatnonzero(weeks["looks incomplete"])) == missing
    assert not told.ok
    # with no period, the table cannot show that it should have begun earlier or run on later
    assert ht.data_quality(t, start="arrived").ok


def test_a_period_that_ends_inside_a_week_does_not_call_that_week_thin():
    start = pd.Timestamp("2025-01-06")
    t = pd.DataFrame({"arrived": pd.date_range(start + pd.Timedelta(minutes=17), periods=420, freq="4h")})
    cut = start + pd.Timedelta(weeks=9, days=2)
    r = ht.data_quality(t[t.arrived < cut], start="arrived", period_start=start, period_end=cut)
    assert r.ok and len(r.details["rows by week"]) == 9


@pytest.mark.parametrize("flag", [np.arange(156) % 2 == 0, pd.array([True, False, None] * 52, dtype="boolean"), np.ones(156, dtype=bool)])
def test_yes_and_no_columns_of_every_kind_are_read_as_ones_and_noughts(flag):
    t = _weekly().assign(flag=flag)
    r = ht.data_quality(t, start="week", value="flag")
    names = {c.name: c.passed for c in r.checks}
    assert names["every value in 'flag' is a number"]
    assert names["no value in 'flag' is missing"] == (not pd.isna(t.flag).any())


def test_a_short_weekly_series_whose_only_term_is_the_step_still_runs():
    # Under a year by week: no season and no trend, so the step stands alone in the model. NumPy 1.24 could not
    # take the rank of the empty table of other terms.
    t = _weekly().head(40)
    r = ht.impact(t, when="week", value="n", change=t.week.iloc[30], period_end=t.week.max() + pd.Timedelta(weeks=1))
    assert abs(r.headline["difference per week"]) < 30
    flat = t.assign(n=400)
    with pytest.raises(ht.ColumnError, match="follows its pattern exactly|cannot be told apart"):
        ht.impact(flat, when="week", value="n", change=t.week.iloc[30], period_end=t.week.max() + pd.Timedelta(weeks=1))
