"""Independent synthetic checks for hospitools 0.6.1.

Run with python -m pytest -q test_hospitools_061.py
"""
import numpy as np
import pandas as pd
import pytest

import hospitools as ht


WEEKS = pd.date_range("2023-01-02", periods=156, freq="7D")
END = WEEKS[-1] + pd.Timedelta(weeks=1)


def _impact(y, driver=None):
    drivers = None if driver is None else pd.DataFrame({"week": WEEKS, "x": driver})
    return ht.impact(pd.DataFrame({"week": WEEKS, "n": y}), when="week", value="n",
                     change=WEEKS[130], period_end=END, drivers=drivers)


def test_an_independent_drivers_units_do_not_decide_significance():
    # An ordinary noisy comparator, unrelated to the outcome or intervention.
    y = np.random.default_rng(8).poisson(400, len(WEEKS))
    x = 100 + np.random.default_rng(9).normal(0, 1, len(WEEKS)) * 10
    small = _impact(y, x)
    large = _impact(y, x * 1_000_000)
    cols = ["difference", "lower", "upper"]
    assert small.ok and large.ok
    np.testing.assert_allclose(small.details["difference"].iloc[0][cols].to_numpy(float),
                               large.details["difference"].iloc[0][cols].to_numpy(float),
                               rtol=1e-6, atol=1e-6)
    key = "range excludes no difference"
    assert small.headline[key] == large.headline[key]


def test_an_exact_linear_plan_is_recognised_as_exact():
    # Over three years the fitted trend can reproduce every observation.
    with pytest.raises(ht.ColumnError, match="exact|variation|residual"):
        _impact(400 + np.arange(len(WEEKS)))


@pytest.mark.parametrize("target", [0, 5])
def test_a_four_week_backlog_target_cannot_use_negative_patients(target):
    t = pd.DataFrame({"week": WEEKS, "waiting": 400})
    r = ht.trajectory(t, when="week", value="waiting", how="last",
                      target=target, direction="at most", window=4, period_end=END,
                      by=END + pd.Timedelta(weeks=9, days=6))
    path = r.to_frame().query("kind == 'forecast'").needed
    assert path.min() >= -1e-10, path.tolist()
    assert path.tail(4).mean() == pytest.approx(target, abs=1e-9)
    if target == 0:
        assert path.iloc[6] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("gap", [3, 5])
def test_whole_missing_weeks_do_not_become_the_new_normal(gap):
    start = pd.Timestamp("2025-01-06")
    arrivals = pd.date_range(start + pd.Timedelta(minutes=17), periods=52 * 42, freq="4h")
    t = pd.DataFrame({"arrival": arrivals[:-gap * 42]})
    r = ht.data_quality(t, start="arrival", period_start=start,
                        period_end=start + pd.Timedelta(weeks=52))
    assert not r.ok
    weeks = r.details["rows by week"]
    assert len(weeks) == 52
    assert weeks["looks incomplete"].tolist() == [False] * (52 - gap) + [True] * gap


# ---- the same faults, looked for in the places next to where they were found --------------------

from hospitools.trajectory import _course  # noqa: E402


@pytest.mark.parametrize("scale, offset", [(1e-6, 0.0), (1e6, 0.0), (1.0, 1e9), (1e6, 1e9), (1e-9, 5.0)])
def test_neither_the_units_nor_the_zero_point_of_a_driver_change_anything(scale, offset):
    y = np.random.default_rng(8).poisson(400, len(WEEKS))
    x = np.cumsum(np.random.default_rng(9).normal(0, 1, len(WEEKS)))
    cols = ["difference", "lower", "upper"]
    one = _impact(y, x).details["difference"].iloc[0][cols].to_numpy(float)
    other = _impact(y, offset + scale * x).details["difference"].iloc[0][cols].to_numpy(float)
    np.testing.assert_allclose(one, other, rtol=1e-5, atol=1e-5)


def test_two_drivers_on_wildly_different_scales_are_no_different_from_two_on_the_same():
    y = np.random.default_rng(8).poisson(400, len(WEEKS))
    a, b = (np.random.default_rng(seed).normal(0, 1, len(WEEKS)) for seed in (1, 2))

    def run(first, second):
        drivers = pd.DataFrame({"week": WEEKS, "a": first, "b": second})
        r = ht.impact(pd.DataFrame({"week": WEEKS, "n": y}), when="week", value="n", change=WEEKS[130], period_end=END, drivers=drivers)
        return r.details["difference"].iloc[0][["difference", "lower", "upper"]].to_numpy(float)

    np.testing.assert_allclose(run(a, b), run(1e8 * a, 1e-8 * b), rtol=1e-5, atol=1e-5)


def test_a_driver_that_has_nothing_to_do_with_it_barely_moves_the_answer():
    y = np.random.default_rng(8).poisson(400, len(WEEKS))
    x = 100 + np.random.default_rng(9).normal(0, 1, len(WEEKS)) * 10
    alone, beside = (r.details["difference"].iloc[0] for r in (_impact(y), _impact(y, x * 1_000_000)))
    assert beside["difference"] == pytest.approx(alone["difference"], abs=3)
    assert beside["upper"] - beside["lower"] == pytest.approx(alone["upper"] - alone["lower"], rel=0.1)
    assert beside["lower"] < 0 < beside["upper"]  # nothing changed, and that is what is reported


def test_forecast_and_trajectory_do_not_depend_on_a_drivers_units_either():
    table = pd.DataFrame({"week": WEEKS, "n": np.random.default_rng(8).poisson(400, len(WEEKS))})
    ahead = pd.date_range(WEEKS[0], periods=len(WEEKS) + 12, freq="7D")
    x = 100 + np.random.default_rng(9).normal(0, 1, len(ahead)) * 10
    seen = []
    for scale in (1.0, 1e6, 1e-6):
        drivers = pd.DataFrame({"week": ahead, "x": x * scale})
        f = ht.forecast(table, when="week", value="n", freq="W", horizon=8, period_end=END, drivers=drivers, methods=["regression"])
        t = ht.trajectory(table, when="week", value="n", target=410, by=END + pd.Timedelta(weeks=8), direction="at most",
                          period_end=END, drivers=drivers, methods=["regression"])
        seen.append(np.r_[f.to_frame().query("kind == 'forecast'")[["value", "lower", "upper"]].to_numpy().ravel(),
                          t.headline["forecast for the target period"], t.headline["chance of meeting the target"]])
    np.testing.assert_allclose(seen[0], seen[1], rtol=1e-6)
    np.testing.assert_allclose(seen[0], seen[2], rtol=1e-6)


@pytest.mark.parametrize("y", [400.0 + np.arange(156), 400.0 + 50 * (np.arange(156) >= 130), 250.0 - 0.5 * np.arange(156)])
def test_a_series_with_no_scatter_at_all_is_refused_whatever_its_shape(y):
    with pytest.raises(ht.ColumnError, match="follows its pattern exactly"):
        _impact(y)


def test_a_plan_with_a_little_real_scatter_is_not_mistaken_for_an_exact_one():
    y = 400 + np.arange(len(WEEKS)) + np.random.default_rng(0).normal(0, 0.5, len(WEEKS))
    r = _impact(y)
    assert abs(r.headline["difference per week"]) < 1 and not r.headline["range excludes no difference"]


def _path(target, window, direction="at most", level=400.0, weeks_ahead=10, **more):
    table = pd.DataFrame({"week": WEEKS, "v": level}) if "table" not in more else more.pop("table")
    r = ht.trajectory(table, when="week", value="v", target=target, direction=direction, window=window, period_end=END,
                      by=END + pd.Timedelta(weeks=weeks_ahead - 1, days=6), **{"how": "last", **more})
    return r, r.to_frame().query("kind == 'forecast'")["needed"].to_numpy()


@pytest.mark.parametrize("window", [1, 2, 4, 9, 10])
@pytest.mark.parametrize("target", [0, 1, 5, 150, 399])
def test_a_list_is_never_planned_below_nothing_and_the_average_is_still_the_target(target, window):
    r, path = _path(target, window)
    assert len(path) == 10 and path.min() >= 0
    assert path[-window:].mean() == pytest.approx(target, abs=1e-9)
    assert (np.diff(np.r_[400.0, path]) <= 1e-12).all()  # it only ever falls
    falling = np.diff(np.r_[400.0, path])[path > 0]  # empty when the list has to be cleared in the first week
    assert np.allclose(falling, r.headline["change needed per week"], atol=1e-4)  # the same amount every week until it stops
    stops = any("stopping at 0 because the series cannot go past it" in line for line in r.assumptions)
    assert stops == bool((path == 0).any() and window > 1)


def test_a_course_that_never_reaches_nothing_is_the_one_0_6_1_gave():
    r, path = _path(300, 4)
    assert np.allclose(np.diff(np.r_[400.0, path]), -100 / 8.5) and path[-1] == pytest.approx(400 - 1000 / 8.5)
    assert not any("stopping at" in line for line in r.assumptions)


@pytest.mark.parametrize("target", [0.97, 0.99, 1.0])
def test_a_share_is_never_planned_above_all_of_them(target):
    rng = np.random.default_rng(1)
    rows = pd.DataFrame({"week": np.repeat(WEEKS, 50), "v": rng.random(50 * len(WEEKS)) < 0.9})
    for table in (rows, rows.assign(v=rows["v"].astype(int))):  # as True and False, and as ones and noughts
        r, path = _path(target, 4, direction="at least", table=table, how="mean")
        assert path.max() <= 1 + 1e-12 and path[-4:].mean() == pytest.approx(target, abs=1e-9)
        assert (np.diff(path) >= -1e-12).all()
        assert any("stopping at 1 because the series cannot go past it" in line for line in r.assumptions) == (target > 0.975)


def test_a_percentage_recorded_out_of_a_hundred_has_no_known_ceiling():
    # 90 could be a percentage or a count: nothing in the numbers says which, so no ceiling is assumed
    table = pd.DataFrame({"week": WEEKS, "v": 90.0 + np.random.default_rng(2).normal(0, 1, len(WEEKS))})
    r, path = _path(100, 4, direction="at least", table=table, how="mean")
    assert path.max() > 100 and path[-4:].mean() == pytest.approx(100)


@pytest.mark.parametrize("recent, target", [(400, 0), (400, 3), (0.9, 1.0), (0.2, 0.0), (50, 50), (10, 400), (0.0, 0.0)])
@pytest.mark.parametrize("horizon, window", [(1, 1), (10, 1), (10, 4), (10, 10), (52, 13)])
def test_the_course_itself_over_a_spread_of_cases(recent, target, horizon, window):
    ceiling = 1.0 if max(recent, target) <= 1 else None
    path, slope, stops_at = _course(float(recent), float(target), horizon, window, 0.0, ceiling)
    assert path[-window:].mean() == pytest.approx(target, abs=1e-9)
    assert path.min() >= -1e-12 and (ceiling is None or path.max() <= ceiling + 1e-12)
    way = np.sign(target - recent)
    assert (way * np.diff(np.r_[recent, path]) >= -1e-12).all()
    assert stops_at in (None, 0.0, 1.0) and np.sign(slope) in (0, way)


@pytest.mark.parametrize("gap", [1, 3, 5, 8])
@pytest.mark.parametrize("where", ["start", "middle", "end"])
def test_a_run_of_missing_weeks_is_seen_wherever_it_falls_in_a_stated_period(gap, where):
    start = pd.Timestamp("2025-01-06")
    arrivals = pd.date_range(start + pd.Timedelta(minutes=17), periods=52 * 42, freq="4h")
    first = {"start": 0, "middle": 20, "end": 52 - gap}[where]
    t = pd.DataFrame({"arrival": np.r_[arrivals[: first * 42], arrivals[(first + gap) * 42 :]]})
    stated = ht.data_quality(t, start="arrival", period_start=start, period_end=start + pd.Timedelta(weeks=52))
    assert list(np.flatnonzero(stated.details["rows by week"]["looks incomplete"])) == list(range(first, first + gap))
    # with no period stated, a gap in the middle is still plain; one at either end is simply not in the table
    unstated = ht.data_quality(t, start="arrival")
    assert unstated.ok == (where != "middle")


def test_weeks_that_are_nearly_empty_inside_a_long_gap_are_marked_too():
    start = pd.Timestamp("2025-01-06")
    arrivals = pd.date_range(start + pd.Timedelta(minutes=17), periods=52 * 42, freq="4h")
    keep = np.ones(len(arrivals), dtype=bool)
    keep[20 * 42 : 26 * 42] = False
    keep[22 * 42 : 22 * 42 + 3] = True  # three stray rows in the third of six missing weeks
    weeks = ht.data_quality(pd.DataFrame({"arrival": arrivals[keep]}), start="arrival").details["rows by week"]
    marked = weeks.loc[weeks["looks incomplete"], "week"]
    assert list(marked) == [start + pd.Timedelta(weeks=w) for w in range(20, 26)]


@pytest.mark.parametrize("seed", [4, 10])
def test_the_build_up_of_long_stays_before_a_period_is_not_a_run_of_thin_weeks(seed):
    hospital = ht.synthetic.make_hospital(seed=seed, days=200, scale=0.3)
    for more in ({}, {"period_end": hospital.end}, {"period_start": hospital.start, "period_end": hospital.end}):
        assert ht.data_quality(hospital.spells, start="admitted", end="discharged", **more).ok
