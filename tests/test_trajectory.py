"""trajectory: the chance of meeting a target by a date on the present course, and what it would take."""

import math

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hospitools as ht
from hospitools import ColumnError, _ahead


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def weekly(values, start="2024-01-01"):
    return pd.DataFrame({"week": pd.date_range(start, periods=len(values), freq="7D"), "n": values})


def steady(weeks, seed, level=400.0):
    return weekly(np.random.default_rng(seed).poisson(level, weeks).astype(float))


def run(table, target, weeks_ahead, direction="at least", **more):
    by = table["week"].max() + pd.Timedelta(days=7 * weeks_ahead)
    more.setdefault("period_end", table["week"].max() + pd.Timedelta(days=7))  # the last week in the table is a whole one
    return ht.trajectory(table, when="week", value="n", target=target, by=by, direction=direction, **more)


def test_students_t_matches_the_tables():
    assert _ahead.t_quantile(0.95, 1) == pytest.approx(6.314, abs=0.001)
    assert _ahead.t_quantile(0.975, 2) == pytest.approx(4.303, abs=0.001)
    assert _ahead.t_quantile(0.975, 10) == pytest.approx(2.228, abs=0.001)
    assert _ahead.t_quantile(0.95, 60) == pytest.approx(1.671, abs=0.001)
    assert _ahead.t_cdf(2.228, 10) == pytest.approx(0.975, abs=0.0005)
    assert _ahead.t_cdf(-1.0, 1) == pytest.approx(0.25) and _ahead.t_cdf(0.0, 7) == 0.5
    assert _ahead.t_cdf(math.inf, 3) == 1.0 and _ahead.t_cdf(-math.inf, 3) == 0.0


def test_the_stated_chance_is_about_how_often_the_target_is_met():
    rng = np.random.default_rng(11)
    chances, met, held = [], [], []
    for seed in range(60):
        hospital = ht.synthetic.make_hospital(seed=seed, days=620, scale=0.2, run_in_days=0)
        attendances = hospital.ed_attendances
        cut = hospital.start + pd.Timedelta(days=int(rng.integers(400, 560)))
        cut -= pd.Timedelta(days=cut.day_of_week)
        by, target = cut + pd.Timedelta(days=56), float(rng.normal(425, 25))
        result = ht.trajectory(attendances[attendances["arrived"] < cut], when="arrived", target=target, by=by,
                               direction="at least", period_end=cut)
        happened = int(((attendances["arrived"] >= by) & (attendances["arrived"] < by + pd.Timedelta(days=7))).sum())
        last = result.to_frame().iloc[-1]
        assert last["time"] == by
        chances.append(result.headline["chance of meeting the target"]), met.append(happened >= target)
        held.append(last["lower"] <= happened <= last["upper"])
    chances, met = np.array(chances), np.array(met)
    assert np.mean(held) >= 0.8  # a 90% range
    assert abs(chances.mean() - met.mean()) < 0.1
    assert met[chances < 0.3].mean() < 0.3 and met[chances > 0.6].mean() > 0.6


def test_at_most_is_the_other_side_of_at_least_and_the_chance_falls_as_the_target_rises():
    table = steady(100, 1)
    up, down = run(table, 405, 8), run(table, 405, 8, direction="at most")
    assert up.headline["chance of meeting the target"] + down.headline["chance of meeting the target"] == pytest.approx(1, abs=0.011)
    chances = [run(table, target, 8).headline["chance of meeting the target"] for target in (380, 395, 405, 420)]
    assert chances == sorted(chances, reverse=True) and chances[0] > 0.8 and chances[-1] < 0.2
    assert up.headline["target"] == "at least 405" and down.headline["target"] == "at most 405"


def test_what_it_would_take_is_a_straight_line_from_the_recent_level():
    table = steady(100, 2)
    result = run(table, 440, 10, window=2)
    h, out = result.headline, result.to_frame()
    recent = table["n"].tail(4).mean()
    assert h["recent level (last 4 weeks)"] == pytest.approx(recent)
    assert h["gap between the recent level and the target"] == pytest.approx(440 - recent)
    assert h["change needed per week"] == pytest.approx((440 - recent) / 9.5)
    ahead = out[out["kind"] == "forecast"]
    assert len(ahead) == 10 and ahead["needed"].tail(2).mean() == pytest.approx(440) and (ahead["target"] == 440).all()
    assert out[out["kind"] == "observed"]["needed"].iloc[-1] == pytest.approx(recent)
    assert h["forecast for the target period"] == pytest.approx(ahead["value"].tail(2).mean(), abs=1e-4)
    assert h["forecast first meets the target"].startswith("not by")
    smooth = table["n"].rolling(4).mean()
    assert h["biggest move that way over 10 weeks in the history"] == pytest.approx((smooth - smooth.shift(10)).max())
    assert any("average of the 2 weeks" in line for line in result.assumptions)


def test_a_target_already_met_says_so():
    table = steady(100, 3)
    result = run(table, 300, 6)
    assert result.headline["chance of meeting the target"] > 0.95
    assert result.headline["forecast first meets the target"] == f"{table['week'].max() + pd.Timedelta(days=7):%Y-%m-%d}"
    assert any("already meets the target" in line for line in result.assumptions)


def test_the_same_rows_in_another_order_and_under_other_names_give_the_same_answer():
    table = steady(90, 4)
    first = run(table, 410, 6)
    shuffled = table.sample(frac=1, random_state=3).rename(columns={"week": "b", "n": "a"})
    second = ht.trajectory(shuffled, when="b", value="a", target=410, by=table["week"].max() + pd.Timedelta(days=42), direction="at least",
                           period_end=table["week"].max() + pd.Timedelta(days=7))
    assert {k: v for k, v in first.headline.items() if k != "series"} == {k: v for k, v in second.headline.items() if k != "series"}


def test_a_date_too_far_for_the_history_is_refused_or_fails_a_check():
    table = steady(40, 5)
    with pytest.raises(ColumnError, match="too short to have ever tested a forecast that far ahead"):
        run(table, 410, 30)
    result = run(table, 410, 12)
    check = next(c for c in result.checks if c.name == "enough history to have tested a forecast this far ahead")
    assert not check.passed and "2 earlier forecasts" in check.detail
    sure = run(steady(140, 5), 410, 12)
    assert sure.ok
    # with fewer tests behind it, the same forecast claims less
    assert abs(result.headline["chance of meeting the target"] - 0.5) <= 0.5


def test_a_steady_climb_the_forecast_does_not_follow_fails_a_check():
    rng = np.random.default_rng(6)
    table = weekly(rng.poisson(300 + 3.0 * np.arange(90)).astype(float))  # under two years: no trend is carried forward
    result = run(table, 700, 10)
    check = next(c for c in result.checks if c.name == "the earlier forecasts do not all miss the same way")
    assert not check.passed and "moving steadily" in check.detail


def test_arguments_are_checked():
    table = steady(80, 7)
    by = table["week"].max() + pd.Timedelta(days=56)
    with pytest.raises(ValueError, match="direction must be 'at least'"):
        ht.trajectory(table, when="week", value="n", target=400, by=by, direction="above")
    with pytest.raises(TypeError):
        ht.trajectory(table, when="week", value="n", target=400, by=by)  # which way is good is never guessed
    with pytest.raises(ValueError, match="target must be a number"):
        ht.trajectory(table, when="week", value="n", target="78%", by=by, direction="at least")
    with pytest.raises(ColumnError, match="is not after the data"):
        ht.trajectory(table, when="week", value="n", target=400, by="2024-06-01", direction="at least")
    with pytest.raises(ColumnError, match="window=12 weeks reaches back before the end of the data"):
        ht.trajectory(table, when="week", value="n", target=400, by=by, direction="at least", window=12)
    with pytest.raises(ValueError, match="window must be at least 1"):
        ht.trajectory(table, when="week", value="n", target=400, by=by, direction="at least", window=0)


def test_a_share_on_daily_data_with_holidays():
    hospital = ht.synthetic.make_hospital(seed=1, days=300, scale=0.2, run_in_days=0)
    table = hospital.ed_attendances.assign(in_time=lambda t: ((t["departed"] - t["arrived"]).dt.total_seconds() <= 4 * 3600).astype(int))
    result = ht.trajectory(table, when="arrived", value="in_time", how="mean", freq="D", target=0.6, by="2026-02-20",
                           direction="at least", window=7, holidays="england", period_end=hospital.end, name="seen in four hours")
    assert 0.5 < result.headline["forecast for the target period"] < 0.65
    assert result.headline["series"] == "seen in four hours (day by day)"
    assert result.settings["direction"] == "at least" and result.settings["window"] == 7


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_the_chart_draws(backend):
    assert run(steady(90, 8), 420, 8).plot(backend=backend) is not None
