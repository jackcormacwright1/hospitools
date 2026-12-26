"""Independent 0.6.2 checks. Run with python -m pytest -q test_hospitools_062.py"""
import numpy as np
import pandas as pd
import pytest

import hospitools as ht


def _run(t, target, direction="at least", how="mean", weeks=10):
    end = t.week.max() + pd.Timedelta(weeks=1)
    return ht.trajectory(t, when="week", value="value", how=how, freq="W",
                         direction=direction, target=target, window=4,
                         period_end=end, by=end + pd.Timedelta(weeks=weeks, days=-1))


def _share(start=0.80, finish=0.998):
    weeks = pd.date_range("2022-01-03", periods=208, freq="7D")
    chances = np.linspace(start, finish, len(weeks)).repeat(100)
    return pd.DataFrame({"week": weeks.repeat(100),
                         "value": np.random.default_rng(1).random(len(chances)) < chances})


@pytest.mark.parametrize("direction, expected", [("at most", 0.0), ("at least", 1.0)])
def test_a_distant_target_gives_a_valid_probability(direction, expected):
    # A high stock with very small weekly fluctuations.
    t = pd.DataFrame({"week": pd.date_range("2022-01-03", periods=156, freq="7D"),
                      "value": 12000 + np.random.default_rng(8).integers(-1, 2, 156)})
    result = _run(t, 400, direction=direction, how="last")
    assert result.headline["chance of meeting the target"] == expected


def test_trajectory_of_a_boolean_share_has_bounded_forecast_and_range():
    r = _run(_share(), 0.99)
    future = r.to_frame().query("kind == 'forecast'")
    assert (future[["value", "lower", "upper", "needed"]].max() <= 1.0).all()
    assert r.headline["forecast for the target period"] <= 1.0
    assert float(r.headline["forecast range"].split(" to ")[-1]) <= 1.0


def test_forecast_of_a_boolean_share_has_bounded_forecast_and_range():
    t = _share()
    r = ht.forecast(t, when="week", value="value", how="mean", freq="W",
                    horizon=10, period_end=t.week.max() + pd.Timedelta(weeks=1))
    future = r.to_frame().query("kind == 'forecast'")
    assert (future[["value", "lower", "upper"]].max() <= 1.0).all()


def test_a_share_is_always_at_most_one():
    r = _run(_share(.90, .99), 1.0, direction="at most", weeks=26)
    assert r.headline["chance of meeting the target"] == 1.0


def test_a_percentage_in_the_wrong_units_is_flagged():
    # A 95% target on a Boolean indicator should be supplied as 0.95.
    try:
        r = _run(_share(.90, .99), 95, weeks=26)
    except (ValueError, ht.ColumnError) as exc:
        assert "target" in str(exc).lower()
        return
    assert not r.ok


# ---- the same faults, looked for in the places next to where they were found --------------------

import math  # noqa: E402

from hospitools import _ahead  # noqa: E402

# Student's t from printed tables: (value, degrees of freedom, chance of falling below it)
TABLE = [(6.314, 1, 0.95), (12.706, 1, 0.975), (2.920, 2, 0.95), (4.303, 2, 0.975), (9.925, 2, 0.995), (2.015, 5, 0.95),
         (4.032, 5, 0.995), (2.228, 10, 0.975), (3.169, 10, 0.995), (1.697, 30, 0.95), (2.750, 30, 0.995), (1.660, 100, 0.95)]


@pytest.mark.parametrize("x, df, below", TABLE)
def test_students_t_still_matches_the_printed_tables(x, df, below):
    assert _ahead.t_cdf(x, df) == pytest.approx(below, abs=2e-4)
    assert _ahead.t_cdf(-x, df) == pytest.approx(1 - below, abs=2e-4)
    assert _ahead.t_quantile(below, df) == pytest.approx(x, rel=2e-3)


@pytest.mark.parametrize("df", [1, 2, 3, 5, 8, 30, 200])
def test_a_chance_is_a_chance_however_far_out_the_value(df):
    values = [0.0, 1e-300, 1e-9, 0.5, 3.0, 40.0, 1e3, 1e6, 1e12, 1e100, 1e300, math.inf]
    chances = [_ahead.t_cdf(sign * x, df) for sign in (-1, 1) for x in values]
    assert all(0.0 <= c <= 1.0 for c in chances)
    below, above = chances[: len(values)], chances[len(values) :]
    assert all(a >= b - 1e-12 for a, b in zip(above[1:], above[:-1]))  # never turns back, beyond the last rounded digit
    assert all(lo + hi == pytest.approx(1.0, abs=1e-12) for lo, hi in zip(below, above))
    assert above[-1] == 1.0 and below[-1] == 0.0 and above[0] == 0.5
    assert above[-2] == pytest.approx(1.0, abs=1e-12) and below[-2] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("target", [-1e9, -5, 0, 1, 399.5, 400, 11_999, 12_000, 12_001, 1e6, 1e15])
@pytest.mark.parametrize("direction", ["at least", "at most"])
def test_the_chance_reported_is_between_nothing_and_certain(target, direction):
    t = pd.DataFrame({"week": pd.date_range("2022-01-03", periods=156, freq="7D"),
                      "value": 12000 + np.random.default_rng(8).integers(-1, 2, 156)})
    chance = _run(t, target, direction=direction, how="last").headline["chance of meeting the target"]
    assert 0.0 <= chance <= 1.0
    if abs(target - 12000) > 100:
        assert chance == float((target < 12000) == (direction == "at least"))


def test_what_a_series_cannot_do_is_not_left_to_a_sum():
    counts = pd.DataFrame({"week": pd.date_range("2022-01-03", periods=156, freq="7D"),
                           "value": np.random.default_rng(3).poisson(3, 156)})  # a small count, with a wide range for its size
    assert _run(counts, 0, direction="at least", how="sum").headline["chance of meeting the target"] == 1.0
    assert _run(counts, -1, direction="at most", how="sum").headline["chance of meeting the target"] == 0.0
    assert 0 < _run(counts, 3, direction="at most", how="sum").headline["chance of meeting the target"] < 1
    share = _share(0.45, 0.55)
    assert _run(share, 0.0).headline["chance of meeting the target"] == 1.0
    assert _run(share, 1.0, direction="at most").headline["chance of meeting the target"] == 1.0
    assert 0 < _run(share, 0.55).headline["chance of meeting the target"] < 1


@pytest.mark.parametrize("target, hint", [(95, "For 95%, give target=0.95"), (1.5, "For 1.5%, give target=0.015"), (-0.1, "a share between 0 and 1"), (250, "a share between 0 and 1")])
def test_a_target_no_share_can_meet_is_refused_with_what_was_probably_meant(target, hint):
    with pytest.raises(ht.ColumnError, match=f"target={target:g} cannot be met or missed.*{hint}"):
        _run(_share(0.90, 0.99), target, weeks=26)
    assert ("%" in hint) == (1 < target <= 100)


def test_a_percentage_held_out_of_a_hundred_is_not_taken_for_a_share():
    weeks = pd.date_range("2022-01-03", periods=156, freq="7D")
    percent = pd.DataFrame({"week": weeks, "value": np.linspace(80, 99.8, 156) + np.random.default_rng(1).normal(0, 0.5, 156)})
    r = _run(percent, 95)  # 95 here is 95 of whatever the column holds
    assert 0 <= r.headline["chance of meeting the target"] <= 1 and not any("yes-or-no" in line for line in r.assumptions)


def _forecast(table, **more):
    return ht.forecast(table, when="week", value="value", how="mean", freq="W", horizon=10,
                       period_end=table.week.max() + pd.Timedelta(weeks=1), **more)


def test_every_figure_in_a_forecast_of_a_share_is_a_share():
    rising, falling = _share(), _share().assign(value=lambda t: ~t["value"])
    for table in (rising, falling, rising.assign(value=rising["value"].astype(int))):
        r = _forecast(table, under_cost=5)
        ahead = r.to_frame().query("kind == 'forecast'")[["value", "lower", "upper", "plan"]]
        assert ahead.to_numpy().min() >= 0 and ahead.to_numpy().max() <= 1
        assert (ahead["lower"] <= ahead["value"]).all() and (ahead["value"] <= ahead["upper"]).all()
        assert any("yes-or-no column, so it is a share" in line for line in r.assumptions)
    sites = rising.assign(site=np.tile(["a", "b"], len(rising) // 2))
    by_site = _forecast(sites, group="site").details["by group"]
    assert by_site["forecast mean per week"].between(0, 1).all()


def test_a_share_nowhere_near_its_limits_is_forecast_as_before():
    table = _share(0.45, 0.55)
    held = _forecast(table).to_frame()
    free = _forecast(table.assign(value=table["value"] * 1.0 + 0.0).assign(value=lambda t: t["value"].where(t.index != 0, 0.5)))
    # one value of a half makes the column no longer yes-or-no, so nothing is held, and nothing else changes
    assert not any("yes-or-no" in line for line in free.assumptions)
    np.testing.assert_allclose(held.query("kind == 'forecast'")["value"], free.to_frame().query("kind == 'forecast'")["value"], atol=2e-3)


def test_impact_draws_a_share_inside_its_range_and_says_when_its_sum_leaves_it():
    table = _share()  # four years climbing towards 100%, so the fitted trend runs on past it
    held = table.assign(value=lambda t: t["value"] & ((t["week"] < "2025-06-30") | (np.random.default_rng(2).random(len(t)) < 0.97)))
    r = ht.impact(held, when="week", value="value", how="mean", change="2025-06-30", period_end=table.week.max() + pd.Timedelta(weeks=1))
    drawn = r.to_frame()[["expected", "lower", "upper"]].dropna()
    assert drawn.to_numpy().max() <= 1 and drawn.to_numpy().min() >= 0
    check = next(c for c in r.checks if c.name == "what would have been expected is a share that could happen")
    assert check.passed == (r.headline["expected without the change"] <= 1)
    fewer = table[np.random.default_rng(5).random(len(table)) < 0.8]  # a count of rows that varies from week to week
    counts = ht.impact(fewer, when="week", change="2025-06-30", period_end=table.week.max() + pd.Timedelta(weeks=1))
    assert all(c.name != check.name for c in counts.checks)  # a count has no such limit


def test_spc_limits_for_a_yes_or_no_average_stop_at_one():
    weeks = pd.date_range("2022-01-03", periods=104, freq="7D")
    table = pd.DataFrame({"week": weeks.repeat(40), "value": np.random.default_rng(1).random(104 * 40) < 0.985})
    end = weeks[-1] + pd.Timedelta(weeks=1)
    r = ht.spc(table, when="week", value="value", how="mean", freq="W", period_end=end)
    assert r.to_frame()["upper limit"].max() == 1.0
    assert any("above 1, which the average of a yes-or-no column cannot be" in line for line in r.assumptions)
    moving = ht.spc(table, when="week", value="value", how="mean", freq="W", period_end=end, chart="changes")
    assert not any("above 1" in line for line in moving.assumptions)  # week-to-week changes have no such limit
    low = ht.spc(table.assign(value=np.random.default_rng(1).random(len(table)) < 0.5), when="week", value="value", how="mean", freq="W", period_end=end)
    assert low.to_frame()["upper limit"].max() < 1 and not any("above 1" in line for line in low.assumptions)
