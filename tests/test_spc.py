"""spc: the limits are the standard ones, steady series stay quiet, and planted changes are found."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools.spc import _signals


def weekly(values, start="2025-01-06"):
    return pd.DataFrame({"week": pd.date_range(start, periods=len(values), freq="W-MON"), "value": values})


def chart(values, **kwargs):
    table = weekly(values)
    end = table["week"].iloc[-1] + pd.Timedelta(days=7)
    return ht.spc(table, when="week", value="value", period_end=end, **({"freq": "W", "how": "mean"} | kwargs))


def test_the_limits_are_the_standard_ones():
    values = np.array([10, 12, 11, 13, 10, 12, 11, 13, 10, 12, 11, 13, 10, 12, 11, 13], dtype=float)
    result = chart(values)
    gap = np.abs(np.diff(values)).mean()
    assert result.headline["average"] == pytest.approx(values.mean())
    assert result.headline["upper limit"] == pytest.approx(values.mean() + 2.66 * gap, rel=1e-3)
    assert result.headline["lower limit"] == pytest.approx(values.mean() - 2.66 * gap, rel=1e-3)
    assert result.headline["weeks that are not usual variation"] == 0 and result.headline["latest point"] == "usual variation"


def test_a_steady_process_is_rarely_marked():
    rng = np.random.default_rng(0)
    marked, outside = [], []
    for _ in range(300):
        y = rng.normal(100, 10, 60)
        found = _signals(y, y.mean(), np.abs(np.diff(y)).mean() / 1.128, 7)
        marked.append((found["direction"] != "").mean())
        outside.append(found["outside the limits"].mean())
    assert np.mean(outside) < 0.01 and np.mean(marked) < 0.08


def test_a_point_far_out_is_marked_and_nothing_else_is():
    rng = np.random.default_rng(1)
    values = rng.normal(100, 3, 40)
    values[25] = 140
    points = chart(values).to_frame()
    assert points.loc[25, "outside the limits"] and points.loc[25, "signal"] == "high"
    assert points["outside the limits"].sum() == 1


def test_a_planted_shift_is_found_and_dated():
    rng = np.random.default_rng(2)
    values = np.r_[rng.normal(100, 4, 30), rng.normal(110, 4, 30)]
    result = chart(values, baseline=30, better="lower")
    points = result.to_frame()
    assert not points.loc[:29, "shift"].any()
    assert points.loc[30:, "shift"].mean() > 0.9 and set(points.loc[30:, "signal"]) <= {"concern", ""}
    assert result.headline["latest point"].startswith("concern")
    assert (points.loc[30:, "set from"] == "the baseline").all()
    # told when it changed, each side gets its own limits and nothing is left to mark
    split = chart(values, changes=[points.loc[30, "time"]])
    assert split.headline["weeks that are not usual variation"] <= 2
    assert split.to_frame().groupby("stretch")["average"].first().round(0).tolist() == pytest.approx([100, 110], abs=2)


def test_a_trend_is_a_run_of_rises():
    values = np.array([50, 52, 49, 51, 50, 48, 51, 49, 50.5, 51, 51.5, 52, 52.5, 53, 53.5, 50, 49, 51, 50, 52])
    points = chart(values, run=7).to_frame()
    assert points.loc[7:14, "trend"].all() and not points.loc[:6, "trend"].any() and not points.loc[15:, "trend"].any()


def test_two_of_three_close_to_a_limit():
    values = np.array([100, 102, 98, 101, 99, 100, 102, 98, 101, 99, 100, 102, 98, 101, 99, 100, 102, 98, 101, 99], dtype=float)
    sigma = np.abs(np.diff(values)).mean() / 1.128
    values[10], values[12] = values.mean() + 2.5 * sigma, values.mean() + 2.5 * sigma
    found = _signals(values, 100.0, sigma, 7)
    assert found["close to a limit"][10] and found["close to a limit"][12] and not found["close to a limit"][11]


def test_counts_events_by_day_week_and_whole_month():
    hospital = ht.synthetic.make_hospital(seed=1, days=400, scale=0.3)
    by_week = ht.spc(hospital.spells, when="admitted", freq="W", period_start=hospital.start, period_end=hospital.end)
    by_month = ht.spc(hospital.spells, when="admitted", freq="M", period_start=hospital.start, period_end=hospital.end)
    inside = hospital.spells[(hospital.spells["admitted"] >= hospital.start) & (hospital.spells["admitted"] < hospital.end)]
    months = by_month.to_frame()
    assert (months["time"].dt.day == 1).all() and len(months) == 13  # whole months only
    assert months["value"].iloc[0] == (inside["admitted"].dt.to_period("M") == months["time"].iloc[0].to_period("M")).sum()
    assert by_week.to_frame()["time"].dt.day_of_week.eq(0).all()
    by_day = ht.spc(hospital.spells, when="admitted", freq="D", period_start=hospital.start, period_end=hospital.end)
    weekly_pattern = {c.name: c for c in by_day.checks}["no weekly pattern in daily points"]
    assert weekly_pattern.passed is False and "freq='W'" in weekly_pattern.detail


def test_a_number_that_drifts_fails_a_check():
    rng = np.random.default_rng(3)
    drifting = 500 + np.cumsum(rng.normal(0, 5, 60))  # a waiting list: each week starts where the last ended
    result = chart(drifting)
    check = {c.name: c for c in result.checks}["each point is free to differ from the last"]
    assert check.passed is False and "drifts by nature" in check.detail
    assert {c.name: c.passed for c in chart(rng.normal(100, 5, 60)).checks}["each point is free to differ from the last"] is True


def test_a_limit_below_zero_is_drawn_at_zero_and_small_counts_are_flagged():
    rng = np.random.default_rng(4)
    days = pd.Timestamp("2025-01-06") + pd.to_timedelta(rng.uniform(0, 7 * 40, 80), unit="D")
    result = ht.spc(pd.DataFrame({"fell": days}), when="fell", freq="W", period_start="2025-01-06", period_end="2025-10-13")
    assert result.headline["lower limit"] == 0 and any("drawn at zero" in line for line in result.assumptions)
    assert {c.name: c.passed for c in result.checks}["counts are large enough for this kind of chart"] is False


def test_what_cannot_be_charted_is_refused_by_name():
    with pytest.raises(ht.ColumnError, match="at least 8 weeks"):
        chart(np.arange(5.0))
    with pytest.raises(ValueError, match="baseline or changes, not both"):
        chart(np.arange(40.0), baseline=20, changes=["2025-06-02"])
    with pytest.raises(ValueError, match="outside the data"):
        chart(np.arange(40.0), changes=["2030-01-01"])
    with pytest.raises(ValueError, match="fewer than 8"):
        chart(np.arange(40.0), changes=["2025-01-27"])
    with pytest.raises(ValueError, match="freq must be"):
        chart(np.arange(40.0), freq="h")
    with pytest.raises(ValueError, match="better must be"):
        chart(np.arange(40.0), better="up")
    gappy = weekly(np.arange(30.0)).drop(index=[10, 11])
    with pytest.raises(ht.ColumnError, match="have no rows"):
        ht.spc(gappy, when="week", value="value", how="mean", freq="W")


def test_it_draws_and_records_how_it_was_made(tmp_path):
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(5)
    result = chart(np.r_[rng.normal(100, 4, 20), 150, rng.normal(100, 4, 9)], name="falls a week")
    result.plot()
    assert result.settings["tool"] == "spc" and result.settings["run"] == 7 and result.settings["name"] == "falls a week"
    pytest.importorskip("plotly")
    result.plot(backend="plotly")


# ---- rates, and numbers that drift ------------------------------------------------------------


def test_a_rate_is_the_sum_over_the_sum_of_the_denominator():
    rng = np.random.default_rng(6)
    table = weekly(rng.poisson(30, 40).astype(float)).rename(columns={"value": "falls"})
    table["bed_days"] = rng.normal(5000, 150, 40)
    twice = pd.concat([table.assign(falls=table["falls"] / 2, bed_days=table["bed_days"] / 2)] * 2)  # two wards a week
    end = table["week"].iloc[-1] + pd.Timedelta(days=7)
    result = ht.spc(twice, when="week", value="falls", denominator="bed_days", per=1000, period_end=end)
    points = result.to_frame()
    assert points["value"].to_numpy() == pytest.approx(1000 * table["falls"].to_numpy() / table["bed_days"].to_numpy())
    assert "the denominators are of similar size" not in {c.name for c in result.checks}  # each point has its own limits now
    assert "counts are large enough for this kind of chart" not in {c.name for c in result.checks}
    assert result.settings["denominator"] == "bed_days" and any("times 1000" in line for line in result.assumptions)


def test_denominators_of_very_different_size_fail_a_check_and_zero_is_refused():
    rng = np.random.default_rng(7)
    table = weekly(rng.poisson(30, 40).astype(float)).assign(n=np.where(np.arange(40) % 2, 400.0, 4000.0))
    end = table["week"].iloc[-1] + pd.Timedelta(days=7)
    # a chart of changes still has one set of limits for every point, so it still says when the denominators differ
    check = {c.name: c for c in ht.spc(table, "week", "value", denominator="n", chart="changes", period_end=end).checks}["the denominators are of similar size"]
    assert check.passed is False and "marked too readily" in check.detail
    with pytest.raises(ht.ColumnError, match="nothing to divide by"):
        ht.spc(table.assign(n=np.where(np.arange(40) == 5, 0.0, 100.0)), "week", "value", denominator="n", period_end=end)
    with pytest.raises(ValueError, match="cannot be used with denominator"):
        ht.spc(table, "week", "value", how="mean", denominator="n", period_end=end)
    with pytest.raises(ValueError, match="per must be"):
        ht.spc(table, "week", "value", denominator="n", per=0, period_end=end)


def test_a_number_that_drifts_is_charted_by_its_changes():
    rng = np.random.default_rng(3)
    steps_taken = rng.normal(20, 40, 60)
    steps_taken[45] = 400  # one week the list jumped
    size = 5000 + np.cumsum(steps_taken)
    as_level = chart(size, how="last")
    as_changes = chart(size, how="last", chart="changes")
    assert {c.name: c.passed for c in as_level.checks}["each point is free to differ from the last"] is False
    assert {c.name: c.passed for c in as_changes.checks}["each point is free to differ from the last"] is True
    points = as_changes.to_frame()
    assert len(points) == 59 and points["value"].to_numpy() == pytest.approx(np.diff(size))
    assert points.loc[points["outside the limits"], "value"].tolist() == pytest.approx([400])
    assert any("change since the week before" in line for line in as_changes.assumptions)
    with pytest.raises(ValueError, match="chart must be"):
        chart(size, chart="differences")


# ---- limits that follow the denominator (0.5.0) -------------------------------------------------


def breaches(seed, weeks=80, share=0.12, wobble=0.0, scale=1, step=0.0):
    """Weekly breaches over attendances, where some weeks have twenty times the attendances of others."""
    rng = np.random.default_rng(seed)
    n = rng.choice([40, 60, 400, 900], size=weeks) * scale
    p = np.full(weeks, share) + rng.normal(0, wobble, weeks)
    p[weeks * 5 // 8 :] += step
    table = pd.DataFrame({"week": pd.date_range("2024-01-01", periods=weeks, freq="7D"), "breaches": rng.binomial(n, np.clip(p, 0.01, 0.9)), "attendances": n})
    return table, table["week"].iloc[-1] + pd.Timedelta(days=7)


def test_a_share_has_limits_that_are_wider_where_the_denominator_is_smaller():
    table, end = breaches(1)
    result = ht.spc(table, "week", "breaches", denominator="attendances", per=100, period_end=end)
    points = result.to_frame()
    width = (points["upper limit"] - points["lower limit"]).to_numpy()
    n = table["attendances"].to_numpy()
    assert width[n == 40].min() > 2 * width[n == 900].max()
    # the centre is all the breaches over all the attendances, not the average of the weekly shares
    assert points["average"].iloc[0] == pytest.approx(100 * table["breaches"].sum() / table["attendances"].sum())
    assert points["average"].iloc[0] != pytest.approx(points["value"].mean(), rel=1e-4)
    assert (points["lower limit"] >= 0).all() and (points["upper limit"] <= 100).all()
    assert "differ by week" in result.headline["limits"] and any("binomial" in line for line in result.assumptions)


def test_a_steady_share_is_not_marked_just_because_some_weeks_are_small():
    """With one set of limits for every week, the small weeks were marked; with their own limits they are not."""
    marked, marked_small = [], []
    for seed in range(30):
        table, end = breaches(seed)
        points = ht.spc(table, "week", "breaches", denominator="attendances", period_end=end).to_frame()
        marked.append(points["outside the limits"].mean())
        marked_small.append(points.loc[(table["attendances"] <= 60).to_numpy(), "outside the limits"].mean())
    assert np.mean(marked) < 0.01 and np.mean(marked_small) < 0.015


def test_big_counts_that_vary_more_than_chance_do_not_mark_every_point():
    """A real service wobbles from week to week. Limits from chance alone would mark most weeks of a big department."""
    table, end = breaches(4, wobble=0.03, scale=20)
    result = ht.spc(table, "week", "breaches", denominator="attendances", period_end=end)
    points = result.to_frame()
    share = table["breaches"].sum() / table["attendances"].sum()
    by_chance = 3 * np.sqrt(share * (1 - share) / table["attendances"])
    assert (np.abs(table["breaches"] / table["attendances"] - share) > by_chance).mean() > 0.5  # what chance alone would mark
    assert points["outside the limits"].mean() < 0.05
    assert any("Laney" in line for line in result.assumptions)


def test_a_real_rise_in_a_share_is_still_found_and_a_rate_uses_poisson_limits():
    table, end = breaches(3, step=0.08)
    result = ht.spc(table, "week", "breaches", denominator="attendances", baseline=40, better="lower", period_end=end)
    after = result.to_frame().iloc[50:]
    assert (after["signal"] == "concern").mean() > 0.8
    rng = np.random.default_rng(8)
    falls = pd.DataFrame({"week": table["week"], "falls": rng.poisson(6, 80) + 5000.0, "bed_days": rng.choice([900.0, 4500.0], 80)})
    rate = ht.spc(falls, "week", "falls", denominator="bed_days", per=1000, period_end=end)  # more falls than bed days: a rate, not a share
    assert any("Poisson" in line for line in rate.assumptions)


def test_the_scale_of_the_top_of_a_rate_does_not_change_what_is_marked():
    table, end = breaches(5, wobble=0.02)
    one = ht.spc(table.assign(breaches=table["breaches"] * 100.0), "week", "breaches", denominator="attendances", period_end=end).to_frame()
    pence = ht.spc(table.assign(breaches=table["breaches"] * 10000.0), "week", "breaches", denominator="attendances", period_end=end).to_frame()
    assert pence["upper limit"].to_numpy() == pytest.approx(100 * one["upper limit"].to_numpy())
    kinds = ["outside the limits", "shift", "trend", "close to a limit"]
    assert (one[kinds].to_numpy() == pence[kinds].to_numpy()).all()
