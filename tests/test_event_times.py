"""event_times: recovers how long things take from a table in which some have not finished."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools.event_times import _curve


def waits(n=20_000, seed=0, window=200, median=np.exp(1.2)):
    rng = np.random.default_rng(seed)
    begin = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.uniform(0, window, n), unit="D")
    days = rng.lognormal(np.log(median), 1.0, n)
    taken = pd.Timestamp("2026-01-01") + pd.Timedelta(days=window)
    end = begin + pd.to_timedelta(days, unit="D")
    return pd.DataFrame({"referred": begin, "seen": end.where(end <= taken)}), days, taken


def test_the_curve_matches_a_textbook_example():
    # remission times from Freireich et al. (1963), the standard worked example for this method
    length = np.array([6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35], dtype=float)
    happened = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    curve = _curve(length, happened, 0.95)
    assert curve["time"].tolist() == [6, 7, 10, 13, 16, 22, 23]
    assert curve["share still waiting"].round(3).tolist() == [0.857, 0.807, 0.753, 0.690, 0.627, 0.538, 0.448]
    assert curve["waiting before"].tolist() == [21, 17, 15, 12, 11, 7, 6]
    assert (curve.loc[0, "low"], curve.loc[0, "high"]) == pytest.approx((0.620, 0.952), abs=0.001)


def test_it_recovers_the_truth_where_dropping_the_unfinished_does_not():
    table, days, taken = waits(window=30)  # a short window, so that many are still waiting
    result = ht.event_times(table, start="referred", end="seen", at=[7, 21], period_end=taken)
    truth = float(np.median(days))
    finished_only = float(np.median(days[table["seen"].notna()]))
    assert result.headline["median (days)"] == pytest.approx(truth, rel=0.03)
    assert abs(finished_only - truth) > 3 * abs(result.headline["median (days)"] - truth)  # the shortcut is biased short
    assert finished_only < truth
    assert result.headline["share longer than 7 days"] == pytest.approx((days > 7).mean(), abs=0.01)
    assert result.headline["share longer than 21 days"] == pytest.approx((days > 21).mean(), abs=0.01)
    assert any("too short" in line for line in result.assumptions)


def test_ranges_contain_the_truth_about_as_often_as_they_say():
    inside = []
    for seed in range(60):
        table, _, taken = waits(n=400, seed=seed, window=40)
        row = ht.event_times(table, start="referred", end="seen", period_end=taken).details["summary"].iloc[-1]
        inside.append(row["median low"] <= np.exp(1.2) <= row["median high"])
    assert 0.85 <= np.mean(inside) <= 1.0


def test_groups_each_get_their_own_figures_and_a_whole(tmp_path):
    hospital = ht.synthetic.make_hospital(seed=1, days=200, scale=0.3)
    result = ht.event_times(hospital.spells, start="admitted", end="discharged", group="ward_group", at=7, period_end=hospital.end)
    summary = result.details["summary"].set_index("group")
    assert list(summary.index) == ["Elderly care", "Medical", "Surgical", "all"]
    assert summary.loc["Elderly care", "median"] > summary.loc["Surgical", "median"]
    assert summary["rows"].iloc[:-1].sum() == summary.loc["all", "rows"] == len(hospital.spells)
    assert set(result.to_frame()["group"]) == set(summary.index)
    assert (result.to_frame().groupby("group")["share still waiting"].apply(lambda s: (np.diff(s) <= 0).all())).all()
    assert "still waiting, by how long so far" in result.details
    pytest.importorskip("matplotlib")
    result.plot()
    pytest.importorskip("openpyxl")
    result.to_excel(tmp_path / "times.xlsx")
    with pd.ExcelFile(tmp_path / "times.xlsx") as book:
        assert "Summary" in book.sheet_names


def test_a_median_nobody_has_reached_is_not_invented():
    table, _, _ = waits(n=500, window=300)
    early = pd.Timestamp("2026-01-01") + pd.Timedelta(days=300)
    barely = table.assign(seen=table["seen"].where(np.arange(len(table)) % 5 == 0))  # four in five still waiting
    result = ht.event_times(barely, start="referred", end="seen", period_end=early)
    assert np.isnan(result.headline["median (days)"]) and "not reached" in result.headline["median range"]
    assert not result.ok and any("longer than the longest time seen" in line for line in result.assumptions)


def test_units_and_the_default_extract_time():
    table, _, taken = waits(n=2000)
    in_days = ht.event_times(table, "referred", "seen", period_end=taken)
    in_weeks = ht.event_times(table, "referred", "seen", unit="weeks", period_end=taken)
    assert in_weeks.headline["median (weeks)"] == pytest.approx(in_days.headline["median (days)"] / 7)
    assumed = ht.event_times(table, "referred", "seen")  # no period_end: the latest time in the table is used, and said
    latest = max(table["referred"].max(), table["seen"].max())
    assert assumed.settings["period_end_used"] == latest.floor("us").to_pydatetime()
    assert any(f"{latest:%Y-%m-%d}" in line for line in assumed.assumptions)


def test_what_cannot_be_used_is_refused_by_name():
    table, _, taken = waits(n=200)
    with pytest.raises(ht.ColumnError, match="nothing has finished"):
        ht.event_times(table.assign(seen=pd.NaT), "referred", "seen")
    with pytest.raises(ht.ColumnError, match="after period_end"):
        ht.event_times(table, "referred", "seen", period_end="2026-02-01")
    with pytest.raises(ValueError, match="unit must be"):
        ht.event_times(table, "referred", "seen", unit="months")
    with pytest.raises(ValueError, match="at must be"):
        ht.event_times(table, "referred", "seen", at=[-1])


def test_small_groups_and_dates_without_times_are_flagged():
    table, _, taken = waits(n=30, window=20)
    result = ht.event_times(table.assign(team=np.where(np.arange(30) < 6, "small", "large")), "referred", "seen", group="team", period_end=taken)
    assert "small" in {c.name: c.detail for c in result.checks}["every figure rests on enough finished rows"]
    dates_only = table.assign(referred=table["referred"].dt.normalize(), seen=table["seen"].dt.normalize())
    hours = ht.event_times(dates_only, "referred", "seen", unit="hours", period_end=taken)
    assert {c.name: c.passed for c in hours.checks}["the times have a time of day"] is False
