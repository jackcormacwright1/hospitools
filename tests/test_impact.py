"""impact: what happened after a date, against what would have been expected without it."""

import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hospitools as ht
from hospitools import ColumnError


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def weekly(values, start="2024-01-01"):
    """A table with one total per week."""
    return pd.DataFrame({"week": pd.date_range(start, periods=len(values), freq="7D"), "n": values})


def steady(weeks, seed, level=400.0, step_at=None, step=0.0, trend=0.0):
    rng = np.random.default_rng(seed)
    mean = level + trend * np.arange(weeks) + (step * (np.arange(weeks) >= step_at) if step_at is not None else 0.0)
    return weekly(rng.poisson(mean).astype(float))


def run(table, change, **more):
    # one row per week: say where the last week ends, or it is taken to be unfinished and left out
    more.setdefault("period_end", table["week"].max() + pd.Timedelta(days=7))
    return ht.impact(table, when="week", value="n", change=change, **more)


def test_a_planted_step_is_recovered_with_a_range_that_holds_it():
    held = 0
    for seed in range(30):
        table = steady(120, seed, step_at=90, step=-40.0)
        row = run(table, table["week"][90]).details["difference"].iloc[0]
        held += row["lower"] <= -40.0 <= row["upper"]
        assert abs(row["difference"] + 40) < 30
    assert held >= 24  # a 90% range, over 30 made-up series


def test_no_change_is_mostly_reported_as_no_change():
    found = sum(run(steady(120, seed), "2025-09-22").headline["range excludes no difference"] for seed in range(30))
    assert found <= 6


def test_on_the_synthetic_hospital_a_tenth_fewer_attendances_is_measured():
    held = found = 0
    for seed in range(12):
        hospital = ht.synthetic.make_hospital(seed=seed, days=560, scale=0.2, run_in_days=0)
        attendances, change = hospital.ed_attendances, hospital.start + pd.Timedelta(days=420)
        untouched = ht.impact(attendances, when="arrived", change=change, period_end=hospital.end, freq="D")
        truth = -0.1 * untouched.to_frame().query("kind == 'after'")["value"].mean()
        keep = (attendances["arrived"] < change) | (np.random.default_rng(seed).random(len(attendances)) < 0.9)
        result = ht.impact(attendances[keep], when="arrived", change=change, period_end=hospital.end, freq="D")
        row = result.details["difference"].iloc[0]
        held += row["lower"] <= truth <= row["upper"]
        found += result.headline["range excludes no difference"]
        assert result.headline["difference as % of expected"] == pytest.approx(-10, abs=5)
        assert result.ok
    assert held >= 9 and found >= 10


def test_the_headline_adds_up():
    table = steady(120, 3, step_at=90, step=30.0)
    result = run(table, table["week"][90])
    h = result.headline
    assert h["weeks judged after the change"] == 30
    assert h["mean per week after the change"] == pytest.approx(table["n"][90:].mean(), abs=1e-3)
    assert h["mean per week after the change"] - h["expected without the change"] == pytest.approx(h["difference per week"], abs=2e-3)
    assert h["total difference"] == pytest.approx(30 * h["difference per week"], abs=0.1)
    out = result.to_frame()
    assert list(out["kind"].unique()) == ["before", "after"] and out["expected"].notna().sum() == 30
    assert (out["difference"].dropna() == (out["value"] - out["expected"]).dropna()).all()
    assert result.settings["change"] == table["week"][90].to_pydatetime() and result.settings["tool"] == "impact"


def test_the_same_rows_in_another_order_and_under_other_names_give_the_same_answer():
    table = steady(100, 5, step_at=70, step=-25.0)
    first = run(table, table["week"][70])
    shuffled = table.sample(frac=1, random_state=1).rename(columns={"week": "zz", "n": "aa"})
    second = ht.impact(shuffled, when="zz", value="aa", change=table["week"][70], period_end=table["week"].max() + pd.Timedelta(days=7))
    assert {k: v for k, v in first.headline.items() if k != "series"} == {k: v for k, v in second.headline.items() if k != "series"}


def test_a_change_inside_a_week_leaves_that_week_out_and_settle_leaves_out_more():
    table = steady(100, 6, step_at=71, step=-25.0)
    midweek = run(table, table["week"][70] + pd.Timedelta(days=3))
    kinds = midweek.to_frame()["kind"].value_counts()
    assert kinds["settling"] == 1 and kinds["after"] == 29 and kinds["before"] == 70
    assert any("the week the change fell inside" in line for line in midweek.assumptions)
    settled = run(table, table["week"][70], settle=4)
    assert settled.headline["weeks judged after the change"] == 26
    assert settled.to_frame()["kind"].value_counts()["settling"] == 4


def test_a_series_that_was_already_falling_is_not_read_as_a_change():
    # under two years of data, so no trend can be fitted: a plain before-and-after would call the fall a change every time
    found = 0
    for seed in range(20):
        table = steady(90, seed, level=600.0, trend=-2.0)
        result = run(table, table["week"][66])
        assert table["n"][66:].mean() < table["n"][:66].mean() - 60  # the level after really is far below the level before
        assert result.headline["level wanders each week by"] > 0  # and the model sees a series that moves of its own accord
        found += result.headline["range excludes no difference"]
    assert found <= 6
    assert any("Here it does" in line and "would have been" in line for line in result.assumptions)
    assert any("no trend is fitted" in line for line in result.assumptions)
    long = steady(160, 2, level=600.0, trend=-2.0)  # with two years and more, the trend is fitted
    assert not run(long, long["week"][130]).headline["range excludes no difference"]


def test_a_series_that_wanders_gets_a_wider_range_and_no_more_false_findings():
    found, widths = 0, []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        drift = np.cumsum(rng.normal(0, 12, 110))  # a level that starts each week where the last one ended
        table = weekly(rng.poisson(600 + drift - drift.min()).astype(float))
        row = run(table, table["week"][80]).details["difference"].iloc[0]
        found += not row["lower"] <= 0 <= row["upper"]
        widths.append(row["upper"] - row["lower"])
        still = run(steady(110, seed, level=600.0), "2025-07-14").details["difference"].iloc[0]
        assert seed > 5 or still["upper"] - still["lower"] < widths[-1]
    assert found <= 9  # nothing changed in any of them: a 90% range should be wrong about that 4 times in 40
    assert np.median(widths) > 60


def test_a_series_that_has_stepped_before_fails_the_placebo_check():
    rng = np.random.default_rng(3)
    level = 500 + 80.0 * (np.arange(200) >= 50) - 80.0 * (np.arange(200) >= 100)  # two unexplained steps in the history
    table = weekly(rng.poisson(level).astype(float), start="2022-01-03")
    result = run(table, table["week"][150])
    placebo = result.details["placebo tests"]
    assert list(placebo["pretend change on"]) == [table["week"][100], table["week"][50]]
    check = next(c for c in result.checks if c.name == "placebo tests find no change where none was made")
    assert placebo["clearly a difference"].all() and not check.passed
    assert "the series moves in ways the model does not capture" in check.detail


def test_months_never_seen_before_the_change_fail_a_check():
    table = steady(40, 1)
    result = run(table, table["week"][30])
    check = next(c for c in result.checks if c.name == "the months judged were also seen before the change")
    assert not check.passed and "August" in check.detail


def test_a_driver_the_change_did_not_touch_takes_a_shared_rise_out():
    rng = np.random.default_rng(4)
    weeks = 110
    shared = np.cumsum(rng.normal(0, 12, weeks))  # something that moves this site and its neighbour alike
    table = weekly(rng.poisson(600 + shared - shared.min() - 30.0 * (np.arange(weeks) >= 80)).astype(float))
    elsewhere = pd.DataFrame({"week": table["week"], "other site": 300 + shared + rng.normal(0, 3, weeks)})
    alone = run(table, table["week"][80]).details["difference"].iloc[0]
    with_driver = run(table, table["week"][80], drivers=elsewhere).details["difference"].iloc[0]
    assert with_driver["lower"] <= -30 <= with_driver["upper"]
    assert with_driver["upper"] - with_driver["lower"] < 0.7 * (alone["upper"] - alone["lower"])
    assert abs(with_driver["difference"] + 30) < abs(alone["difference"] + 30) + 5


def test_a_share_is_averaged_not_added_up():
    hospital = ht.synthetic.make_hospital(seed=2, days=300, scale=0.2, run_in_days=0)
    table = hospital.ed_attendances.assign(admit=lambda t: t["admitted"].astype(int))
    result = ht.impact(table, when="arrived", value="admit", how="mean", change="2025-11-03", period_end=hospital.end, holidays="england")
    assert "total difference" not in result.headline
    assert 0.1 < result.headline["expected without the change"] < 0.4
    assert "holidays" in result.details


def test_what_cannot_be_judged_is_refused_by_name():
    table = steady(60, 1)
    with pytest.raises(ColumnError, match="not inside the data"):
        run(table, "2030-01-01")
    with pytest.raises(ColumnError, match="not inside the data"):
        run(table, "2020-01-01")
    with pytest.raises(ColumnError, match="only 5 whole weeks before the change"):
        run(table, table["week"][5])
    with pytest.raises(ColumnError, match="settle=20 leaves nothing to judge"):
        run(table, table["week"][50], settle=20)
    with pytest.raises(ValueError, match="level must be between 0 and 1"):
        run(table, table["week"][40], level=1.5)
    with pytest.raises(ValueError, match="settle must be a whole number"):
        run(table, table["week"][40], settle=1.5)
    with pytest.raises(ValueError, match="freq must be"):
        run(table, table["week"][40], freq="M")


def test_too_soon_after_the_change_fails_a_check():
    table = steady(60, 1)
    result = run(table, table["week"][58])
    check = next(c for c in result.checks if c.name == "enough time after the change to judge it")
    assert not check.passed and "too soon" in check.detail


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_the_chart_draws(backend):
    table = steady(100, 5, step_at=70, step=-25.0)
    result = run(table, table["week"][70], name="falls")
    drawn = result.plot(backend=backend)
    assert drawn is not None and result.headline["series"] == "falls per week"


def test_the_module_and_the_function_share_a_name():
    assert callable(ht.impact) and sys.modules["hospitools.impact"].impact is ht.impact
