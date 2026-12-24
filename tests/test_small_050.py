"""0.5.0, the smaller changes: printing, chart defaults, numbers followed, forecasts that add up."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=1, days=400)


# ---- printing ---------------------------------------------------------------------------------


def test_printing_rounds_and_the_headline_keeps_every_digit():
    result = ht.queue(arrivals=6, service=1 / 3, servers=3, within=0.25)
    text = repr(result)
    assert "chance of waiting: 0.4444\n" in text and "share of time busy: 0.6667\n" in text
    assert result.headline["chance of waiting"] == pytest.approx(4 / 9, abs=1e-12)  # not rounded where it is used
    assert result.summary().set_index("measure")["value"]["chance of waiting"] == result.headline["chance of waiting"]


@pytest.mark.parametrize(
    "value, shown",
    [(31.966666666666665, "31.97"), (8480.5, "8480.5"), (0.000852123, "0.000852"), (544, "544"), (32.0, "32"), (float("inf"), "inf"),
     (float("nan"), "nan"), (True, "True"), ("3.61 to 3.71", "3.61 to 3.71"), (np.float64(0.052144), "0.05214"), (-12.3456, "-12.35"), (0.0, "0")],
)
def test_how_one_value_is_shown(value, shown):
    from hospitools.results import _shown

    assert _shown(value) == shown


# ---- charts -----------------------------------------------------------------------------------


def test_a_queue_chart_counts_servers_in_whole_numbers_and_its_legend_fits():
    import matplotlib

    matplotlib.use("Agg")
    ax = ht.queue(arrivals=6, service=1 / 3, servers=3).plot()
    figure = ax.figure
    figure.canvas.draw()
    ticks = [t for t in ax.get_xticks() if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    assert ticks and all(float(t).is_integer() for t in ticks)
    box = ax.get_legend().get_window_extent()
    assert box.x0 >= 0 and box.x1 <= figure.bbox.x1 and box.y0 >= 0  # nothing cut off at any edge


def test_a_long_legend_is_not_cut_off(hospital):
    import matplotlib

    matplotlib.use("Agg")
    result = ht.beds(hospital.spells, group="ward_group", runs=20, refits=0, horizon=60)
    ax = result.plot()
    ax.figure.canvas.draw()
    box = ax.get_legend().get_window_extent()
    assert box.x0 >= 0 and box.x1 <= ax.figure.bbox.x1 and box.y0 >= 0


def test_the_event_times_chart_stops_where_the_curves_run_out(hospital):
    import matplotlib

    matplotlib.use("Agg")
    result = ht.event_times(hospital.spells, "admitted", "discharged", group="ward_group", period_end=hospital.end)
    ax = result.plot()
    longest = result.to_frame()["time"].max()
    assert ax.get_xlim()[1] < longest / 2  # a handful of very long stays no longer squash the rest
    left = result.to_frame().query("time <= @ax.get_xlim()[1]").groupby("group")["share still waiting"].min()
    assert (left <= 0.05).all()  # and nothing much is hidden: every curve has all but run out by there


# ---- numbers followed -------------------------------------------------------------------------


def test_numbers_followed_add_up_and_match_a_count_by_hand(hospital):
    result = ht.event_times(hospital.spells, "admitted", "discharged", group="ward_group", at=[7, 21], period_end=hospital.end)
    followed = result.details["numbers followed"]
    assert (followed[["still followed", "finished before", "no longer followed"]].sum(axis=1) == followed["group"].map(result.details["summary"].set_index("group")["rows"])).all()
    spells = hospital.spells
    so_far = (spells["discharged"].fillna(hospital.end) - spells["admitted"]) / pd.Timedelta(days=1)
    by_hand = int((so_far >= 7).sum())
    row = followed[(followed["group"] == "all") & (followed["time (days)"] == 7)].iloc[0]
    assert row["still followed"] == by_hand == result.details["summary"].set_index("group").loc["all", "still followed at 7 days"]
    assert followed.groupby("group")["still followed"].apply(lambda s: s.is_monotonic_decreasing).all()


def test_a_share_resting_on_a_handful_of_people_fails_a_check():
    rng = np.random.default_rng(2)
    start = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.uniform(0, 200, 400), unit="D")
    length = rng.exponential(5, 400)
    end = start + pd.to_timedelta(length, unit="D")
    taken = pd.Timestamp("2026-07-20")
    table = pd.DataFrame({"start": start, "end": end.where(end <= taken)})
    result = ht.event_times(table, "start", "end", at=[5, 20], period_end=taken)
    check = {c.name: c for c in result.checks}["every share asked for rests on enough people still being followed"]
    count = result.details["summary"]["still followed at 20 days"].iloc[-1]
    assert count < 10 and check.passed is False and "20 days" in check.detail and "5 days" not in check.detail
    assert not np.isnan(result.headline["share longer than 20 days"])  # the figure is still given, with the warning


# ---- forecasts that add up ---------------------------------------------------------------------


def ahead(result):
    table = result.to_frame()
    return table[table["kind"] == "forecast"]


def test_groups_add_up_to_the_whole_in_every_day_and_keep_their_shares(hospital):
    free = ht.forecast(hospital.spells, "admitted", group="ward_group", horizon=28, period_end=hospital.end)
    made = ht.forecast(hospital.spells, "admitted", group="ward_group", horizon=28, period_end=hospital.end, total="whole")
    a, b = ahead(free), ahead(made)
    whole = b[b["group"] == "all"].set_index("time")["value"]
    assert whole.to_numpy() == pytest.approx(a[a["group"] == "all"]["value"].to_numpy())  # the whole is left alone
    assert b[b["group"] != "all"].groupby("time")["value"].sum().to_numpy() == pytest.approx(whole.to_numpy())
    before = a[a["group"] != "all"].pivot(index="time", columns="group", values="value")
    after = b[b["group"] != "all"].pivot(index="time", columns="group", values="value")
    assert (after.div(after.sum(axis=1), axis=0)).to_numpy() == pytest.approx(before.div(before.sum(axis=1), axis=0).to_numpy())
    assert ((b["lower"] <= b["value"]) & (b["value"] <= b["upper"])).all()
    names = {c.name: c.passed for c in made.checks}
    assert names["the groups add up to the whole in every day"] is True
    assert made.headline["sum of the groups' forecast totals"] == pytest.approx(made.headline["forecast total"], abs=0.11)
    assert made.settings["total"] == "whole" and "multiplied by" in made.details["by group"].columns


def test_an_agreed_total_is_met_keeps_the_pattern_and_is_checked_against_the_history(hospital):
    free = ht.forecast(hospital.spells, "admitted", horizon=28, period_end=hospital.end)
    near = ht.forecast(hospital.spells, "admitted", horizon=28, period_end=hospital.end, total=free.headline["forecast total"] * 1.01)
    far = ht.forecast(hospital.spells, "admitted", horizon=28, period_end=hospital.end, total=free.headline["forecast total"] * 1.5)
    assert ahead(far)["value"].sum() == pytest.approx(free.headline["forecast total"] * 1.5, rel=1e-3)
    assert (ahead(far)["value"] / ahead(free)["value"]).to_numpy() == pytest.approx(np.full(28, ahead(far)["value"].sum() / ahead(free)["value"].sum()))
    name = "the agreed total is one the history supports"
    assert {c.name: c.passed for c in near.checks}[name] is True
    check = {c.name: c for c in far.checks}[name]
    assert check.passed is False and "outside that range" in check.detail
    assert far.headline["forecast total before the agreed total"] == pytest.approx(free.headline["forecast total"])
    far.plot()


def test_an_agreed_total_with_groups_and_what_is_refused(hospital):
    made = ht.forecast(hospital.spells, "admitted", group="ward_group", horizon=14, period_end=hospital.end, total=1000)
    b = ahead(made)
    assert b[b["group"] == "all"]["value"].sum() == pytest.approx(1000)
    assert b[b["group"] != "all"]["value"].sum() == pytest.approx(1000)
    with pytest.raises(ValueError, match="needs group"):
        ht.forecast(hospital.spells, "admitted", total="whole")
    with pytest.raises(ValueError, match="total must be"):
        ht.forecast(hospital.spells, "admitted", total="all")
    with pytest.raises(ValueError, match="total must be"):
        ht.forecast(hospital.spells, "admitted", total=-5)
    with pytest.raises(ValueError, match="only counts and sums"):
        ht.forecast(hospital.spells, "admitted", value="age", how="mean", total=100)
