"""Inputs that once gave a wrong answer or a crash. Each test names what went wrong."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools.columns import as_flags


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=1, days=200, scale=0.3)


def run_beds(hospital, spells, **kwargs):
    return ht.beds(spells, period_start=hospital.start, period_end=hospital.end, runs=30, refits=0, **kwargs)


@pytest.mark.parametrize("no", ["N", "n", "No", "false", "0", 0, False])
def test_a_flag_column_that_says_no_diverts_nobody(hospital, no):
    # a text column of "N" used to count as true for every patient, so the scenario emptied the hospital
    result = run_beds(hospital, hospital.spells.assign(sdec=no), scenarios=[ht.Scenario("divert", divert={"sdec": 1.0})])
    compared = result.details["scenarios"].set_index("scenario")
    assert compared.loc["divert", "mean occupied"] == compared.loc["baseline", "mean occupied"]


@pytest.mark.parametrize("yes", ["Y", "yes", "TRUE", "1", 1, True])
def test_a_flag_column_that_says_yes_diverts_everybody(hospital, yes):
    result = run_beds(hospital, hospital.spells.assign(sdec=yes), scenarios=[ht.Scenario("divert", divert={"sdec": 1.0})])
    assert result.details["scenarios"].set_index("scenario").loc["divert", "mean occupied"] == 0


def test_flags_are_read_row_by_row_and_odd_values_are_refused(hospital):
    spells = hospital.spells
    short = (spells["discharged"] - spells["admitted"]) < pd.Timedelta(days=1.5)
    as_text = run_beds(hospital, spells.assign(flag=short.map({True: "Y", False: "N"})), scenarios=[ht.Scenario("d", divert={"flag": 1.0})])
    as_bool = run_beds(hospital, spells.assign(flag=short), scenarios=[ht.Scenario("d", divert={"flag": 1.0})])
    assert as_text.details["scenarios"].equals(as_bool.details["scenarios"])
    flags, empty = as_flags(pd.Series(["Y", "n", None, " yes "]), "flag")
    assert flags.tolist() == [True, False, False, True] and empty == 1
    with_gaps = run_beds(hospital, spells.assign(flag=short.map({True: "Y", False: None})), scenarios=[ht.Scenario("d", divert={"flag": 1.0})])
    assert any("treated as not flagged" in line for line in with_gaps.assumptions)
    for bad in ("Maybe", 2):
        with pytest.raises(ht.ColumnError, match="should be yes/no"):
            run_beds(hospital, spells.assign(flag=bad), scenarios=[ht.Scenario("d", divert={"flag": 1.0})])


def test_stays_with_no_ward_are_counted_and_reported(hospital):
    # they used to vanish from grouped occupancy and from beds, with every check passing
    spells = hospital.spells.copy()
    spells.loc[spells.index[::4], "ward_group"] = None
    spells.loc[spells.index[1::40], "ward_group"] = "  "
    whole = ht.occupancy(hospital.spells, period_start=hospital.start)
    grouped = ht.occupancy(spells, group="ward_group", period_start=hospital.start)
    assert grouped.headline["mean occupied"] == whole.headline["mean occupied"]
    assert "(missing)" in set(grouped.to_frame()["group"])
    failed = grouped.diagnostics().query("not passed")
    assert failed["check"].tolist() == ["every stay has a group"] and "ward_group" in failed["detail"].iloc[0]
    assert ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start).ok

    beds = run_beds(hospital, spells, group="ward_group", split="admission_method")
    everyone = run_beds(hospital, hospital.spells, split="admission_method")
    assert "(missing)" in beds.details["beds"]["group"].tolist()
    assert beds.headline["mean occupied"] == pytest.approx(everyone.headline["mean occupied"], rel=0.03)
    assert "every stay has a group" in beds.diagnostics().query("not passed")["check"].tolist()
    no_method = hospital.spells.copy()
    no_method.loc[no_method.index[::5], "admission_method"] = np.nan
    assert "every stay has a split" in run_beds(hospital, no_method, split="admission_method").diagnostics().query("not passed")["check"].tolist()
    with pytest.raises(ht.ColumnError, match="'admitted' is missing at rows"):
        run_beds(hospital, hospital.spells.assign(admitted=hospital.spells["admitted"].where(hospital.spells.index != 3)))


def test_beds_and_occupancy_label_the_same_midnight():
    # in on Monday morning, out on Tuesday morning: in a bed at 00:00 on Tuesday, in both tools
    days = pd.date_range("2026-01-05", periods=140, freq="D")  # 5 January 2026 is a Monday
    stays = pd.DataFrame({"admitted": days + pd.Timedelta(hours=9), "discharged": days + pd.Timedelta(days=1, hours=9)})
    seen = ht.occupancy(stays, period_start="2026-01-05").to_frame().set_index("time")["occupied"]
    assert seen["2026-01-05"] == 0 and seen["2026-01-06"] == 1
    end = pd.Timestamp("2026-05-25")  # the extract is taken at 00:00 on a Monday, the last arrival still in
    stays.loc[stays["discharged"] >= end, "discharged"] = pd.NaT
    ahead = ht.beds(stays, period_start="2026-01-05", period_end=end, start_from="current", horizon=7, runs=200, refits=0).to_frame()
    # the first simulated day is that Monday; its patients are counted at 00:00 on Tuesday
    assert ahead["time"].iloc[0] == pd.Timestamp("2026-05-26")
    assert ahead["time"].iloc[-1] == pd.Timestamp("2026-06-01")
    assert ahead["mean"].iloc[0] == pytest.approx(1.0, abs=0.25)  # one arrival a day, one night each


@pytest.mark.parametrize("freq, steps", [("D", 28), ("h", 672), ("W", 8)])
def test_forecast_works_on_exactly_the_minimum_history(freq, steps):
    # this used to raise IndexError: there were no past misses to set the interval from
    rows = steps * 7 if freq == "W" else steps  # a week needs all seven of its days to count as whole
    times = pd.date_range("2026-01-05", periods=rows, freq="h" if freq == "h" else "D")
    table = pd.DataFrame({"when": times, "value": 10.0 + np.arange(rows) % 7})
    result = ht.forecast(table, when="when", value="value", freq=freq, how="mean")
    ahead = result.to_frame().query("kind == 'forecast'")
    assert len(ahead) > 0 and ahead[["value", "lower", "upper"]].notna().all().all()
    assert (ahead["lower"] <= ahead["upper"]).all()
    assert result.diagnostics().query("not passed")["check"].tolist() == ["enough history to test the methods"]
    with pytest.raises(ht.ColumnError, match="need at least"):
        ht.forecast(table.iloc[: -7 if freq == "W" else -1], when="when", value="value", freq=freq, how="mean")


def test_forecast_never_uses_a_method_that_was_not_asked_for():
    # with too little history to backtest, asking for smoothing and regression used to return recent average
    days = pd.date_range("2026-01-05", periods=40, freq="D")
    table = pd.DataFrame({"day": days, "value": 20.0 + np.arange(40) % 7})
    for asked, expected in ((["smoothing", "regression"], "smoothing"), (["regression"], "regression"), ("default", "recent average")):
        result = ht.forecast(table, when="day", value="value", methods=asked)
        assert result.headline["method"] == expected
        detail = result.diagnostics().query("not passed")["detail"].iloc[0]
        assert f"{expected} was used untested" in detail
    pytest.importorskip("sklearn")
    with pytest.raises(ht.ColumnError, match="too little history for the 'boosting' method"):
        ht.forecast(table, when="day", value="value", methods=["boosting"])


def test_compare_reads_yes_no_text_and_does_not_mistake_two_numbers_for_a_share():
    rng = np.random.default_rng(0)
    readmitted = rng.random(400) < np.repeat([0.3, 0.1], 200)
    table = pd.DataFrame({"ward": np.repeat(["A", "B"], 200), "flag": np.where(readmitted, "Y", "N"), "nights": rng.choice([1, 2], 400)})
    share = ht.compare(table, "flag", "ward", reference="B").to_frame().iloc[0]
    assert share["measure"] == "share" and share["group value"] == pytest.approx(readmitted[:200].mean())
    all_no = ht.compare(table.assign(flag="N"), "flag", "ward").to_frame().iloc[0]
    assert all_no["group value"] == 0 and all_no["reference value"] == 0
    assert set(ht.compare(table, "nights", "ward", resamples=200).to_frame()["measure"]) == {"mean", "median"}


def test_compare_reads_numbers_stored_as_text():
    # 0.1.1 rejected these; a CSV read without types looks exactly like this
    rng = np.random.default_rng(0)
    nights = rng.integers(1, 9, 300)
    table = pd.DataFrame({"ward": np.repeat(["A", "B"], 150), "as_numbers": nights, "as_text": nights.astype(str)})
    from_text = ht.compare(table, "as_text", "ward", resamples=200).to_frame()
    from_numbers = ht.compare(table, "as_numbers", "ward", resamples=200).to_frame()
    assert set(from_text["measure"]) == {"mean", "median"}
    assert from_text.equals(from_numbers)
    padded = table.assign(as_text=" " + table["as_text"] + " ")
    padded.loc[::10, "as_text"] = "  "  # blank cells are missing, not text
    result = ht.compare(padded, "as_text", "ward", resamples=200)
    assert result.details["groups"]["rows"].sum() == 270
    assert any("30 rows with something missing" in line for line in result.assumptions)
    zero_one = ht.compare(table.assign(flag=(nights > 4).astype(int).astype(str)), "flag", "ward").to_frame()
    assert zero_one["measure"].tolist() == ["share"]
    with pytest.raises(ht.ColumnError, match="neither yes/no nor numbers"):
        ht.compare(table.assign(as_text=np.where(nights > 6, "many", table["as_text"])), "as_text", "ward")


def test_forecast_does_not_claim_a_backtest_it_did_not_run():
    days = pd.date_range("2026-01-05", periods=40, freq="D")
    short = ht.forecast(pd.DataFrame({"day": days, "value": 20.0 + np.arange(40) % 7}), when="day", value="value")
    about_interval = [line for line in short.assumptions if "interval" in line and "held at zero" not in line]
    assert len(about_interval) == 1
    assert "too little history for a backtest" in about_interval[0] and "likely too narrow" in about_interval[0]
    assert not any("in the backtest" in line for line in short.assumptions)
    days = pd.date_range("2026-01-05", periods=200, freq="D")
    enough = ht.forecast(pd.DataFrame({"day": days, "value": 20.0 + np.arange(200) % 7}), when="day", value="value")
    assert any("missed in the backtest" in line for line in enough.assumptions)


def test_blank_flag_cells_count_as_no(hospital):
    flags, empty = as_flags(pd.Series(["Y", "", "   ", None, "N", " y "]), "flag")
    assert flags.tolist() == [True, False, False, False, False, True] and empty == 3
    spells = hospital.spells
    short = (spells["discharged"] - spells["admitted"]) < pd.Timedelta(days=1.5)
    blanks = run_beds(hospital, spells.assign(flag=short.map({True: "Y", False: ""})), scenarios=[ht.Scenario("d", divert={"flag": 1.0})])
    as_bool = run_beds(hospital, spells.assign(flag=short), scenarios=[ht.Scenario("d", divert={"flag": 1.0})])
    assert blanks.details["scenarios"].equals(as_bool.details["scenarios"])
    assert any("treated as not flagged" in line for line in blanks.assumptions)
