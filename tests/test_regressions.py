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


# ---- found by review of 0.2.0 ------------------------------------------------------------------


@pytest.fixture(scope="module")
def thirty_night_stays():
    """A hospital where every finished stay lasted exactly 30 nights."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2026-01-01", periods=200, freq="D")
    admitted = days.repeat(rng.poisson(4, size=200)) + pd.Timedelta(hours=10)
    stays = pd.DataFrame({"admitted": admitted, "discharged": admitted + pd.Timedelta(days=30)})
    end = pd.Timestamp("2026-07-20")
    stays.loc[stays["discharged"] >= end, "discharged"] = pd.NaT
    return stays, dict(period_start="2026-01-01", period_end=end, runs=60, horizon=120)


def test_renaming_a_scenario_cannot_change_its_result(thirty_night_stays):
    # two long-stay caps that overlap: the second used to be judged on stays the first had already cut,
    # and which went first depended on the alphabetical order of their names
    stays, settings = thirty_night_stays

    def combined(first_name):
        return ht.Scenario.combine("both", ht.Scenario(first_name, long_stay=(21, 14, 1.0)), ht.Scenario("B", long_stay=(28, 7, 1.0)))

    results = [ht.beds(stays, refits=0, scenarios=[combined(name)], **settings).details["scenarios"] for name in ("A", "C")]
    assert results[0].equals(results[1])
    both = results[0].set_index("scenario")
    # every stay is 30 nights, so both caps apply to everyone and the stricter one (7 nights) wins
    assert both.loc["both", "mean occupied"] == pytest.approx(both.loc["baseline", "mean occupied"] * 7 / 30, rel=0.05)
    alone = ht.beds(stays, refits=0, scenarios=[ht.Scenario("seven", long_stay=(28, 7, 1.0))], **settings).details["scenarios"].set_index("scenario")
    assert both.loc["both", "mean occupied"] == alone.loc["seven", "mean occupied"]
    # renaming a single scenario changes nothing either
    one, other = (
        ht.beds(stays, refits=0, scenarios=[ht.Scenario(name, stay=0.8, divert={"flag": 0.3})], **settings).details["scenarios"]
        for stays in [stays.assign(flag=np.arange(len(stays)) % 2 == 0)]
        for name in ("alpha", "omega")
    )
    assert one.drop(columns="scenario").equals(other.drop(columns="scenario"))


def test_refits_do_not_change_who_is_in_hospital_today(thirty_night_stays):
    # the patients in a bed now are known; refits used to reshuffle them away, giving ranges like 16 to 257
    stays, settings = thirty_night_stays
    in_hospital = int(stays["discharged"].isna().sum())
    result = ht.beds(stays, start_from="current", refits=20, **{**settings, "horizon": 2})
    ranges = result.details["ranges"].iloc[-1]
    core = result.headline["core beds (enough on 85% of nights)"]
    assert abs(core - in_hospital) <= 8
    assert ranges["core beds low"] >= in_hospital - 10 and ranges["core beds high"] <= in_hospital + 10
    assert ranges["core beds low"] <= core <= ranges["core beds high"]
    assert any("are the same in every refit" in line for line in result.assumptions)


@pytest.mark.parametrize("name", ["finished", "day", "nights", "group", "kind", "start", "end", "split", "value"])
def test_a_flag_may_have_any_name(thirty_night_stays, name):
    # a flag called "finished" used to overwrite the tool's own column of that name and empty the hospital
    stays, settings = thirty_night_stays
    nobody = ht.beds(stays.assign(**{name: False}), refits=0, scenarios=[ht.Scenario("divert", divert={name: 1.0})], **settings)
    compared = nobody.details["scenarios"].set_index("scenario")
    assert compared.loc["divert", "mean occupied"] == compared.loc["baseline", "mean occupied"]
    everybody = ht.beds(stays.assign(**{name: True}), refits=0, scenarios=[ht.Scenario("divert", divert={name: 1.0})], **settings)
    assert everybody.details["scenarios"].set_index("scenario").loc["divert", "mean occupied"] == 0


@pytest.mark.parametrize("name", ["group", "outcome"])
def test_an_adjustment_column_may_have_any_name(hospital, name):
    # the same fault in compare: adjusting for a column called "group" overwrote the groups being compared
    spells = hospital.spells
    expected = ht.compare(spells.assign(band=spells["age"] // 20), "age", "ward_group", adjust="band", resamples=200)
    got = ht.compare(spells.assign(**{name: spells["age"] // 20}), "age", "ward_group", adjust=name, resamples=200)
    pd.testing.assert_frame_equal(got.to_frame(), expected.to_frame())


def test_a_change_that_affects_nobody_changes_nothing(hospital):
    # such a change used to use up random numbers, which shifted the draws for patients already in hospital
    spells = hospital.spells.assign(never=False)
    scenarios = [
        ht.Scenario("starts next year", stay=0.5, admissions=2.0, long_stay=(2, 1, 1.0), starts=hospital.end + pd.Timedelta(days=365)),
        ht.Scenario("nobody is eligible", divert={"never": 1.0}),
        ht.Scenario("no stay is that long", long_stay=(5000, 1, 1.0)),
        ht.Scenario("another ward", stay=0.5, groups="Surgical"),
    ]
    for start_from, horizon in (("current", 2), ("steady", 60)):
        result = ht.beds(
            spells, group="ward_group", split="admission_method", period_start=hospital.start, period_end=hospital.end,
            start_from=start_from, horizon=horizon, runs=60, refits=0, scenarios=scenarios,
        )
        compared = result.details["scenarios"].drop(columns=["core beds saved", "escalation beds saved"])
        base = compared[compared["scenario"] == "baseline"].drop(columns="scenario").reset_index(drop=True)
        for name in ("starts next year", "nobody is eligible", "no stay is that long"):
            assert compared[compared["scenario"] == name].drop(columns="scenario").reset_index(drop=True).equals(base), (start_from, name)
        other = compared[compared["scenario"] == "another ward"].set_index("group")
        for ward in ("Medical", "Elderly care"):  # a change to one ward leaves the others exactly as they were
            assert other.loc[ward].drop("scenario").tolist() == base.set_index("group").loc[ward].tolist()
        assert other.loc["Surgical", "mean occupied"] < base.set_index("group").loc["Surgical", "mean occupied"]


def test_refits_survive_activity_bunched_into_one_week(monkeypatch):
    # a reshuffled copy can contain no admissions at all; that used to end the whole run with a misleading error
    days = pd.date_range("2026-03-02", periods=7, freq="D")
    admitted = days.repeat(10) + pd.Timedelta(hours=9)
    stays = pd.DataFrame({"admitted": admitted, "discharged": admitted + pd.Timedelta(days=3)})
    settings = dict(period_start="2026-01-05", period_end="2026-05-25", runs=30, horizon=30)
    plain = ht.beds(stays, refits=0, **settings)
    ranged = ht.beds(stays, refits=20, **settings)
    for key, value in plain.headline.items():
        assert ranged.headline[key] == value  # the answer itself does not depend on refits
    usable = ranged.diagnostics().set_index("check").loc["a range could be given for the bed numbers"]
    assert usable["passed"] and "of 20 reshuffled copies" in usable["detail"]
    # and when too few copies can be fitted, the answer is still given, with a failed check instead of a range
    import sys

    module = sys.modules["hospitools.beds"]
    monkeypatch.setattr(module, "_resample", lambda data, begin, finish, rng: data[data["day"] < begin])
    none_usable = ht.beds(stays, refits=20, **settings)
    assert none_usable.headline == plain.headline and "ranges" not in none_usable.details
    assert none_usable.diagnostics().query("not passed")["check"].tolist() == ["a range could be given for the bed numbers"]
    assert any("only 0 of 20" in line for line in none_usable.assumptions)


def test_refit_ranges_do_not_count_simulation_noise_as_uncertainty():
    # identical weeks reshuffled are still identical, so the range should all but vanish (it was 99 to 107)
    days = pd.date_range("2026-01-05", periods=140, freq="D")
    admitted = days.repeat(20) + pd.Timedelta(hours=9)
    nights = pd.to_timedelta(np.tile(np.arange(1, 6), len(admitted) // 5), unit="D")
    stays = pd.DataFrame({"admitted": admitted, "discharged": admitted + nights})
    stays.loc[stays["discharged"] >= pd.Timestamp("2026-05-25"), "discharged"] = pd.NaT
    result = ht.beds(stays, period_start="2026-01-05", period_end="2026-05-25", horizon=120)
    ranges = result.details["ranges"].iloc[-1]
    assert ranges["core beds high"] - ranges["core beds low"] <= 2
    assert ranges["core beds low"] <= result.headline["core beds (enough on 85% of nights)"] <= ranges["core beds high"]
    assert any("Use refits=100 before relying on a range" in line for line in result.assumptions)
