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


# ---- found by review of 0.2.1 ------------------------------------------------------------------


def with_a_ward_that_admits_nobody(finished_earlier: bool):
    """Medical patients arriving daily, plus a rehabilitation ward whose patients all came in before the period."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2026-01-01", periods=200, freq="D")
    end = pd.Timestamp("2026-07-20")
    admitted = days.repeat(rng.poisson(5, size=200)) + pd.Timedelta(hours=10)
    medical = pd.DataFrame({"admitted": admitted, "discharged": admitted + pd.Timedelta(days=15), "ward": "Medical"})
    medical.loc[medical["discharged"] >= end, "discharged"] = pd.NaT
    long_ago = pd.date_range("2025-09-01", periods=12, freq="D") + pd.Timedelta(hours=11)
    rehab = pd.DataFrame({"admitted": long_ago, "discharged": pd.NaT, "ward": "Rehabilitation"})
    parts = [medical, rehab]
    if finished_earlier:  # two more who came in before the period and went home during it
        earlier = pd.DataFrame({"admitted": pd.to_datetime(["2025-10-01 09:00", "2025-10-05 09:00"]), "ward": "Rehabilitation"})
        parts.append(earlier.assign(discharged=earlier["admitted"] + pd.to_timedelta([140, 190], unit="D")))
    stays = pd.concat(parts, ignore_index=True)
    return stays, int(medical["discharged"].isna().sum()), dict(period_start="2026-01-01", period_end=end)


@pytest.mark.parametrize("finished_earlier", [False, True])
def test_patients_in_a_ward_that_admitted_nobody_are_still_counted(finished_earlier):
    # streams were built from admissions inside the period, so 12 long-stay patients vanished with every check passing
    stays, medical_in, period = with_a_ward_that_admits_nobody(finished_earlier)
    result = ht.beds(stays, group="ward", start_from="current", horizon=2, runs=100, refits=4, **period)
    first_night = result.to_frame().set_index(["group", "time"])["mean"].xs(pd.Timestamp("2026-07-21"), level="time")
    # nothing to learn from, or only two earlier stays that were both shorter than these already are: they all stay
    assert first_night["Rehabilitation"] == 12
    assert first_night["all"] == pytest.approx(medical_in + 12, abs=6)  # everyone in hospital today is there
    streams = result.details["streams"].set_index("group")
    assert streams.loc["Rehabilitation", "still in hospital"] == 12 and streams.loc["Rehabilitation", "admissions per day"] == 0
    failed = result.diagnostics().query("not passed").set_index("check")["detail"]
    assert list(failed.index) == ["every group with patients in hospital admitted someone during the period"]
    assert "12 in 'Rehabilitation'" in failed.iloc[0]
    assert "kept in a bed throughout" in failed.iloc[0]
    ranges = result.details["ranges"].set_index("group")
    assert ranges.loc["Rehabilitation", "core beds low"] == 12  # and they are there in every refit too
    # a planning year has no admissions to simulate for that ward, and says so instead of passing quietly
    planning = ht.beds(stays, group="ward", horizon=60, runs=60, refits=0, **period)
    assert planning.details["beds"].set_index("group").loc["Rehabilitation", "mean occupied"] == 0
    assert "a planning-year answer leaves them out" in planning.diagnostics().query("not passed")["detail"].iloc[0]


def test_a_refit_range_is_the_answer_plus_how_far_the_refits_moved():
    # the range used to be stretched to take in the answer whenever the answer fell outside it
    days = pd.date_range("2026-01-05", periods=140, freq="D")
    admitted = days.repeat(20) + pd.Timedelta(hours=9)
    nights = pd.to_timedelta(np.tile(np.arange(1, 6), len(admitted) // 5), unit="D")
    stays = pd.DataFrame({"admitted": admitted, "discharged": admitted + nights})
    stays.loc[stays["discharged"] >= pd.Timestamp("2026-05-25"), "discharged"] = pd.NaT
    result = ht.beds(stays, period_start="2026-01-05", period_end="2026-05-25", horizon=120)
    ranges = result.details["ranges"].iloc[-1]
    core = result.headline["core beds (enough on 85% of nights)"]
    # twenty identical weeks reshuffled are all but identical, so the refits barely move and the range hugs the answer
    assert ranges["core beds low"] <= core <= ranges["core beds high"] and ranges["core beds high"] - ranges["core beds low"] <= 2
    assert "the bed numbers sit inside their own ranges" in result.diagnostics().query("passed")["check"].tolist()
    assert any("cancels most of the simulation noise, though not all of it" in line for line in result.assumptions)
    # when the refits all land on one side of the answer, the range is reported as it is and a check fails
    import sys

    module = sys.modules["hospitools.beds"]
    original = module._resample

    def shifted(data, begin, finish, rng):  # every reshuffled copy loses a quarter of its admissions
        copy = original(data, begin, finish, rng)
        return copy[np.arange(len(copy)) % 4 != 0]

    module._resample = shifted
    try:
        lopsided = ht.beds(stays, period_start="2026-01-05", period_end="2026-05-25", horizon=120)
    finally:
        module._resample = original
    low_side = lopsided.details["ranges"].iloc[-1]
    assert low_side["core beds high"] < lopsided.headline["core beds (enough on 85% of nights)"]  # not stretched to fit
    failed = lopsided.diagnostics().query("not passed")
    assert failed["check"].tolist() == ["the bed numbers sit inside their own ranges"]
    assert "does not contain it" in failed["detail"].iloc[0]


def test_a_scenario_that_cannot_reach_the_period_changes_nothing_not_even_the_warm_up(hospital):
    # a change starting a year later lengthened the warm-up, which shifted every random draw and so the baseline
    settings = dict(split="admission_method", period_start=hospital.start, period_end=hospital.end, horizon=7, runs=80, refits=0)
    alone = ht.beds(hospital.spells, **settings)
    later = ht.Scenario("longer stays next year", stay=1.2, starts=hospital.end + pd.Timedelta(days=365))
    with_later = ht.beds(hospital.spells, scenarios=[later], **settings)
    assert with_later.headline == alone.headline
    assert with_later.to_frame().equals(alone.to_frame())
    warm_up = [line for line in alone.assumptions if "nights first" in line]
    assert warm_up == [line for line in with_later.assumptions if "nights first" in line]
    compared = with_later.details["scenarios"].set_index("scenario")
    assert compared.loc["longer stays next year"].tolist() == compared.loc["baseline"].tolist()
    # and a change that does reach the period, and needs a longer warm-up, still leaves the baseline exactly as it was
    now = ht.Scenario("longer stays now", stay=1.5)
    with_now = ht.beds(hospital.spells, scenarios=[now], **settings)
    assert [line for line in with_now.assumptions if "nights first" in line] != warm_up  # the warm-up did grow
    assert with_now.headline == alone.headline and with_now.to_frame().equals(alone.to_frame())
    grown = with_now.details["scenarios"].set_index("scenario")
    assert grown.loc["longer stays now", "mean occupied"] > grown.loc["baseline", "mean occupied"]


def test_a_longer_warm_up_cannot_change_the_nights_that_follow_even_with_surges(hospital):
    import sys

    module = sys.modules["hospitools.beds"]
    short = module._surge_paths(5, 50, 0.9, 0.1, np.random.default_rng(3))
    long = module._surge_paths(5, 80, 0.9, 0.1, np.random.default_rng(3))
    assert np.array_equal(long[:, -50:], short)  # the extra nights are added in front, and nothing else moves
    assert np.exp(0.1 * 3) > long.max() and long.mean() == pytest.approx(1, abs=0.05)

    data, begin, finish, _, _ = module._prepare(hospital.spells, "admitted", "discharged", "ward_group", "admission_method", [], hospital.start, hospital.end)
    model = module._fit(data, begin, finish, [])
    model.surges = {kind: (0.9, 0.1) for kind in model.surges}  # a hospital with busy and quiet spells
    longest = max(int(s.pool.nights.max()) for s in model.streams)
    baseline = module.BASELINE
    enough = module._simulate(model, baseline, 30, 20, 7, longest + 1)
    more = module._simulate(model, baseline, 30, 20, 7, longest + 90)
    for group in enough:
        assert np.array_equal(enough[group], more[group])


# ---- found by review of 0.2.2 ------------------------------------------------------------------


def long_stay_ward(extra_rows=None, admitted="2025-08-01 11:00"):
    """Medical patients arriving daily, plus 12 rehabilitation patients who have each been in for months."""
    stays, medical_in, period = with_a_ward_that_admits_nobody(finished_earlier=False)
    stays = stays[stays["ward"] == "Medical"]
    rehab = pd.DataFrame({"admitted": pd.Timestamp(admitted), "discharged": pd.NaT, "ward": ["Rehabilitation"] * 12})
    return pd.concat([stays, rehab] + ([extra_rows] if extra_rows is not None else []), ignore_index=True), period


def rehab_occupancy(stays, period, **kwargs):
    result = ht.beds(stays, group="ward", start_from="current", horizon=28, runs=100, refits=0, **period, **kwargs)
    return result, result.to_frame().query("group == 'Rehabilitation'")["mean"]


@pytest.mark.parametrize("admitted", ["2025-08-01 11:00", "2026-02-20 11:00"])  # before the period, and inside it
def test_one_short_stay_in_the_past_does_not_send_long_stay_patients_home(admitted):
    # a single finished six-night stay switched on "learn from history", and all 12 patients left at once
    six_nights = pd.DataFrame({"admitted": [pd.Timestamp("2025-12-28 09:00")], "discharged": [pd.Timestamp("2026-01-03 09:00")], "ward": "Rehabilitation"})
    for extra in (None, six_nights):
        stays, period = long_stay_ward(extra, admitted)
        result, occupied = rehab_occupancy(stays, period)
        assert occupied.iloc[0] >= 12 and occupied.min() >= 12  # all twelve are still there on every night
        assert any("12 of them have already stayed longer than all but a handful" in line for line in result.assumptions)


def test_enough_longer_stays_in_the_past_are_learned_from():
    # the fallback is for too little evidence, not for every long-stay ward
    earlier = pd.DataFrame({"admitted": pd.Timestamp("2025-01-10 09:00"), "ward": ["Rehabilitation"] * 8})
    earlier["discharged"] = earlier["admitted"] + pd.to_timedelta([375, 380, 385, 390, 395, 400, 405, 410], unit="D")
    stays, period = long_stay_ward(earlier)
    result, occupied = rehab_occupancy(stays, period)
    # they go home over the month, as the earlier ones did: about a quarter have gone by the end of it
    assert 10 < occupied.iloc[0] <= 12 and occupied.iloc[-1] < occupied.iloc[0] - 2
    assert not any("handful" in line for line in result.assumptions)


def test_a_stay_of_unknown_length_cannot_be_shortened_by_a_scenario():
    # the placeholder "stays throughout" was being cut by 20%, inventing a saving of 2.6 beds
    stays, period = long_stay_ward()
    result, _ = rehab_occupancy(stays, period, scenarios=[ht.Scenario("20% shorter stays", stay=0.8)])
    compared = result.details["scenarios"].set_index(["scenario", "group"])["mean occupied"]
    assert compared[("20% shorter stays", "Rehabilitation")] == compared[("baseline", "Rehabilitation")] == 12
    assert compared[("20% shorter stays", "Medical")] < compared[("baseline", "Medical")]  # where stays are known, it still works
    assert any("no scenario shortens their stays" in line for line in result.assumptions)


def test_the_longest_stayers_of_an_ordinary_ward_are_kept_too(hospital):
    # the same rule everywhere: someone in longer than nearly every finished stay used to be sent home next day
    spells = hospital.spells
    result = ht.beds(spells, split="admission_method", period_start=hospital.start, period_end=hospital.end,
                     start_from="current", horizon=14, runs=60, refits=0)
    kept = [line for line in result.assumptions if "handful" in line]
    assert len(kept) == 1 and int(kept[0].split()[0]) <= 12  # a few people, not a ward
    assert result.ok


# ---- found in 0.3.0 --------------------------------------------------------------------------


def fitted(hospital):
    import sys

    module = sys.modules["hospitools.beds"]
    data, begin, finish, _, _ = module._prepare(
        hospital.spells, "admitted", "discharged", None, "admission_method", [], hospital.start, hospital.end
    )
    return module, module._fit(data, begin, finish, [])


def simulated(module, model, scenario, horizon=28, runs=60):
    warm = module._warm_up(model, [scenario], "steady", horizon)
    baseline = module._simulate(model, module.BASELINE, horizon, runs, 0, warm)["all"]
    return baseline, module._simulate(model, scenario, horizon, runs, 0, warm)["all"]


@pytest.mark.parametrize("admissions", [1.03, 1.5, 0.9, 0.0])
def test_a_change_to_admissions_leaves_every_earlier_night_exactly_as_it_was(hospital, admissions):
    # Arrivals used to be drawn again at the changed rate. That used the random numbers up differently, so a 3%
    # rise on the last night gave every earlier night different patients, and the "saving" was noise: more
    # admissions were reported as releasing beds in two refits out of three.
    module, model = fitted(hospital)
    late = ht.Scenario("late", admissions=admissions, starts=hospital.end + pd.Timedelta(days=27))
    baseline, changed = simulated(module, model, late)
    assert (baseline[:, :27] == changed[:, :27]).all()
    assert (changed[:, 27] >= baseline[:, 27]).all() if admissions > 1 else (changed[:, 27] <= baseline[:, 27]).all()
    assert (changed[:, 27] != baseline[:, 27]).any()


def test_more_admissions_starting_late_are_never_reported_as_saving_beds(hospital):
    late = ht.Scenario("3% more on the last night", admissions=1.03, starts=hospital.end + pd.Timedelta(days=27))
    result = ht.beds(hospital.spells, split="admission_method", horizon=28, scenarios=[late], runs=120, refits=20,
                     period_start=hospital.start, period_end=hospital.end)
    row = result.details["scenarios"].iloc[-1]
    assert row["core beds saved"] <= 0 and row["core beds saved high"] <= 0 and row["escalation beds saved high"] <= 0
    assert row[[c for c in row.index if c.startswith("refits saving at least")]].eq(0).all()


def test_a_scenario_keeps_the_baseline_patients_and_only_adds_or_leaves_some_out(hospital):
    # with the same patients underneath, more admissions can only add to any night and fewer can only take away,
    # and a deeper cut leaves out everyone a shallower one does
    module, model = fitted(hospital)
    baseline, more = simulated(module, model, ht.Scenario("more", admissions=1.1))
    _, fewer = simulated(module, model, ht.Scenario("fewer", admissions=0.9))
    _, far_fewer = simulated(module, model, ht.Scenario("far fewer", admissions=0.7))
    assert (more >= baseline).all() and (fewer <= baseline).all() and (far_fewer <= fewer).all()


@pytest.mark.parametrize("admissions", [1.2, 0.7])
def test_a_change_to_admissions_still_changes_occupancy_by_the_right_amount(hospital, admissions):
    module, model = fitted(hospital)
    baseline, changed = simulated(module, model, ht.Scenario("changed", admissions=admissions), horizon=120, runs=200)
    assert changed.mean() / baseline.mean() == pytest.approx(admissions, rel=0.01)


def test_admission_changes_that_overlap_multiply_and_a_fall_then_a_rise_can_both_hold(hospital):
    module, model = fitted(hospital)
    rise = ht.Scenario("rise", admissions=1.25)
    fall = ht.Scenario("fall", admissions=0.8)
    baseline, both = simulated(module, model, ht.Scenario.combine("both", rise, fall))
    assert (both == baseline).all()  # 1.25 x 0.8 is no change at all
    first = ht.Scenario("fall first", admissions=0.8, ends=hospital.end + pd.Timedelta(days=14))
    then = ht.Scenario("then rise", admissions=1.2, starts=hospital.end + pd.Timedelta(days=14))
    baseline, mixed = simulated(module, model, ht.Scenario.combine("fall then rise", first, then))
    assert mixed[:, :14].mean() < baseline[:, :14].mean() and mixed[:, 27].mean() > mixed[:, 13].mean()


def refit_tables(hospital, monkeypatch, **kwargs):
    """Run beds and keep the whole-hospital bed numbers of every simulation it made, in order."""
    import sys

    module = sys.modules["hospitools.beds"]
    tables, original = [], module._bed_table

    def remember(by_group, cover):
        out = original(by_group, cover)
        tables.append(out[0].set_index("group").loc["all"])
        return out

    monkeypatch.setattr(module, "_bed_table", remember)
    result = ht.beds(hospital.spells, split="admission_method", period_start=hospital.start, period_end=hospital.end, **kwargs)
    return result, tables


def test_a_saving_and_its_range_are_the_refits_as_they_came_out(hospital, monkeypatch):
    # The share was once counted, and the range built, after moving the refits to centre on the main estimate.
    # First that was done under a name that promised a plain count (80% reported where 95% of refits reached the
    # target); then, kept as a second figure, it reported savings that no refit showed.
    scenario = ht.Scenario("stays 5% shorter", stay=0.95)
    result, tables = refit_tables(hospital, monkeypatch, scenarios=[scenario], runs=120, refits=20, target_saving=4)
    refits = tables[4:]  # after the main estimate (three tables) and the like-for-like baseline
    assert len(refits) == 40
    row = result.details["scenarios"].iloc[-1]
    for figure in ("core beds", "escalation beds"):
        saved = np.array([without[figure] - with_it[figure] for without, with_it in zip(refits[::2], refits[1::2])])
        assert row[f"refits saving at least 4 {figure}"] == pytest.approx(np.mean(saved >= 4), abs=0.005)
        low, high = np.round(np.quantile(saved, [0.025, 0.975]))
        assert (row[f"{figure} saved low"], row[f"{figure} saved high"]) == (low, high)
    assert not [c for c in result.details["scenarios"].columns if "centred" in c]
    assert any("exactly as the refits came out" in line and "plain count" in line for line in result.assumptions)


@pytest.mark.parametrize("seed", [4, 5, 14, 27, 29, 36])
def test_a_rise_in_admissions_is_never_given_a_range_that_reaches_a_saving(seed):
    # In 0.3.1 each of these small hospitals reported that 10% more admissions on the last night could save a
    # bed: a range of "1 to 1" in one of them, with every refit said to save one. No refit had. The main estimate
    # and its low-run counterpart differed by one bed through chance, and centring added that bed to every refit.
    small = ht.synthetic.make_hospital(seed=seed, days=200, scale=0.2)
    late = ht.Scenario("late", admissions=1.10, starts=small.end + pd.Timedelta(days=27))
    result = ht.beds(small.spells, split="admission_method", horizon=28, scenarios=[late], runs=120, refits=10,
                     period_start=small.start, period_end=small.end)
    row = result.details["scenarios"].iloc[-1]
    assert row["core beds saved"] <= 0 and row["core beds saved high"] <= 0 and row["escalation beds saved high"] <= 0
    assert row["refits saving at least 1 core beds"] == 0 and row["refits saving at least 1 escalation beds"] == 0
    assert {c.name: c.passed for c in result.checks}["every saving goes the way it must"] is True


def test_which_way_a_scenario_can_move_beds():
    import sys

    direction = sys.modules["hospitools.beds"]._direction
    frees = [ht.Scenario("a", admissions=0.9), ht.Scenario("b", stay=0.9), ht.Scenario("c", divert={"x": 0.5}),
             ht.Scenario("d", long_stay=(21, 14, 0.5)), ht.Scenario.combine("e", ht.Scenario("f", stay=0.9), ht.Scenario("g", admissions=0.95))]
    costs = [ht.Scenario("a", admissions=1.1), ht.Scenario("b", stay=1.1), ht.Scenario("c", admissions=1.1, stay=1.2)]
    either = [ht.Scenario("a", admissions=1.1, stay=0.9), ht.Scenario.combine("b", ht.Scenario("c", admissions=1.03), ht.Scenario("d", divert={"x": 1.0}))]
    assert [direction(s) for s in frees] == ["frees beds"] * 5
    assert [direction(s) for s in costs] == ["costs beds"] * 3
    assert [direction(s) for s in either] == [None, None]


def test_a_saving_with_a_sign_it_cannot_have_fails_a_check(hospital, monkeypatch):
    import sys

    module = sys.modules["hospitools.beds"]
    scenarios = [ht.Scenario("shorter", stay=0.9), ht.Scenario("more", admissions=1.05)]
    kwargs = dict(split="admission_method", scenarios=scenarios, runs=60, refits=4, period_start=hospital.start, period_end=hospital.end)
    result = ht.beds(hospital.spells, **kwargs)
    passed = {c.name: c.passed for c in result.checks}
    assert passed["every saving goes the way it must"] is True and passed["each saving agrees with its own range"] is True
    # a scenario that could go either way is not judged, and with none that can be, there is no check
    mixed = ht.beds(hospital.spells, **(kwargs | {"scenarios": [ht.Scenario("both", admissions=1.05, stay=0.9)]}))
    assert "every saving goes the way it must" not in {c.name for c in mixed.checks}
    # had the simulation lost track of which patients are whose, some saving would come out the wrong way round;
    # stand in for that fault by telling the check that shorter stays can only cost beds
    monkeypatch.setattr(module, "_direction", lambda scenario: "costs beds")
    broken = ht.beds(hospital.spells, **kwargs)
    check = {c.name: c for c in broken.checks}["every saving goes the way it must"]
    assert check.passed is False and "shorter" in check.detail and "more" not in check.detail.split(":")[0]
    assert not broken.ok


def test_arguments_given_by_position_still_mean_what_they_meant(hospital):
    # target_saving was added in the middle of the arguments, so a call that gave runs and seed by position
    # ran with the seed as the number of runs
    result = ht.beds(hospital.spells, "admitted", "discharged", None, "admission_method", 28, "steady", (0.85, 0.95),
                     (), 0, 100, 42, hospital.start, hospital.end)
    assert result.settings["runs"] == 100 and result.settings["seed"] == 42 and result.settings["target_saving"] == 1


@pytest.mark.parametrize(
    "tool, order",
    [
        (ht.occupancy, ["table", "start", "end", "group", "freq", "period_start", "capacity", "full_at"]),
        (ht.spc, ["table", "when", "value", "how", "freq", "baseline", "changes", "better", "run", "name", "period_start", "period_end",
                  "denominator", "per", "chart"]),
        (ht.event_times, ["table", "start", "end", "group", "unit", "at", "level", "period_end"]),
        (ht.queue, ["arrivals", "service", "servers", "within", "target"]),
        (ht.forecast, ["table", "when", "value", "how", "freq", "horizon", "level", "methods", "holidays", "under_cost",
                       "name", "period_start", "period_end", "drivers", "drivers_when", "changes", "group", "total"]),
        (ht.ed, ["table", "start", "end", "group", "seen", "staff", "minutes", "target", "scenarios", "weeks", "refits", "seed", "period_start", "period_end"]),
        (ht.beds, ["table", "start", "end", "group", "split", "horizon", "start_from", "cover", "scenarios", "refits",
                   "runs", "seed", "period_start", "period_end", "target_saving", "daytime"]),
        (ht.compare, ["table", "outcome", "group", "reference", "adjust", "level", "resamples", "seed"]),
        (ht.impact, ["table", "when", "change", "value", "how", "freq", "level", "settle", "holidays", "name", "period_start",
                     "period_end", "drivers", "drivers_when"]),
        (ht.trajectory, ["table", "when", "target", "by", "direction", "value", "how", "freq", "window", "level", "methods",
                         "holidays", "name", "period_start", "period_end", "drivers", "drivers_when"]),
        (ht.data_quality, ["table", "start", "end", "id", "person", "group", "value", "period_start", "period_end"]),
        (ht.waiting_list, ["table", "start", "end", "clock_start", "outcome", "treated", "priority", "urgent_first", "group", "thresholds", "weeks",
                           "history", "order", "target", "over", "within", "by", "confidence", "scenarios", "level", "runs", "seed", "period_end",
                           "booked", "available_from", "booked_in_activity"]),
        (ht.sessions, ["table", "session", "start", "end", "session_start", "session_end", "procedure", "surgeon", "planned", "risk", "session_length",
                       "needed", "scenarios", "level", "runs", "seed", "outcome", "completed", "absent", "deferred", "absent_rate", "extra", "late_finish",
                       "gap_minutes", "overrun_cost", "unused_cost", "session_cost"]),
        (ht.waiting_list_counts, ["table", "when", "additions", "treatments", "snapshot", "weeks_waited", "waiting", "removals", "thresholds", "weeks",
                                  "target", "over", "within", "by", "confidence", "scenarios", "level", "runs", "seed", "period_end"]),
    ],
)
def test_a_new_argument_only_ever_goes_at_the_end(tool, order):
    # add to the end of these lists, never the middle: anything else silently changes what existing calls mean
    import inspect

    assert list(inspect.signature(tool).parameters)[: len(order)] == order


def test_compare_records_the_resamples_each_figure_really_used(hospital):
    spells = hospital.spells.dropna(subset=["discharged"]).copy()
    spells["nights"] = (spells["discharged"].dt.normalize() - spells["admitted"].dt.normalize()).dt.days
    result = ht.compare(spells, outcome="nights", group="ward_group", adjust=["admission_method"], resamples=2000)
    assert result.settings["resamples"] == 2000
    assert result.settings["resamples used for means and medians"] == 2000
    assert result.settings["resamples used for adjusted differences"] == 500
    assert any("redrawing the data 500 times" in line for line in result.assumptions)
    plain = ht.compare(spells, outcome="nights", group="ward_group", resamples=300)
    assert "resamples used for adjusted differences" not in plain.settings


def test_a_holiday_calendar_of_your_own_is_recorded_date_by_date(hospital, tmp_path):
    own = {"closure": ["2026-08-31", "2026-05-25"], "audit day": [pd.Timestamp("2026-03-02")]}
    result = ht.forecast(hospital.spells, when="admitted", horizon=14, methods=["recent average"], holidays=own,
                         period_end=hospital.end)
    assert result.settings["holiday dates: closure"] == "2026-05-25, 2026-08-31"
    assert result.settings["holiday dates: audit day"] == "2026-03-02"
    pytest.importorskip("openpyxl")
    result.to_excel(tmp_path / "forecast.xlsx")
    saved = pd.read_excel(tmp_path / "forecast.xlsx", sheet_name="Parameters").set_index("setting")["value"]
    assert saved["holiday dates: closure"] == "2026-05-25, 2026-08-31"
    named = ht.forecast(hospital.spells, when="admitted", horizon=14, methods=["recent average"], holidays="england",
                        period_end=hospital.end)
    assert named.settings["holidays"] == "england" and not [k for k in named.settings if k.startswith("holiday dates")]


@pytest.mark.parametrize("nothing", [[], (), set()])
def test_a_scenario_for_no_groups_is_refused(nothing):
    # an empty list was documented as "all groups" and quietly changed nothing
    with pytest.raises(ValueError, match="groups is empty"):
        ht.Scenario("for nobody", stay=0.9, groups=nothing)


# ---- found while building 0.4.1 ---------------------------------------------------------------


def test_a_measurement_with_no_rows_inside_the_period_is_refused_not_crashed_on():
    # every row before period_start left a series of nothing, and choosing a method then failed with StopIteration
    days = pd.date_range("2025-01-01", periods=10, freq="D")
    table = pd.DataFrame({"day": days, "value": np.arange(10.0)})
    with pytest.raises(ht.ColumnError, match="nothing to forecast"):
        ht.forecast(table, "day", "value", how="mean", horizon=14, period_start="2025-03-01", period_end="2025-09-01")


# ---- found in 0.4.1 --------------------------------------------------------------------------


def test_event_times_says_nothing_beyond_the_time_people_were_followed_for():
    # 60 finished after a day and 40 were still waiting at 14 days: "40% still waiting after a year" was reported,
    # with a range and every check passed, by carrying the curve's last value on for ever
    began = pd.Timestamp("2026-01-01")
    table = pd.DataFrame({"start": [began] * 100, "end": [began + pd.Timedelta(days=1)] * 60 + [pd.NaT] * 40})
    result = ht.event_times(table, "start", "end", at=[7, 365], period_end=began + pd.Timedelta(days=14))
    assert result.headline["share longer than 7 days"] == pytest.approx(0.4)
    row = result.details["summary"].iloc[-1]
    assert np.isnan(result.headline["share longer than 365 days"])
    assert np.isnan(row["share longer than 365 days low"]) and np.isnan(row["share longer than 365 days high"])
    check = {c.name: c for c in result.checks}["every time asked about is within the time people were followed for"]
    assert check.passed is False and "365 days" in check.detail and "at most 14" in check.detail and not result.ok
    # when everyone has finished, the curve has reached zero and stays there: that is known
    done = table.assign(end=began + pd.Timedelta(days=1))
    finished = ht.event_times(done, "start", "end", at=[365], period_end=began + pd.Timedelta(days=14))
    assert finished.headline["share longer than 365 days"] == 0 and finished.ok


def test_event_times_judges_each_group_by_its_own_follow_up():
    began = pd.Timestamp("2026-01-01")
    short = pd.DataFrame({"start": [began + pd.Timedelta(days=80)] * 50, "end": [began + pd.Timedelta(days=82)] * 30 + [pd.NaT] * 20, "team": "new"})
    long = pd.DataFrame({"start": [began] * 50, "end": [began + pd.Timedelta(days=5)] * 30 + [pd.NaT] * 20, "team": "old"})
    result = ht.event_times(pd.concat([short, long]), "start", "end", group="team", at=[30], period_end=began + pd.Timedelta(days=90))
    summary = result.details["summary"].set_index("group")
    assert np.isnan(summary.loc["new", "share longer than 30 days"]) and summary.loc["old", "share longer than 30 days"] == pytest.approx(0.4)
    assert not np.isnan(summary.loc["all", "share longer than 30 days"])
    detail = {c.name: c.detail for c in result.checks}["every time asked about is within the time people were followed for"]
    assert "'new'" in detail and "'old'" not in detail


def test_a_ward_over_its_own_beds_is_not_hidden_by_the_whole():
    # ward A at 120% and ward B at 10% is a hospital at 65%: the check looked at the hospital and passed
    began = pd.Timestamp("2026-01-01")
    stays = pd.DataFrame({"in": [began - pd.Timedelta(days=3)] * 13, "out": [began + pd.Timedelta(days=40)] * 13, "ward": ["A"] * 12 + ["B"]})
    result = ht.occupancy(stays, "in", "out", group="ward", period_start=began, capacity={"A": 10, "B": 10})
    check = {c.name: c for c in result.checks}["occupancy never exceeds the beds given"]
    assert check.passed is False and "A: " in check.detail and "by up to 2 beds" in check.detail and "B:" not in check.detail
    assert "the whole" not in check.detail  # the whole was within its beds, and is not said to be over
    assert result.headline["groups above their own capacity at some count"] == 1
    roomy = ht.occupancy(stays, "in", "out", group="ward", period_start=began, capacity={"A": 12, "B": 10})
    assert {c.name: c for c in roomy.checks}["occupancy never exceeds the beds given"].passed is True


def test_the_driver_effect_reported_is_the_one_the_forecast_used():
    # with a step of stated size as well as a driver, the effect was worked out a second time for the report
    # without the step taken out, and 5.37 was reported for an effect of 2 that the forecast had used correctly
    rng = np.random.default_rng(1)
    days = pd.date_range("2025-01-01", periods=330, freq="D")
    x = rng.normal(10, 3, 330) + np.linspace(0, 6, 330)  # drifts upward, so it is tangled up with the step
    y = 100 + 2 * x + np.where(np.arange(330) >= 200, 20, 0) + rng.normal(0, 2, 330)
    history, drivers = pd.DataFrame({"d": days[:302], "n": y[:302]}), pd.DataFrame({"d": days, "x": x})
    kwargs = dict(how="mean", horizon=28, drivers=drivers, methods=["regression"])
    result = ht.forecast(history, "d", "n", changes={days[200]: 20}, **kwargs)
    reported = result.details["drivers"]["effect per unit"].iloc[0]
    assert reported == pytest.approx(2.0, abs=0.15)
    more = drivers.assign(x=np.where(np.arange(330) >= 302, x + 1, x))
    moved = ht.forecast(history, "d", "n", changes={days[200]: 20}, **(kwargs | {"drivers": more}))
    ahead = lambda r: r.to_frame().query("kind == 'forecast'")["value"].to_numpy()  # noqa: E731
    assert ahead(moved) - ahead(result) == pytest.approx(reported)  # the report and the forecast agree exactly


def test_two_changes_on_one_day_of_an_hourly_series_are_two_changes():
    rng = np.random.default_rng(2)
    hours = pd.date_range("2025-01-01", periods=24 * 90, freq="h")
    first, second = pd.Timestamp("2025-02-10 08:00"), pd.Timestamp("2025-02-10 16:00")
    y = 50 + np.where(hours >= first, 20, 0) + np.where(hours >= second, 30, 0) + rng.normal(0, 2, len(hours))
    result = ht.forecast(pd.DataFrame({"t": hours, "v": y}), "t", "v", how="mean", freq="h", horizon=24,
                         changes=[first, second], methods=["regression"])
    learned = result.details["changes"].set_index("driver")["effect per unit"]
    assert list(learned.index) == ["change on 2025-02-10 08:00", "change on 2025-02-10 16:00"]
    assert learned.iloc[0] == pytest.approx(20, abs=2) and learned.iloc[1] == pytest.approx(30, abs=2)
    assert result.settings["changes"] == "2025-02-10 08:00; 2025-02-10 16:00"
    assert any("2025-02-10 08:00, change on 2025-02-10 16:00" in line or "2025-02-10 08:00, 2025-02-10 16:00" in line for line in result.assumptions)
    with pytest.raises(ValueError, match="given twice"):
        ht.forecast(pd.DataFrame({"t": hours, "v": y}), "t", "v", how="mean", freq="h", horizon=24, changes=[first, first])


@pytest.mark.parametrize("one", ["2025-07-20", pd.Timestamp("2025-07-20"), np.datetime64("2025-07-20"), pd.Timestamp("2025-07-20").date()])
def test_one_change_date_on_its_own_is_one_change(one):
    days = pd.date_range("2025-01-01", periods=300, freq="D")
    y = np.where(np.arange(300) >= 200, 120.0, 100.0) + np.random.default_rng(3).normal(0, 2, 300)
    result = ht.forecast(pd.DataFrame({"d": days, "n": y}), "d", "n", how="mean", horizon=14, changes=one)
    assert result.settings["changes"] == "2025-07-20" and list(result.details["changes"]["driver"]) == ["change on 2025-07-20"]


@pytest.mark.parametrize("tool", ["beds", "forecast", "event_times"])
def test_a_group_called_all_cannot_pass_for_the_whole(hospital, tool):
    stays = hospital.spells.assign(ward=np.where(np.arange(len(hospital.spells)) % 2, "all", "other"))
    run = {
        "beds": lambda: ht.beds(stays, group="ward", period_start=hospital.start, period_end=hospital.end, runs=30, refits=0),
        "forecast": lambda: ht.forecast(stays, when="admitted", horizon=14, group="ward"),
        "event_times": lambda: ht.event_times(stays, "admitted", "discharged", group="ward", period_end=hospital.end),
    }[tool]
    with pytest.raises(ht.ColumnError, match="group called 'all'.*Rename"):
        run()
    # a tool that reports no whole alongside its groups has no quarrel with the name
    assert ht.occupancy(stays, group="ward", period_start=hospital.start).ok is not None


def test_what_a_ward_or_an_admission_type_is_called_changes_no_number(hospital):
    # "Surgical" renamed "Surgery" moved core beds from 61 to 62: each stream's random numbers were chosen by its name
    kwargs = dict(group="ward_group", split="admission_method", period_start=hospital.start, period_end=hospital.end,
                  runs=80, refits=6, daytime=True)
    renamed = hospital.spells.assign(
        ward_group=hospital.spells["ward_group"].astype(object).replace({"Surgical": "Zurgery", "Medical": "Aaa"}),
        admission_method=hospital.spells["admission_method"].astype(object).replace({"emergency": "unplanned"}),
    )
    before = ht.beds(hospital.spells, scenarios=[ht.Scenario("one", stay=(0.85, 0.95), groups="Surgical")], **kwargs)
    after = ht.beds(renamed, scenarios=[ht.Scenario("two", stay=(0.85, 0.95), groups="Zurgery")], **kwargs)
    old_names = {"Zurgery": "Surgical", "Aaa": "Medical"}
    for part in ("beds", "ranges"):
        was = before.details[part].set_index("group")
        now = after.details[part].set_index("group").rename(index=old_names).loc[was.index]
        pd.testing.assert_frame_equal(was, now)
    saved = [c for c in before.details["scenarios"].columns if "saved" in c or "saving" in c]
    assert before.details["scenarios"].iloc[-1][saved].tolist() == after.details["scenarios"].iloc[-1][saved].tolist()
    assert before.headline == after.headline
    was = ht.compare(hospital.spells, outcome="age", group="ward_group", reference="Medical", resamples=300).to_frame()
    now = ht.compare(renamed, outcome="age", group="ward_group", reference="Aaa", resamples=300).to_frame()
    now["group"] = now["group"].replace(old_names)
    key = ["group", "measure"]
    pd.testing.assert_frame_equal(was.sort_values(key)[key + ["low", "high"]].reset_index(drop=True), now.sort_values(key)[key + ["low", "high"]].reset_index(drop=True))


def test_a_group_s_range_in_compare_does_not_depend_on_which_other_groups_are_there(hospital):
    three = ht.compare(hospital.spells, outcome="age", group="ward_group", reference="Medical", resamples=300).to_frame()
    two = ht.compare(hospital.spells[hospital.spells["ward_group"] != "Elderly care"], outcome="age", group="ward_group", reference="Medical", resamples=300).to_frame()
    pick = lambda t: t[t["group"] == "Surgical"][["measure", "low", "high"]].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(pick(three), pick(two))


@pytest.mark.parametrize("data_end, first_peak_day, busy", [("2026-03-03", "Wednesday", True), ("2026-03-04", "Thursday", False)])
def test_a_daytime_peak_belongs_to_the_day_its_midnight_begins(data_end, first_peak_day, busy):
    # A hospital whose only daytime rise is on Wednesdays, when 30 patients come in at 09:00 and leave at 17:00.
    # The first simulated count is at the midnight closing the day the data end; its daytime figure is for the
    # day that midnight begins, and must use that weekday's rise.
    days = pd.date_range("2025-12-01", data_end, freq="D", inclusive="left")
    overnight = pd.DataFrame({"in": np.repeat(days + pd.Timedelta(hours=1), 5)})
    overnight["out"] = overnight["in"] + pd.Timedelta(days=3)
    wednesdays = days[days.day_of_week == 2]
    day_cases = pd.DataFrame({"in": np.repeat(wednesdays + pd.Timedelta(hours=9), 30)})
    day_cases["out"] = day_cases["in"] + pd.Timedelta(hours=8)
    stays = pd.concat([overnight, day_cases], ignore_index=True)
    stays["out"] = stays["out"].where(stays["out"] < pd.Timestamp(data_end))
    result = ht.beds(stays, "in", "out", horizon=1, period_start="2025-12-01", period_end=data_end, runs=50, refits=0, daytime=True)
    beds = result.details["beds"].iloc[-1]
    rise = beds["core beds at the daytime peak"] - beds["core beds"]
    assert (rise >= 30) if busy else (rise < 10)
    first = pd.Timestamp(data_end) + pd.Timedelta(days=1)
    assert first.day_name() == first_peak_day and result.to_frame()["time"].iloc[0] == first
    assert any(f"first daytime peak is for {first_peak_day} {first:%Y-%m-%d}" in line for line in result.assumptions)


# ---- found in 0.4.2 (the reviewer's own three tests are in test_review_043.py) ------------------


def twin_wards(same_times: bool):
    days = pd.date_range("2025-01-01", periods=200)
    one = pd.DataFrame({"admitted": np.repeat(days, 6) + pd.Timedelta(hours=9)})
    one["discharged"] = one["admitted"] + pd.Timedelta(days=3)
    one.loc[one["discharged"] >= "2025-07-20", "discharged"] = pd.NaT
    other = one if same_times else one.assign(admitted=one["admitted"] + pd.Timedelta(minutes=30), discharged=one["discharged"] + pd.Timedelta(minutes=30))
    return pd.concat([one.assign(ward="North"), other.assign(ward="South")], ignore_index=True)


@pytest.mark.parametrize("same_times", [False, True])
def test_two_wards_with_the_same_history_are_still_two_wards(same_times):
    # Given the same random numbers, the two fill and empty in step and their peaks always coincide, which
    # overstates the beds the pair needs. True even when their stays match to the minute.
    options = dict(period_start="2025-01-01", period_end="2025-07-20", horizon=60, runs=300, refits=0)
    stays = twin_wards(same_times)
    grouped = ht.beds(stays, "admitted", "discharged", group="ward", **options)
    means = grouped.to_frame().pivot(index="time", columns="group", values="mean")
    assert not means["North"].equals(means["South"])
    pooled = ht.beds(stays, "admitted", "discharged", **options).details["beds"].iloc[-1]
    together = grouped.details["beds"].set_index("group").loc["all"]
    assert abs(together["core beds"] - pooled["core beds"]) <= 1 and abs(together["escalation beds"] - pooled["escalation beds"]) <= 1


def test_renaming_wards_that_cannot_be_told_apart_leaves_the_whole_unchanged():
    # two streams identical to the minute are given different random numbers in name order: the one place a name
    # decides anything, and it must decide nothing about the hospital as a whole
    options = dict(period_start="2025-01-01", period_end="2025-07-20", horizon=60, runs=200, refits=4)
    stays = twin_wards(same_times=True)
    renamed = stays.assign(ward=stays["ward"].replace({"North": "Zed", "South": "Alpha"}))
    before, after = ht.beds(stays, "admitted", "discharged", group="ward", **options), ht.beds(renamed, "admitted", "discharged", group="ward", **options)
    assert before.headline == after.headline
    pd.testing.assert_frame_equal(before.to_frame().query("group == 'all'"), after.to_frame().query("group == 'all'"))


def test_a_refit_range_does_not_depend_on_what_admission_types_are_called(hospital):
    # each type's busy or quiet year in a refit was drawn in the order the names came in
    kwargs = dict(split="admission_method", period_start=hospital.start, period_end=hospital.end, runs=80, refits=8, horizon=60)
    renamed = hospital.spells.assign(admission_method=hospital.spells["admission_method"].astype(object).replace({"emergency": "acute", "elective": "planned"}))
    before, after = ht.beds(hospital.spells, **kwargs), ht.beds(renamed, **kwargs)
    assert before.headline == after.headline
    pd.testing.assert_frame_equal(before.details["ranges"], after.details["ranges"])


def test_compare_records_how_many_redraws_each_comparison_used():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"g": np.repeat(["A", "B", "C"], [500, 500, 30000]), "y": rng.exponential(size=31000)})
    result = ht.compare(table, outcome="y", group="g", reference="A", resamples=2000)
    assert result.settings["resamples used for means and medians"] == "1311 to 2000"  # the large group is redrawn fewer times
    small = ht.compare(table.iloc[:1000], outcome="y", group="g", reference="A", resamples=2000)
    assert small.settings["resamples used for means and medians"] == 2000
