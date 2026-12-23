"""Ranges for what scenarios save, how settled the ranges are, and results that record how they were made."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools.scenarios import describe


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=3, days=365, scale=0.3)


@pytest.fixture(scope="module")
def result(hospital):
    scenarios = [
        ht.Scenario("growth", admissions=1.05),
        ht.Scenario("elderly care 10% shorter", stay=0.9, groups="Elderly care"),
        ht.Scenario("too late to matter", stay=0.5, starts=hospital.end + pd.Timedelta(days=800)),
    ]
    return ht.beds(
        hospital.spells, group="ward_group", split="admission_method", period_start=hospital.start, period_end=hospital.end,
        scenarios=scenarios, runs=120, refits=20, target_saving=3,
    )


def test_each_scenario_saving_has_a_range_of_its_own(result):
    compared = result.details["scenarios"].set_index(["scenario", "group"])
    for figure in ("core beds", "escalation beds"):
        saved, low, high = (compared[f"{figure} saved{end}"] for end in ("", " low", " high"))
        changed = compared.index.get_level_values("scenario") != "baseline"
        assert (low[changed] <= high[changed]).all()
        assert compared.loc["baseline", f"{figure} saved low"].isna().all()  # nothing to save against itself
        # a saving of nought with no room for doubt: the change never reaches the period
        assert compared.loc[("too late to matter", "all"), [f"{figure} saved", f"{figure} saved low", f"{figure} saved high"]].tolist() == [0, 0, 0]
    shorter = compared.loc[("elderly care 10% shorter", "all")]
    assert shorter["core beds saved"] > 0 and shorter["core beds saved low"] <= shorter["core beds saved"] <= shorter["core beds saved high"]
    assert compared.loc[("growth", "all"), "core beds saved high"] < 0  # growth costs beds in every refit
    # a change to one ward saves nothing elsewhere, in every refit
    assert compared.loc[("elderly care 10% shorter", "Surgical"), ["core beds saved low", "core beds saved high"]].tolist() == [0, 0]


def test_the_range_for_a_saving_is_far_tighter_than_the_gap_between_two_ranges(result):
    # because each refit is simulated with and without the scenario on the same random numbers
    compared = result.details["scenarios"].set_index(["scenario", "group"]).loc[("elderly care 10% shorter", "all")]
    ranges = result.details["ranges"].set_index("group").loc["all"]
    width_of_saving = compared["core beds saved high"] - compared["core beds saved low"]
    width_of_baseline = ranges["core beds high"] - ranges["core beds low"]
    assert width_of_saving < width_of_baseline
    assert width_of_saving <= 0.6 * compared["core beds saved"]  # the saving is clearly not nought


def test_the_share_of_refits_reaching_a_target(result, hospital):
    compared = result.details["scenarios"].set_index(["scenario", "group"])
    column = "refits saving at least 3 core beds"
    assert compared.loc[("elderly care 10% shorter", "all"), column] == 1.0
    assert compared.loc[("growth", "all"), column] == 0.0 and compared.loc[("too late to matter", "all"), column] == 0.0
    assert np.isnan(compared.loc[("baseline", "all"), column])
    assert any("plain count" in line and "centre on the main estimate" in line and "does exactly what it says" in line for line in result.assumptions)
    assert compared.loc[("elderly care 10% shorter", "all"), column + ", centred on the estimate"] == 1.0
    # a target nobody could reach, and bad targets
    out_of_reach = ht.beds(hospital.spells, period_start=hospital.start, period_end=hospital.end, runs=60, refits=4,
                           target_saving=500, scenarios=[ht.Scenario("shorter", stay=0.9)])
    assert out_of_reach.details["scenarios"]["refits saving at least 500 core beds"].iloc[-1] == 0.0
    for bad in (0, 2.5, None):
        with pytest.raises(ValueError, match="target_saving"):
            ht.beds(hospital.spells, period_start=hospital.start, period_end=hospital.end, target_saving=bad)


def test_without_refits_savings_have_no_ranges(hospital):
    plain = ht.beds(hospital.spells, period_start=hospital.start, period_end=hospital.end, runs=60, refits=0,
                    scenarios=[ht.Scenario("shorter", stay=0.9)])
    assert not [c for c in plain.details["scenarios"].columns if "low" in c or "refits saving" in c]
    assert plain.details["scenarios"]["core beds saved"].iloc[-1] > 0


def test_how_settled_the_ranges_are_is_reported(hospital, result):
    ranges = result.details["ranges"]
    assert (ranges["ends move between halves of the refits"] >= 0).all()
    stated = [line for line in result.assumptions if "each half of the refits" in line]
    assert len(stated) == 1 and f"up to {ranges['ends move between halves of the refits'].iloc[-1]} bed" in stated[0]
    assert "the ranges are settled" not in result.diagnostics()["check"].tolist()  # with 20 refits it is only reported
    few = ht.beds(hospital.spells, period_start=hospital.start, period_end=hospital.end, runs=60, refits=4)
    assert "ends move between halves of the refits" not in few.details["ranges"].columns  # too few to split
    many = ht.beds(hospital.spells, period_start=hospital.start, period_end=hospital.end, runs=60, refits=60)
    assert "the ranges are settled" in many.diagnostics()["check"].tolist()  # with enough refits it is checked


def test_a_result_records_how_it_was_produced(hospital, result):
    settings = result.settings
    assert settings["tool"] == "beds" and settings["hospitools version"] == ht.__version__
    assert settings["column used as group"] == "ward_group" and settings["rows in table"] == len(hospital.spells)
    assert (settings["runs"], settings["refits"], settings["refits_usable"], settings["runs_in_each_refit"]) == (120, 20, 20, 30)
    assert settings["scenarios"] == "growth, elderly care 10% shorter, too late to matter"
    assert settings["period_end"] == hospital.end.to_pydatetime()
    assert all(value is None or isinstance(value, (bool, int, float, str)) or hasattr(value, "year") for value in settings.values())
    others = {
        "occupancy": ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start),
        "forecast": ht.forecast(hospital.ed_attendances, when="arrived", period_end=hospital.end, holidays="england"),
        "compare": ht.compare(hospital.spells, outcome="age", group="ward_group", adjust="admission_method", resamples=200),
    }
    for tool, other in others.items():
        assert other.settings["tool"] == tool and other.settings["hospitools version"] == ht.__version__
    assert others["forecast"].settings["method_used"] == others["forecast"].headline["method"]
    assert others["forecast"].settings["column used as when"] == "arrived" and others["forecast"].settings["holidays"] == "england"
    assert others["compare"].settings["column used as adjustment"] == "admission_method"
    assert "settings" not in repr(result)  # kept out of the way until asked for


def test_scenarios_are_described_change_by_change():
    both = ht.Scenario.combine(
        "winter plan",
        ht.Scenario("divert", divert={"sdec": 0.5, "frail": 0.2}, groups=("Medical", "Elderly care")),
        ht.Scenario("cap", long_stay=(21, 14, 0.5), starts="2027-10-01", ends="2028-04-01"),
    )
    table = describe([ht.Scenario("growth", admissions=1.03), both])
    assert table["scenario"].tolist() == ["growth", "winter plan", "winter plan", "winter plan"]
    growth = table.iloc[0]
    assert growth["admissions multiplied by"] == 1.03 and growth["groups"] == "all" and growth["ends"] == "for good"
    diverts = table[table["change"] == "divert"].set_index("not admitted if yes in")
    assert diverts["share not admitted"].to_dict() == {"frail": 0.2, "sdec": 0.5} and diverts["groups"].iloc[0] == "Medical, Elderly care"
    cap = table[table["change"] == "cap"].iloc[0]
    assert (cap["long stays of at least (nights)"], cap["cut to (nights)"], cap["share of long stays cut"]) == (21, 14, 0.5)
    assert (cap["starts"], cap["ends"]) == ("2027-10-01", "2028-04-01")


def test_a_stand_in_is_never_shown_as_an_estimate():
    # a ward with no finished stays showed "mean nights: 1", which was a placeholder and not a finding
    rng = np.random.default_rng(0)
    days = pd.date_range("2026-01-01", periods=200, freq="D")
    end = pd.Timestamp("2026-07-20")
    admitted = days.repeat(rng.poisson(5, size=200)) + pd.Timedelta(hours=10)
    medical = pd.DataFrame({"admitted": admitted, "discharged": admitted + pd.Timedelta(days=15), "ward": "Medical"})
    medical.loc[medical["discharged"] >= end, "discharged"] = pd.NaT
    rehab = pd.DataFrame({"admitted": pd.Timestamp("2025-08-01 11:00"), "discharged": pd.NaT, "ward": ["Rehabilitation"] * 12})
    result = ht.beds(pd.concat([medical, rehab]), group="ward", start_from="current", horizon=14, runs=40, refits=0,
                     period_start="2026-01-01", period_end=end)
    streams = result.details["streams"].set_index("group")
    assert np.isnan(streams.loc["Rehabilitation", "mean nights"]) and streams.loc["Medical", "mean nights"] == pytest.approx(15, abs=0.5)
    assert streams.loc["Rehabilitation", "lengths of stay learned from"] == "nothing: no stay was seen to end"
    assert streams.loc["Medical", "lengths of stay learned from"] == "stays that began in the period"
    assert streams.loc["Rehabilitation", ["finished stays", "kept in a bed throughout", "still in hospital"]].tolist() == [0, 12, 12]
    assert streams.loc["Medical", "finished stays"] > 800 and streams.loc["Medical", "kept in a bed throughout"] == 0
