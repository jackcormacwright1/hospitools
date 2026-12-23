import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools.scenarios import BASELINE, check_scenarios


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=3, days=365, scale=0.3)


def compare(hospital, scenarios, **kwargs):
    result = ht.beds(
        hospital.spells, group="ward_group", split="admission_method", period_start=hospital.start,
        period_end=hospital.end, runs=60, refits=0, scenarios=scenarios, **kwargs,
    )
    return result.details["scenarios"].set_index(["scenario", "group"])


def test_a_change_only_holds_between_its_dates(hospital):
    half_way = hospital.end + pd.Timedelta(days=182)
    result = ht.beds(
        hospital.spells, split="admission_method", period_start=hospital.start, period_end=hospital.end, runs=60, refits=0,
        scenarios=[ht.Scenario("growth all year", admissions=1.2), ht.Scenario("growth from half way", admissions=1.2, starts=half_way)],
    )
    compared = result.details["scenarios"].set_index("scenario")
    base, late, whole = (compared.loc[name, "mean occupied"] for name in ("baseline", "growth from half way", "growth all year"))
    assert whole == pytest.approx(1.2 * base, rel=0.02)
    assert late == pytest.approx(1.1 * base, rel=0.02)  # 20% more for half the year
    # a change that ends before the period starts changes nothing at all
    over = ht.Scenario("already over", admissions=2.0, stay=0.5, ends=hospital.start)
    unchanged = compare(hospital, [over])
    assert unchanged.loc["already over"].equals(unchanged.loc["baseline"])


def test_scenarios_can_be_combined_and_the_order_does_not_matter(hospital):
    growth = ht.Scenario("growth", admissions=1.1)
    shorter = ht.Scenario("shorter", stay=0.9, groups="Elderly care")
    one_way = ht.Scenario.combine("both", growth, shorter)
    other_way = ht.Scenario.combine("both", shorter, growth)
    assert [part.name for part in one_way.parts] == [part.name for part in other_way.parts]
    assert {part.name for part in one_way.parts} == {"growth", "shorter"}
    first = compare(hospital, [growth, shorter, one_way])
    second = compare(hospital, [other_way])
    assert first.loc["both"].equals(second.loc["both"])
    # each part still applies only where it said: surgical beds see the growth and not the shorter stays
    assert first.loc[("both", "Surgical"), "mean occupied"] == first.loc[("growth", "Surgical"), "mean occupied"]
    assert first.loc[("both", "Elderly care"), "mean occupied"] < first.loc[("growth", "Elderly care"), "mean occupied"]
    assert first.loc[("both", "all"), "mean occupied"] == pytest.approx(
        first.loc[("growth", "all"), "mean occupied"] + 1.1 * (first.loc[("shorter", "all"), "mean occupied"] - first.loc[("baseline", "all"), "mean occupied"]),
        rel=0.01,
    )
    nested = ht.Scenario.combine("three", one_way, ht.Scenario("cap", long_stay=(21, 21, 1.0)))
    assert len(nested.parts) == 3


def test_a_scenario_says_what_kinds_of_change_it_makes():
    assert BASELINE.kinds() == set()
    assert ht.Scenario("a", admissions=1.1).kinds() == {"demand"}
    assert ht.Scenario("a", stay=0.9, starts="2027-01-01").kinds() == {"duration", "timing"}
    both = ht.Scenario.combine("b", ht.Scenario("x", divert={"sdec": 0.5}), ht.Scenario("y", long_stay=(21, 14, 0.5)))
    assert both.kinds() == {"routing", "duration"} and both.columns() == {"sdec"}
    # a simulator that cannot do something refuses it by name instead of ignoring it
    with pytest.raises(ValueError, match=r"changes \['routing'\], which ed cannot simulate"):
        check_scenarios([both], "ed", {"demand", "duration"})
    assert check_scenarios([both], "beds", {"demand", "duration", "routing", "timing"}) == [both]


def test_scenario_arguments_are_checked():
    bad = {
        "ends must be after its starts": lambda: ht.Scenario("a", starts="2027-06-01", ends="2027-01-01"),
        "starts must be a date": lambda: ht.Scenario("a", starts="soon"),
        "combine needs a name followed by two": lambda: ht.Scenario.combine("a", ht.Scenario("x")),
        "admissions must be a number": lambda: ht.Scenario("a", admissions="lots"),
        "divert must be a dictionary": lambda: ht.Scenario("a", divert=["sdec"]),
        "'baseline' is the name": lambda: ht.Scenario.combine("baseline", ht.Scenario("x"), ht.Scenario("y")),
    }
    for message, call in bad.items():
        with pytest.raises(ValueError, match=message):
            call()
    dated = ht.Scenario("a", starts="2027-04-01 09:30", ends=pd.Timestamp("2027-10-01", tz="UTC"))
    assert dated.starts == pd.Timestamp("2027-04-01") and dated.ends == pd.Timestamp("2027-10-01")
    assert ht.Scenario("a", groups="Medical").groups == ("Medical",)


def test_the_warm_up_is_as_long_as_the_longest_stay_and_no_longer():
    rng = np.random.default_rng(0)
    days = pd.date_range("2026-01-01", periods=200, freq="D")
    admitted = days.repeat(rng.poisson(10, size=200)) + pd.Timedelta(hours=10)
    stays = pd.DataFrame({"admitted": admitted, "discharged": admitted + pd.to_timedelta(rng.integers(1, 6, len(admitted)), unit="D")})
    stays.loc[stays["discharged"] >= "2026-07-20", "discharged"] = pd.NaT
    result = ht.beds(stays, period_start="2026-01-01", period_end="2026-07-20", horizon=60, runs=200, refits=0)
    assert any("runs for 6 nights first" in line for line in result.assumptions)  # stays are 1 to 5 nights
    rate = len(stays) / 200
    assert result.headline["mean occupied"] == pytest.approx(3 * rate, rel=0.02)  # still full from the first night counted
    first_night = result.to_frame()["mean"].iloc[0]
    assert first_night == pytest.approx(result.to_frame()["mean"].mean(), rel=0.08)
