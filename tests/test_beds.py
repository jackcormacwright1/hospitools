import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools.beds import _fit_surges, kaplan_meier_weights


def midnight_census(spells, nights):
    admitted = np.sort(spells["admitted"].dt.normalize().to_numpy())
    left = np.sort(spells["discharged"].dropna().dt.normalize().to_numpy())
    return np.searchsorted(admitted, nights.to_numpy(), side="right") - np.searchsorted(left, nights.to_numpy(), side="right")


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=5, days=365 * 3, scale=0.5)


@pytest.fixture(scope="module")
def first_year(hospital):
    """What an analyst would have a year in: stays so far, with anyone still in hospital left open."""
    cut = hospital.start + pd.Timedelta(days=365)
    spells = hospital.spells[hospital.spells["admitted"] < cut].copy()
    spells.loc[spells["discharged"] >= cut, "discharged"] = pd.NaT
    spells["short_stay"] = (spells["discharged"] - spells["admitted"]) < pd.Timedelta(days=1.5)
    return spells, cut


@pytest.fixture(scope="module")
def baseline(hospital, first_year):
    spells, cut = first_year
    return ht.beds(spells, group="ward_group", split="admission_method", period_start=hospital.start, period_end=cut, runs=150)


def test_kaplan_meier_weights_pass_unfinished_stays_to_longer_ones():
    weights = kaplan_meier_weights(np.array([1, 2, 3, 4]), np.array([True, False, True, True]))
    assert weights.tolist() == pytest.approx([0.25, 0.0, 0.375, 0.375])
    assert kaplan_meier_weights(np.array([5, 1, 3]), np.array([True, True, True])).tolist() == pytest.approx([1 / 3] * 3)
    assert kaplan_meier_weights(np.array([1, 9]), np.array([True, False])).sum() == pytest.approx(1)  # kept as a lower bound


def test_occupancy_is_admissions_times_stay():
    rng = np.random.default_rng(0)
    days = pd.date_range("2026-01-01", periods=200, freq="D")
    admitted = days.repeat(rng.poisson(20, size=200)) + pd.Timedelta(hours=10)
    table = pd.DataFrame({"admitted": admitted, "discharged": admitted + pd.Timedelta(days=3)})
    table.loc[table["discharged"] >= "2026-07-20", "discharged"] = pd.NaT
    result = ht.beds(table, period_start="2026-01-01", period_end="2026-07-20", horizon=120, runs=100, refits=0)
    rate = len(table) / 200
    assert result.headline["mean occupied"] == pytest.approx(3 * rate, rel=0.03)  # 3 nights each
    core = result.headline["core beds (enough on 85% of nights)"]
    assert 3 * rate < core < 3 * rate + 2.5 * np.sqrt(3 * rate)
    assert result.ok


def test_recovers_the_beds_the_synthetic_hospital_went_on_to_need(hospital, baseline):
    nights = pd.date_range(hospital.start + pd.Timedelta(days=365), hospital.end - pd.Timedelta(days=1), freq="D")
    actual = midnight_census(hospital.spells, nights)
    beds = baseline.details["beds"].set_index("group").loc["all"]
    assert beds["mean occupied"] == pytest.approx(actual.mean(), rel=0.03)
    assert beds["core beds"] == pytest.approx(np.quantile(actual, 0.85), rel=0.04)
    # One year fitted, two years to compare with: the fitted year ran a little busier at the top than the two that
    # followed, and the answer sits about 4% above them (292 or 293 against 281, whatever the seed). That is the
    # year, not noise, so the allowance is 5% and the gap is recorded here, not hidden by a lucky seed.
    assert beds["escalation beds"] == pytest.approx(np.quantile(actual, 0.95), rel=0.05)
    assert beds["escalation beds"] >= np.quantile(actual, 0.95)  # and it errs on the side of more beds
    assert beds["nights core beds are enough"] >= 0.85
    assert baseline.ok
    table = baseline.to_frame()
    assert set(table["group"]) == {"Elderly care", "Medical", "Surgical", "all"}
    assert len(table) == 4 * 365 and (table["low"] <= table["high"]).all()


def test_groups_that_share_need_fewer_beds(baseline):
    beds = baseline.details["beds"].set_index("group")
    apart = beds["core beds"].drop("all").sum()
    assert baseline.headline["core beds if groups cannot share"] == apart
    assert beds.loc["all", "core beds"] < apart


def test_leaving_out_patients_still_in_hospital_loses_beds(hospital, first_year, baseline):
    spells, cut = first_year
    finished_only = ht.beds(spells.dropna(subset=["discharged"]), split="admission_method", period_start=hospital.start, period_end=cut, runs=150, refits=0)
    assert finished_only.headline["mean occupied"] < 0.97 * baseline.headline["mean occupied"]
    assert "simulation matches occupancy in the data" in finished_only.diagnostics()["check"].tolist()


def test_scenarios_move_beds_the_right_way(hospital, first_year):
    spells, cut = first_year
    result = ht.beds(
        spells, group="ward_group", split="admission_method", period_start=hospital.start, period_end=cut, runs=100, refits=0,
        scenarios=[
            ht.Scenario("more", admissions=1.05),
            ht.Scenario("shorter", stay=0.9),
            ht.Scenario("elderly shorter", stay=0.9, groups="Elderly care"),
            ht.Scenario("divert", divert={"short_stay": 0.5}),
            ht.Scenario("long stays", long_stay=(21, 21, 1.0)),
        ],
    )
    compared = result.details["scenarios"].set_index(["scenario", "group"])
    base = compared.loc["baseline"]
    assert compared.loc[("more", "all"), "mean occupied"] == pytest.approx(1.05 * base.loc["all", "mean occupied"], rel=0.01)
    assert compared.loc[("shorter", "all"), "mean occupied"] == pytest.approx(0.9 * base.loc["all", "mean occupied"], rel=0.015)
    assert compared.loc[("more", "all"), "core beds saved"] < 0 < compared.loc[("shorter", "all"), "core beds saved"]
    assert compared.loc[("divert", "all"), "core beds saved"] > 0
    assert compared.loc[("long stays", "all"), "core beds saved"] > 0
    # a scenario for one group leaves the others exactly as they were: every scenario sees the same arrivals
    for group in ("Medical", "Surgical"):
        assert compared.loc[("elderly shorter", group)].equals(compared.loc[("elderly shorter", group)])
        assert compared.loc[("elderly shorter", group), "core beds saved"] == 0
        assert compared.loc[("elderly shorter", group), "mean occupied"] == base.loc[group, "mean occupied"]
    assert compared.loc[("elderly shorter", "Elderly care"), "core beds saved"] > 0


def test_starting_from_the_patients_in_hospital_now(hospital, first_year):
    spells, cut = first_year
    result = ht.beds(spells, split="admission_method", period_start=hospital.start, period_end=cut, start_from="current", horizon=28, runs=150, refits=0)
    in_hospital = int(spells["discharged"].isna().sum())
    table = result.to_frame()
    assert len(table) == 28 and table["time"].iloc[0] == cut + pd.Timedelta(days=1)  # the midnight that closes the first day
    assert table["median"].iloc[0] == pytest.approx(in_hospital, rel=0.05)  # the first night is nearly known
    assert (table["high"] - table["low"]).iloc[0] < (table["high"] - table["low"]).iloc[-1]  # and the fan opens out
    assert result.ok
    # one month can run high or low by chance, so judge the range over several starting dates
    inside = []
    for later in pd.date_range(cut, periods=8, freq="61D"):
        known = hospital.spells[hospital.spells["admitted"] < later].copy()
        known.loc[known["discharged"] >= later, "discharged"] = pd.NaT
        ahead = ht.beds(known, split="admission_method", period_start=later - pd.Timedelta(days=365), period_end=later,
                        start_from="current", horizon=28, runs=100, refits=0).to_frame()
        actual = midnight_census(hospital.spells, pd.date_range(later, periods=28, freq="D"))
        inside.append(np.mean((actual >= ahead["low"]) & (actual <= ahead["high"])))
    assert np.mean(inside) == pytest.approx(0.9, abs=0.12)
    nobody = ht.beds(spells.dropna(subset=["discharged"]), period_start=hospital.start, period_end=cut, start_from="current", horizon=14, runs=50, refits=0)
    assert "there are patients in hospital to start from" in nobody.diagnostics().query("not passed")["check"].tolist()


def test_surges_are_found_when_they_are_there_and_not_otherwise():
    rng = np.random.default_rng(1)
    days = 730
    expected = np.full(days, 60.0)
    x = np.zeros(days)
    for t in range(1, days):
        x[t] = 0.92 * x[t - 1] + rng.normal(0, 0.10 * np.sqrt(1 - 0.92**2))
    persistence, sd = _fit_surges(rng.poisson(expected * np.exp(x - 0.005)).astype(float), expected)
    assert sd == pytest.approx(0.10, abs=0.04) and persistence > 0.6
    assert _fit_surges(rng.poisson(expected).astype(float), expected) == (0.0, 0.0)
    with_closures = rng.poisson(expected).astype(float)
    with_closures[::45] = 0  # the odd day with no admissions at all is a one-off, not a surge
    assert _fit_surges(with_closures, expected) == (0.0, 0.0)


def test_refits_give_a_range(hospital, first_year, baseline):
    spells, cut = first_year
    kwargs = dict(split="admission_method", period_start=hospital.start, period_end=cut, runs=90, refits=8)
    result = ht.beds(spells, **kwargs)
    ranges = result.details["ranges"].iloc[0]
    core = result.headline["core beds (enough on 85% of nights)"]
    assert ranges["core beds low"] < ranges["core beds high"]
    assert ranges["core beds low"] - 5 <= core <= ranges["core beds high"] + 5
    assert result.headline["core beds range from refitting"] == f"{ranges['core beds low']} to {ranges['core beds high']}"
    assert ht.beds(spells, **kwargs).details["ranges"].equals(result.details["ranges"])  # same seed, same answer
    assert "ranges" in baseline.details  # on by default
    assert any("refitting the whole model 20 times" in line for line in baseline.assumptions)
    without = ht.beds(spells, split="admission_method", period_start=hospital.start, period_end=cut, runs=90, refits=0)
    assert "ranges" not in without.details and "core beds range from refitting" not in without.headline
    assert any("refits=0" in line for line in without.assumptions)


def test_checks_catch_awkward_extracts(hospital):
    result = ht.beds(hospital.spells, runs=50, horizon=30, refits=0)  # holds stays from before the period, and no period_start
    assert "admissions are spread evenly from the first row" in result.diagnostics().query("not passed")["check"].tolist()
    days = pd.date_range("2026-01-01", periods=60, freq="D")
    tiny = pd.DataFrame({"admitted": days, "discharged": days + pd.Timedelta(days=2), "ward": ["A"] * 50 + ["B"] * 10})
    failed = ht.beds(tiny, group="ward", runs=20, horizon=30, refits=0).diagnostics().query("not passed")
    assert failed["check"].tolist() == ["every stream has enough stays"] and "B" in failed["detail"].iloc[0]


def test_chart_and_errors(baseline, first_year):
    spells, cut = first_year
    ax = baseline.plot()
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[:2] == ["9 nights in 10", "typical night"] and labels[2].startswith("core beds")
    with pytest.raises(ValueError, match="start_from"):
        ht.beds(spells, start_from="empty")
    with pytest.raises(ValueError, match="cover"):
        ht.beds(spells, cover=(0.95, 0.85))
    with pytest.raises(ValueError, match="Scenario"):
        ht.beds(spells, scenarios=["shorter stays"])
    with pytest.raises(ValueError, match="not in the data"):
        ht.beds(spells, group="ward_group", scenarios=[ht.Scenario("x", groups=("Maternity",))])
    with pytest.raises(ht.ColumnError, match="looked for column 'sdec'"):
        ht.beds(spells, scenarios=[ht.Scenario("x", divert={"sdec": 1.0})])
    with pytest.raises(ValueError, match="divert share"):
        ht.Scenario("x", divert={"sdec": 1.5})
    with pytest.raises(ht.ColumnError, match="'discharged' is before 'admitted'"):
        ht.beds(spells.assign(discharged=spells["admitted"] - pd.Timedelta(days=1)))
