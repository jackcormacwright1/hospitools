import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

import hospitools as ht


def small():
    return pd.DataFrame({
        "in_": pd.to_datetime(["2026-01-01 10:00", "2026-01-01 18:00", "2026-01-03 09:00", "2026-01-04 12:00"]),
        "out": pd.to_datetime(["2026-01-03 12:00", "2026-01-02 08:00", "2026-01-05 15:00", None]),
        "ward": ["A", "B", "A", "B"],
    })


def test_counts_by_hand():
    # midnight counts: 2 Jan -> stays 1 and 2; 3 Jan -> stay 1; 4 Jan -> stay 3; 5 Jan -> stays 3 and 4
    result = ht.occupancy(small(), start="in_", end="out")
    table = result.to_frame()
    assert table["time"].dt.strftime("%m-%d").tolist() == ["01-02", "01-03", "01-04", "01-05"]
    assert table["occupied"].tolist() == [2, 1, 1, 2]


def test_bed_is_free_from_the_discharge_time():
    table = pd.DataFrame({"a": pd.to_datetime(["2026-01-01 00:00"]), "b": pd.to_datetime(["2026-01-03 00:00"])})
    out = ht.occupancy(table, "a", "b").to_frame()
    assert out["occupied"].tolist() == [1, 1, 0]


def test_groups_add_up_to_the_total():
    total = ht.occupancy(small(), "in_", "out").to_frame()
    split = ht.occupancy(small(), "in_", "out", group="ward").to_frame()
    assert set(split["group"]) == {"A", "B"}
    assert split.groupby("time")["occupied"].sum().tolist() == total["occupied"].tolist()


def test_hourly_frequency():
    out = ht.occupancy(small(), "in_", "out", freq="h").to_frame()
    at = out.set_index("time")["occupied"]
    assert at[pd.Timestamp("2026-01-01 19:00")] == 2
    assert at[pd.Timestamp("2026-01-02 08:00")] == 1


def test_result_interface():
    hospital = ht.synthetic.make_hospital(seed=3, days=200)
    result = ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start)
    assert isinstance(result, ht.Result)
    assert list(result.summary().columns) == ["measure", "value"]
    assert {"check", "passed", "detail"} == set(result.diagnostics().columns)
    assert result.ok
    assert any("still in hospital" in line for line in result.assumptions)
    assert "occupancy" in repr(result)
    frame = result.to_frame()
    frame["occupied"] = 0
    assert result.table["occupied"].sum() > 0  # to_frame returns a copy
    ax = result.plot()
    assert len(ax.lines) == 3


def test_occupancy_matches_arrivals_times_length_of_stay():
    # in a steady state, mean occupancy = arrivals per day x mean length of stay
    hospital = ht.synthetic.make_hospital(seed=5, days=365)
    result = ht.occupancy(hospital.spells, period_start=hospital.start)
    in_period = hospital.spells[hospital.spells["admitted"] >= hospital.start]
    spells = in_period[in_period["admitted"] < hospital.end - pd.Timedelta(days=120)]
    mean_los = ht.length_of_stay(spells.dropna(subset=["discharged"]), "admitted", "discharged").mean()
    per_day = len(in_period) / 365
    assert result.headline["mean occupied"] == pytest.approx(per_day * mean_los, rel=0.06)


def test_short_data_fails_the_stable_average_check():
    result = ht.occupancy(small(), "in_", "out")
    assert not result.ok
    assert "FAILED" in repr(result)


def test_period_start_uses_stays_already_in_progress():
    hospital = ht.synthetic.make_hospital(seed=2, days=120)
    result = ht.occupancy(hospital.spells, period_start=hospital.start)
    assert result.ok
    table = result.to_frame()
    assert table["time"].iloc[0] == hospital.start
    assert result.headline["mean occupied"] == pytest.approx(table["occupied"].mean(), abs=0.05)  # nothing skipped
    assert any("already in progress" in line for line in result.assumptions)


def test_truncated_extract_is_diagnosed():
    hospital = ht.synthetic.make_hospital(seed=2, days=120)
    truncated = hospital.spells[hospital.spells["admitted"] >= hospital.start]  # "admitted on or after" extract
    result = ht.occupancy(truncated, period_start=hospital.start)
    failed = result.diagnostics().query("not passed")
    assert failed["check"].tolist() == ["stays in progress at the period start are in the table"]
    assert "overlap the period" in failed["detail"].iloc[0]
    full = ht.occupancy(hospital.spells, period_start=hospital.start)
    assert result.to_frame()["occupied"].iloc[0] < 0.2 * full.to_frame()["occupied"].iloc[0]
    assert result.headline["mean occupied"] == pytest.approx(full.headline["mean occupied"], rel=0.05)  # warm-up skipped


def test_overlap_extract_without_period_start_is_flagged():
    hospital = ht.synthetic.make_hospital(seed=2, days=200)
    result = ht.occupancy(hospital.spells)
    failed = result.diagnostics().query("not passed")["check"].tolist()
    assert failed == ["starts are spread evenly from the first row"]
    even = ht.occupancy(hospital.spells[hospital.spells["admitted"] >= hospital.start])
    assert even.ok


def test_period_start_after_the_data():
    with pytest.raises(ht.ColumnError, match="after the last time"):
        ht.occupancy(small(), "in_", "out", period_start="2027-01-01")


def test_errors():
    with pytest.raises(ht.ColumnError, match="no rows"):
        ht.occupancy(small().iloc[0:0], "in_", "out")
    with pytest.raises(ht.ColumnError, match="looked for column 'nope'"):
        ht.occupancy(small(), "nope", "out")
    bad = small()
    bad.loc[0, "out"] = pd.Timestamp("2025-12-31")
    with pytest.raises(ht.ColumnError, match="before"):
        ht.occupancy(bad, "in_", "out")
