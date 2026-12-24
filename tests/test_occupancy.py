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


# ---- against the beds there are --------------------------------------------------------------


@pytest.fixture(scope="module")
def stays_and_start():
    hospital = ht.synthetic.make_hospital(seed=1, days=200, scale=0.3)
    return hospital.spells, hospital.start


def test_a_single_number_of_beds_gives_percentages(stays_and_start):
    stays, start = stays_and_start
    plain = ht.occupancy(stays, period_start=start)
    result = ht.occupancy(stays, period_start=start, capacity=160)
    table = result.to_frame()
    assert (table["capacity"] == 160).all()
    assert table["percent occupied"].to_numpy() == pytest.approx(100 * table["occupied"].to_numpy() / 160)
    assert result.headline["mean percent occupied"] == pytest.approx(100 * plain.headline["mean occupied"] / 160, abs=0.1)
    assert result.headline["share of counts above 92%"] == pytest.approx((table["occupied"] > 0.92 * 160).mean(), abs=0.001)
    assert table["occupied"].tolist() == plain.to_frame()["occupied"].tolist()  # the counts themselves do not change
    assert "capacity" not in plain.to_frame().columns and "mean percent occupied" not in plain.headline


def test_the_longest_run_above_full_is_counted(stays_and_start):
    stays, start = stays_and_start
    result = ht.occupancy(stays, period_start=start, capacity=160, full_at=0.9)
    above = (result.to_frame()["occupied"] > 0.9 * 160).to_numpy()
    longest = max(len(run) for run in "".join("x" if a else " " for a in above).split())
    assert result.headline["longest run of counts above 90%"] == longest


def test_beds_that_open_part_way_through(stays_and_start):
    stays, start = stays_and_start
    opened = start + pd.Timedelta(days=100)
    schedule = pd.DataFrame({"from": [None, opened], "capacity": [150, 170]})
    table = ht.occupancy(stays, period_start=start, capacity=schedule).to_frame()
    assert (table.loc[table["time"] < opened, "capacity"] == 150).all() and (table.loc[table["time"] >= opened, "capacity"] == 170).all()
    with pytest.raises(ht.ColumnError, match="starts after the data do"):
        ht.occupancy(stays, period_start=start, capacity=pd.DataFrame({"from": [opened], "capacity": [170]}))


def test_beds_by_group_give_each_group_a_percentage_and_the_whole_their_sum(stays_and_start):
    stays, start = stays_and_start
    beds = {"Elderly care": 70, "Medical": 80, "Surgical": 40}
    result = ht.occupancy(stays, group="ward_group", period_start=start, capacity=beds)
    table = result.to_frame()
    for name, count in beds.items():
        part = table[table["group"] == name]
        assert (part["capacity"] == count).all() and part["percent occupied"].to_numpy() == pytest.approx(100 * part["occupied"].to_numpy() / count)
    whole = ht.occupancy(stays, period_start=start, capacity=190)
    assert result.headline["mean percent occupied"] == whole.headline["mean percent occupied"]
    as_table = pd.DataFrame({"group": list(beds), "capacity": list(beds.values())})
    pd.testing.assert_frame_equal(ht.occupancy(stays, group="ward_group", period_start=start, capacity=as_table).to_frame(), table)
    # one figure with groups: a percentage for the whole, and none invented for each group
    one = ht.occupancy(stays, group="ward_group", period_start=start, capacity=190)
    assert "percent occupied" not in one.to_frame().columns and "mean percent occupied" in one.headline
    assert any("for the whole only" in line for line in one.assumptions)


def test_more_patients_than_beds_fails_a_check(stays_and_start):
    stays, start = stays_and_start
    result = ht.occupancy(stays, period_start=start, capacity=150)
    check = {c.name: c for c in result.checks}["occupancy never exceeds the beds given"]
    assert check.passed is False and "above capacity" in check.detail and result.headline["peak percent occupied"] > 100
    assert {c.name: c.passed for c in ht.occupancy(stays, period_start=start, capacity=400).checks}["occupancy never exceeds the beds given"] is True


@pytest.mark.parametrize(
    "bad, message",
    [
        (0, "positive number"),
        ("160", "positive number"),
        ({"Medical": 80}, "no capacity for"),
        ({"Elderly care": 70, "Medical": 80, "Surgical": 40, "Paediatric": 10}, "not in the data"),
        (pd.DataFrame({"beds": [160]}), "column called 'capacity'"),
        (pd.DataFrame({"capacity": [160], "ward": ["a"]}), "found \\['ward'\\]"),
        (pd.DataFrame({"from": ["2025-01-01", "2025-01-01"], "capacity": [1, 2]}), "same date"),
    ],
)
def test_capacity_that_cannot_be_used_is_refused_by_name(stays_and_start, bad, message):
    stays, start = stays_and_start
    with pytest.raises(ValueError, match=message):
        ht.occupancy(stays, group="ward_group", period_start=start, capacity=bad)


def test_capacity_by_group_needs_a_group_and_is_recorded(stays_and_start):
    stays, start = stays_and_start
    with pytest.raises(ValueError, match="needs group="):
        ht.occupancy(stays, period_start=start, capacity={"Medical": 80})
    with pytest.raises(ValueError, match="full_at"):
        ht.occupancy(stays, period_start=start, capacity=160, full_at=92)
    schedule = pd.DataFrame({"from": [None, "2025-08-01"], "capacity": [150, 170]})
    settings = ht.occupancy(stays, period_start=start, capacity=schedule).settings
    assert "150" in settings["capacity"] and "2025-08-01" in settings["capacity"] and settings["full_at"] == 0.92


def test_the_usual_shape_of_a_week(stays_and_start):
    stays, start = stays_and_start
    daily = ht.occupancy(stays, period_start=start)
    by_day = daily.details["by weekday"]
    counts = daily.to_frame()
    assert by_day["weekday"].tolist() == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    mondays = counts.loc[counts["time"].dt.day_of_week == 0, "occupied"]
    assert by_day.loc[0, "mean occupied"] == pytest.approx(mondays.mean(), abs=0.05) and by_day.loc[0, "peak occupied"] == mondays.max()
    assert by_day["counts"].sum() == len(counts)
    hourly = ht.occupancy(stays, period_start=start, freq="h")
    shape = hourly.details["by weekday and hour"]
    assert shape.shape == (24, 8) and shape["hour"].tolist() == list(range(24))
    frame = hourly.to_frame()
    noon_tuesdays = frame.loc[(frame["time"].dt.hour == 12) & (frame["time"].dt.day_of_week == 1), "occupied"]
    assert shape.loc[12, "Tuesday"] == pytest.approx(noon_tuesdays.mean(), abs=0.05)
    assert shape["Wednesday"].max() > shape.loc[0, "Wednesday"]  # fuller in the day than at midnight
    assert "by weekday" not in ht.occupancy(stays[stays["admitted"] > stays["admitted"].max() - pd.Timedelta(days=10)]).details
