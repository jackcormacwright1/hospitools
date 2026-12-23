import pandas as pd
import pytest

import hospitools as ht
from hospitools._core import DAY, HOUR, moments, read_intervals, steps, to_step, whole_weeks


def test_steps_start_inside_the_period_and_never_reach_past_its_end():
    monday = pd.Timestamp("2026-01-05")
    assert steps(monday, monday + 3 * DAY, DAY).strftime("%d").tolist() == ["05", "06", "07"]
    assert len(steps(monday, monday + pd.Timedelta(hours=5, minutes=59), HOUR)) == 5  # the part-hour is not a step
    assert len(steps(monday, monday, DAY)) == 0 and len(steps(monday, monday - DAY, DAY)) == 0
    assert steps(monday, monday + DAY, to_step("15min")).size == 96


def test_weeks_are_whole_and_run_monday_to_sunday():
    wednesday = pd.Timestamp("2026-01-07")
    weeks = whole_weeks(wednesday, pd.Timestamp("2026-02-01"))  # 1 February 2026 is a Sunday
    assert weeks.strftime("%Y-%m-%d").tolist() == ["2026-01-12", "2026-01-19"]  # the last week lacks its Sunday
    assert whole_weeks(wednesday, pd.Timestamp("2026-02-02")).size == 3


def test_counts_are_labelled_with_the_moment_they_are_taken_at():
    grid = moments(pd.Timestamp("2026-01-05 09:30"), pd.Timestamp("2026-01-07 18:00"), DAY)
    assert grid.strftime("%Y-%m-%d %H:%M").tolist() == ["2026-01-06 00:00", "2026-01-07 00:00"]


def test_to_step_refuses_what_is_not_a_fixed_length():
    assert to_step("D") == DAY and to_step("h") == HOUR
    for bad in ("W", "MS", "fortnight", None):
        with pytest.raises(ValueError, match="fixed step"):
            to_step(bad)


def test_intervals_apply_the_shared_rules_once():
    table = pd.DataFrame(
        {
            "In": ["2026-01-05 09:00", "2026-01-06 10:00", "2026-01-07 11:00", None],
            "Out": ["2026-01-06 09:00", " ", "2026-01-09 11:00", "2026-01-09 12:00"],
            "Ward": ["A", None, "B", "A"],
            "Flag": ["Y", "n", "", "Y"],
            "Cost": [1.0, 2.0, 3.0, 4.0],
            "Unused": [1, 2, 3, 4],
        }
    )
    with pytest.raises(ht.ColumnError, match=r"'In' is missing at rows \[3\]"):
        read_intervals(table, "In", "Out")
    read = read_intervals(
        table, "In", "Out", streams={"group": "Ward", "split": None}, flags=["Flag"], values={"value": "Cost"},
        period_start="2026-01-05", period_end=pd.Timestamp("2026-01-10", tz="UTC"), drop_undated=True,
    )
    assert read.undated == 1 and len(read.data) == 3
    assert read.data["end"].isna().tolist() == [False, True, False]  # a blank end is an open interval
    assert read.data["group"].tolist() == ["A", "(missing)", "B"] and read.missing_streams == {"group": 1}
    assert read.data["flag:Flag"].tolist() == [True, False, False] and read.empty_flags == {"Flag": 1}
    assert "Flag" not in read.data.columns  # a caller's column never sits under its own name, where it could collide
    assert read.data["value"].tolist() == [1.0, 2.0, 3.0]
    assert (read.period_start, read.period_end) == (pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-10"))
    assert read.columns_used == 5 and "split" not in read.data.columns
    assert read.has_end and not read_intervals(table.dropna(subset=["In"]), "In").has_end
    with pytest.raises(ht.ColumnError, match="'Out' is before 'In'"):
        read_intervals(table.assign(Out="2026-01-01"), "In", "Out", drop_undated=True)
    with pytest.raises(ht.ColumnError, match="period_end must be after period_start"):
        read_intervals(table, "In", period_start="2026-02-01", period_end="2026-01-01", drop_undated=True)


def test_every_tool_labels_time_the_same_way():
    days = pd.date_range("2026-01-05", periods=84, freq="D")  # twelve whole weeks from a Monday
    stays = pd.DataFrame({"admitted": days + pd.Timedelta(hours=9), "discharged": days + pd.Timedelta(days=1, hours=9)})
    end = pd.Timestamp("2026-03-30")
    stays.loc[stays["discharged"] >= end, "discharged"] = pd.NaT
    # a count at a moment carries that moment
    occupied = ht.occupancy(stays, period_start="2026-01-05").to_frame()
    assert occupied["time"].iloc[0] == pd.Timestamp("2026-01-05") and occupied["occupied"].iloc[0] == 0
    assert occupied.set_index("time").loc["2026-01-06", "occupied"] == 1
    # a total over a step carries the start of the step, and the future starts at the end of the period
    daily = ht.forecast(stays, when="admitted", period_end=end, horizon=7).to_frame()
    assert daily.query("kind == 'observed'")["time"].iloc[[0, -1]].tolist() == [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-03-29")]
    assert daily.query("kind == 'forecast'")["time"].iloc[0] == end
    weekly = ht.forecast(stays, when="admitted", period_end=end, freq="W", horizon=2).to_frame()
    assert (weekly["time"].dt.day_of_week == 0).all() and weekly.query("kind == 'forecast'")["time"].iloc[0] == end
    # the first simulated night is counted at the midnight that closes the first day after the period
    beds = ht.beds(stays, period_start="2026-01-05", period_end=end, start_from="current", horizon=3, runs=20, refits=0).to_frame()
    assert beds["time"].tolist() == [end + pd.Timedelta(days=k) for k in (1, 2, 3)]
