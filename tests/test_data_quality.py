"""data_quality: every fault looked for at once, nothing refused, nothing changed."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hospitools as ht
from hospitools import ColumnError


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def tidy():
    return ht.synthetic.make_hospital(seed=1, days=365, scale=0.4)


@pytest.fixture(scope="module")
def untidy():
    return ht.synthetic.make_hospital(seed=1, days=365, scale=0.4, mess=0.5)


def failed(report):
    return {check.name for check in report.checks if not check.passed}


def rows(report, name):
    table = report.to_frame()
    return int(table.loc[table["check"] == name, "rows"].iloc[0])


@pytest.mark.parametrize("seed", [1, 2, 3, 5])
def test_real_long_stays_still_open_are_not_called_lost_discharges(seed):
    hospital = ht.synthetic.make_hospital(seed=seed, days=365)  # big enough to have a few patients in for months
    report = ht.data_quality(hospital.spells, start="admitted", end="discharged", id="spell_id", group="ward_group", period_end=hospital.end)
    assert report.ok
    said = report.diagnostics().set_index("check")["detail"]["rows with no 'discharged' are recent enough to be still open"]
    assert "would be expected to be" in said


def test_the_tidy_tables_pass_everything(tidy):
    stays = ht.data_quality(tidy.spells, start="admitted", end="discharged", id="spell_id", group="ward_group", value="age",
                            period_start=tidy.start, period_end=tidy.end)
    assert stays.ok and stays.headline["checks failed"] == 0 and stays.headline["checks run"] == len(stays.to_frame()) >= 18
    attendances = ht.data_quality(tidy.ed_attendances, start="arrived", end="departed", id="attendance_id", value="age",
                                  period_start=tidy.start, period_end=tidy.end)
    assert attendances.ok
    department = ht.synthetic.make_ed(seed=1, days=56, scale=0.5)
    assert ht.data_quality(department.attendances, start="arrived", end="departed", id="attendance_id", group="stream").ok


def test_every_planted_fault_is_found_and_counted(untidy):
    planted = untidy.faults.set_index(["table", "fault"])["rows"]
    stays = ht.data_quality(untidy.spells, start="admitted", end="discharged", id="spell_id", group="ward_group", period_end=untidy.end)
    assert failed(stays) == {
        "rows with no 'discharged' are recent enough to be still open",
        "'discharged' has a time of day on every row, or on none",
        "no row is an exact copy of another",
        "no value of 'spell_id' appears twice",
        "each value of 'ward_group' is spelt one way",
        "every value of 'ward_group' runs the whole length of the table",
    }
    assert rows(stays, "no row is an exact copy of another") == planted["spells", "row copied"]
    assert rows(stays, "no value of 'spell_id' appears twice") == planted["spells", "row copied"]
    lost = planted["spells", "discharge never recorded"]
    assert lost <= rows(stays, "rows with no 'discharged' are recent enough to be still open") <= 1.25 * lost  # and a few real long stays
    stamped = planted["spells", "discharge stamped with a date and no time"]
    assert 0.9 * stamped <= rows(stays, "'discharged' has a time of day on every row, or on none") <= 1.05 * stamped
    said = stays.diagnostics().set_index("check")["detail"]
    assert "'Elderly care' stops on" in said["every value of 'ward_group' runs the whole length of the table"]
    assert "'Care of the elderly' starts on" in said["every value of 'ward_group' runs the whole length of the table"]
    assert "'Medical' / 'medical '" in said["each value of 'ward_group' is spelt one way"]

    attendances = ht.data_quality(untidy.ed_attendances, start="arrived", end="departed", id="attendance_id", period_end=untidy.end)
    assert failed(attendances) == {
        "every week has about the usual number of rows",
        "no row is an exact copy of another",
        "no value of 'attendance_id' appears twice",
    }
    week = next(f for _, f in untidy.faults[["table", "fault"]].itertuples(index=False) if "missing" in f).split()[5]
    thin = attendances.details["rows by week"].query("`looks incomplete`")
    assert [f"{w:%Y-%m-%d}" for w in thin["week"]] == [week]


def test_nothing_is_changed_and_the_order_of_rows_does_not_matter(untidy):
    before = untidy.spells.copy()
    first = ht.data_quality(untidy.spells, start="admitted", end="discharged", id="spell_id", group="ward_group", period_end=untidy.end)
    pd.testing.assert_frame_equal(untidy.spells, before)
    shuffled = untidy.spells.sample(frac=1, random_state=2)
    second = ht.data_quality(shuffled, start="admitted", end="discharged", id="spell_id", group="ward_group", period_end=untidy.end)
    assert first.to_frame()[["check", "passed", "rows"]].equals(second.to_frame()[["check", "passed", "rows"]])


def test_dates_the_tools_would_refuse_are_reported_not_raised():
    table = pd.DataFrame({"in": ["03/04/2025", "05/06/2025"] * 20, "out": ["2025-04-05", "not a date"] * 20})
    report = ht.data_quality(table, start="in", end="out")
    said = report.diagnostics().set_index("check")["detail"]
    assert "could be day-first or month-first" in said["'in' can be read as dates"]
    assert "not dates" in said["'out' can be read as dates"]
    assert not report.ok and "first start" not in report.headline


def small(**columns):
    n = 200
    base = {
        "start": pd.date_range("2025-01-01 09:30", periods=n, freq="6h")
        + pd.to_timedelta(np.random.default_rng(0).integers(0, 180, n), unit="m"),
        "patient": np.arange(n),
        "ward": ["A", "B"] * (n // 2),
        "cost": np.linspace(10, 20, n),
    }
    base["end"] = base["start"] + pd.Timedelta(hours=30)
    return pd.DataFrame(base | columns)


def test_faults_in_a_small_table_each_fail_their_own_check_and_no_other():
    assert ht.data_quality(small(), "start", "end", person="patient", group="ward", value="cost").ok

    table = small()
    table.loc[5, "end"] = table.loc[5, "start"] - pd.Timedelta(hours=1)
    assert failed(ht.data_quality(table, "start", "end")) == {"no row has 'end' before 'start'"}

    table = small()
    table.loc[[3, 4], "start"] = pd.NaT
    assert failed(ht.data_quality(table, "start", "end")) == {"every row has a value in 'start'"}

    table = small()
    table.loc[10:40, "start"] = table.loc[10:40, "start"].dt.normalize()
    assert failed(ht.data_quality(table, "start")) == {"'start' has a time of day on every row, or on none"}

    table = small(patient=np.arange(200) // 2)  # each patient twice, six hours apart, for thirty hours each
    report = ht.data_quality(table, "start", "end", person="patient")
    assert failed(report) == {"nobody is in two places at once"} and rows(report, "nobody is in two places at once") == 100

    table = small()
    table.loc[7, "cost"] = 1e6
    table["cost"] = table["cost"].astype(object)
    table.loc[8, "cost"] = "n/a"
    table.loc[9, "cost"] = None
    assert failed(ht.data_quality(table, "start", value="cost")) == {
        "every value in 'cost' is a number", "no value in 'cost' is missing", "no value in 'cost' is far outside the rest",
    }

    table = small()
    table.loc[50:, "end"] = table.loc[50:, "end"].dt.normalize() + pd.Timedelta(hours=23, minutes=59)
    assert failed(ht.data_quality(table, "start", "end")) == {"no one time of day is overused in 'end'"}

    table = small()
    table.loc[20, "end"] = table.loc[20, "start"] + pd.Timedelta(days=500)
    table.loc[21:30, "end"] = table.loc[21:30, "start"]
    assert failed(ht.data_quality(table, "start", "end")) == {"no row lasts more than a year", "few rows last no time at all"}

    late = ht.data_quality(small(), "start", period_end="2025-02-01")
    assert failed(late) == {"no row starts after the period ends"}


def test_what_cannot_be_looked_at_is_refused():
    with pytest.raises(ColumnError, match="no column called 'begun' .given as start=."):
        ht.data_quality(small(), "begun")
    with pytest.raises(ColumnError, match="the table has no rows"):
        ht.data_quality(small().head(0), "start")
    with pytest.raises(ColumnError, match="expected a pandas DataFrame"):
        ht.data_quality([1, 2], "start")
    with pytest.raises(ColumnError, match="period_end must be after period_start"):
        ht.data_quality(small(), "start", period_start="2025-03-01", period_end="2025-02-01")


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_the_chart_of_rows_by_week_draws(untidy, backend):
    report = ht.data_quality(untidy.ed_attendances, start="arrived", period_end=untidy.end)
    assert report.plot(backend=backend) is not None
    assert report.settings["column used as start"] == "arrived"
