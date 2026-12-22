import numpy as np
import pandas as pd
import pytest

import hospitools as ht


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=1, days=365)


def test_same_seed_gives_the_same_hospital():
    a = ht.synthetic.make_hospital(seed=7, days=30)
    b = ht.synthetic.make_hospital(seed=7, days=30)
    pd.testing.assert_frame_equal(a.spells, b.spells)
    pd.testing.assert_frame_equal(a.ed_attendances, b.ed_attendances)


def test_different_seeds_differ():
    a = ht.synthetic.make_hospital(seed=1, days=30)
    b = ht.synthetic.make_hospital(seed=2, days=30)
    assert len(a.ed_attendances) != len(b.ed_attendances) or not a.ed_attendances["arrived"].equals(b.ed_attendances["arrived"])


def test_tables_have_the_documented_columns(hospital):
    assert list(hospital.spells.columns) == [
        "spell_id", "patient_id", "admitted", "discharged", "admission_method", "ward_group", "age", "attendance_id",
    ]
    assert list(hospital.ed_attendances.columns) == [
        "attendance_id", "patient_id", "arrived", "departed", "acuity", "admitted", "age",
    ]
    assert hospital.spells["spell_id"].is_unique
    assert hospital.ed_attendances["attendance_id"].is_unique


def test_intervals_are_valid(hospital):
    ht.check_interval(hospital.spells, "admitted", "discharged")
    ht.check_interval(hospital.ed_attendances, "arrived", "departed", allow_open=False)


def test_everything_overlaps_the_period(hospital):
    assert hospital.ed_attendances["arrived"].min() >= hospital.start
    assert hospital.ed_attendances["arrived"].max() < hospital.end
    assert hospital.spells["admitted"].max() < hospital.end
    assert hospital.spells["discharged"].dropna().max() < hospital.end
    assert hospital.spells["discharged"].dropna().min() >= hospital.start


def test_hospital_is_full_on_day_one(hospital):
    already_in = hospital.spells[hospital.spells["admitted"] < hospital.start]
    assert len(already_in) > 300
    result = ht.occupancy(hospital.spells, period_start=hospital.start)
    table = result.to_frame()
    first_week = table["occupied"].iloc[:7].mean()
    assert first_week == pytest.approx(table["occupied"].mean(), rel=0.10)


def test_no_run_in_gives_an_empty_start():
    empty = ht.synthetic.make_hospital(seed=1, days=120, run_in_days=0)
    assert empty.spells["admitted"].min() >= empty.start
    table = ht.occupancy(empty.spells).to_frame()
    assert table["occupied"].iloc[0] < 0.3 * table["occupied"].iloc[-30:].mean()


def test_open_stays_exist_and_are_recent(hospital):
    still_in = hospital.spells[hospital.spells["discharged"].isna()]
    assert len(still_in) > 0
    assert (hospital.end - still_in["admitted"]).median() < pd.Timedelta(days=30)


def test_every_emergency_spell_follows_an_admitted_attendance(hospital):
    all_emergency = hospital.spells[hospital.spells["admission_method"] == "emergency"]
    emergency = all_emergency[all_emergency["admitted"] >= hospital.start + pd.Timedelta(days=3)]
    assert emergency["attendance_id"].notna().all()
    before = all_emergency[all_emergency["admitted"] < hospital.start - pd.Timedelta(days=3)]
    assert before["attendance_id"].isna().all()  # their attendances fall outside the period
    linked = emergency.merge(hospital.ed_attendances, on="attendance_id", suffixes=("", "_ed"))
    assert len(linked) == len(emergency)
    assert linked["admitted_ed"].all()
    assert (linked["admitted"] == linked["departed"]).all()
    assert (linked["age"] == linked["age_ed"]).all()
    elective = hospital.spells[hospital.spells["admission_method"] == "elective"]
    assert elective["attendance_id"].isna().all()
    assert (elective["admitted"].dt.day_of_week < 5).all()


def test_recovers_ed_demand_and_conversion(hospital):
    truth = hospital.truth
    daily = hospital.ed_attendances.groupby(hospital.ed_attendances["arrived"].dt.normalize()).size()
    assert daily.mean() == pytest.approx(truth["ed_mean_daily_attendances"], rel=0.02)
    assert hospital.ed_attendances["admitted"].mean() == pytest.approx(truth["ed_overall_admit_probability"], rel=0.03)
    by_day = daily.groupby(daily.index.day_of_week).mean()
    assert by_day.idxmax() == 0  # Monday is the busiest day in the truth


def test_recovers_winter_peak(hospital):
    daily = hospital.ed_attendances.groupby(hospital.ed_attendances["arrived"].dt.normalize()).size()
    january = daily[daily.index.month == 1].mean()
    july = daily[daily.index.month == 7].mean()
    assert january / july == pytest.approx(1.06 / 0.94, rel=0.04)


def test_recovers_length_of_stay_medians(hospital):
    spells = hospital.spells.dropna(subset=["discharged"])
    spells = spells[spells["admitted"] >= hospital.start]  # stays kept from the run-in are the long ones only
    spells = spells[spells["admitted"] < hospital.end - pd.Timedelta(days=90)]  # avoid losing long stays to the cut-off
    los = ht.length_of_stay(spells, "admitted", "discharged")
    for group in ("Medical", "Elderly care"):
        pick = (spells["admission_method"] == "emergency") & (spells["ward_group"] == group)
        assert los[pick].median() == pytest.approx(hospital.truth["los_median_days"][("emergency", group)], rel=0.10)


def test_ward_group_shares(hospital):
    emergency = hospital.spells[
        (hospital.spells["admission_method"] == "emergency") & (hospital.spells["admitted"] >= hospital.start)
    ]
    shares = emergency["ward_group"].value_counts(normalize=True)
    for group, expected in hospital.truth["emergency_ward_group_share"].items():
        assert shares[group] == pytest.approx(expected, abs=0.02)


def test_scale_changes_the_size():
    small = ht.synthetic.make_hospital(seed=1, days=60, scale=0.5)
    full = ht.synthetic.make_hospital(seed=1, days=60, scale=1.0)
    assert len(small.ed_attendances) == pytest.approx(len(full.ed_attendances) / 2, rel=0.05)


def test_bad_arguments():
    with pytest.raises(ValueError):
        ht.synthetic.make_hospital(days=0)
    with pytest.raises(ValueError):
        ht.synthetic.make_hospital(scale=0)
    with pytest.raises(ValueError):
        ht.synthetic.make_hospital(run_in_days=-1)
