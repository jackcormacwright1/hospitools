import pandas as pd
import pytest

import hospitools as ht


def stays():
    return pd.DataFrame({
        "AdmDate": ["2026-01-01 09:00", "2026-01-02 14:30", "2026-01-05 08:00"],
        "DischDate": ["2026-01-03 09:00", "2026-01-02 20:30", None],
        "WardType": ["Surgical", "Medical", "Medical"],
        "Other": [1, 2, 3],
    })


MAPPING = {"admitted": "AdmDate", "discharged": "DischDate", "group": "WardType"}
ROLES = ["admitted", "discharged", "group"]


def resolved():
    return ht.resolve_columns(stays(), ROLES, MAPPING, datetimes=["admitted", "discharged"])


def test_resolve_renames_and_drops_unused_columns():
    out = resolved()
    assert list(out.columns) == ROLES
    assert pd.api.types.is_datetime64_any_dtype(out["admitted"])
    assert out["group"].tolist() == ["Surgical", "Medical", "Medical"]


def test_role_falls_back_to_its_own_name():
    table = stays().rename(columns={"WardType": "group"})
    out = ht.resolve_columns(table, ROLES, {"admitted": "AdmDate", "discharged": "DischDate"})
    assert "group" in out.columns


def test_original_table_is_not_changed():
    table = stays()
    ht.resolve_columns(table, ROLES, MAPPING, datetimes=["admitted"])
    assert table["AdmDate"].tolist()[0] == "2026-01-01 09:00"


def test_missing_column_names_the_role_and_column():
    with pytest.raises(ht.ColumnError, match="'discharged'.*'Discharge'"):
        ht.resolve_columns(stays(), ROLES, {**MAPPING, "discharged": "Discharge"})


def test_unknown_role_in_mapping():
    with pytest.raises(ht.ColumnError, match="does not use"):
        ht.resolve_columns(stays(), ROLES, {**MAPPING, "ward": "WardType"})


def test_bad_date_reports_the_row():
    table = stays()
    table.loc[1, "AdmDate"] = "not a date"
    with pytest.raises(ht.ColumnError, match=r"'AdmDate'.*\[1\]"):
        ht.resolve_columns(table, ROLES, MAPPING, datetimes=["admitted"])


def test_not_a_dataframe():
    with pytest.raises(ht.ColumnError, match="DataFrame"):
        ht.resolve_columns([1, 2, 3], ROLES)


def test_interval_allows_open_stays_by_default():
    ht.check_interval(resolved(), "admitted", "discharged")
    with pytest.raises(ht.ColumnError, match="missing"):
        ht.check_interval(resolved(), "admitted", "discharged", allow_open=False)


def test_interval_catches_discharge_before_admission():
    out = resolved()
    out.loc[0, "discharged"] = pd.Timestamp("2025-12-31")
    with pytest.raises(ht.ColumnError, match=r"before.*\[0\]"):
        ht.check_interval(out, "admitted", "discharged")


def test_length_of_stay_in_days_and_hours():
    los = ht.length_of_stay(resolved(), "admitted", "discharged")
    assert los.iloc[0] == pytest.approx(2.0)
    assert los.iloc[1] == pytest.approx(0.25)
    assert pd.isna(los.iloc[2])
    hours = ht.length_of_stay(resolved(), "admitted", "discharged", unit="hours")
    assert hours.iloc[1] == pytest.approx(6.0)


def test_length_of_stay_rejects_unknown_unit():
    with pytest.raises(ValueError):
        ht.length_of_stay(resolved(), "admitted", "discharged", unit="weeks")
