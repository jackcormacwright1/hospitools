"""The reviewer's six cases against 0.5.0, as given, and a few more beside them (0.5.1).

Independent regression cases for the hospitools 0.5.0 PyPI wheel.

Run with python -m pytest -q test_hospitools_050.py
All inputs are synthetic. Each test describes desired behaviour and fails on
0.5.0. The two cases from the earlier 0.4.3 review are separate.
"""
import numpy as np
import pandas as pd
import pytest

import hospitools as ht


@pytest.fixture(scope="module")
def dept():
    return ht.synthetic.make_ed(seed=1, days=28, scale=0.5)


def test_ed_rejects_a_named_stream_without_a_group_column(dept):
    change = ht.Scenario("divert half of minors", admissions=0.5, groups="minors")
    opts = dict(seen="seen", staff=dept.staff, weeks=8, refits=0, scenarios=[change])
    valid = ht.ed(dept.attendances, group="stream", **opts)
    visits = valid.details["compared"].set_index("scenario")["attendances per day"]
    assert visits[change.name] < visits["baseline"]
    with pytest.raises((ValueError, ht.ColumnError), match="(?i)group|stream"):
        ht.ed(dept.attendances, **opts)


def test_ed_warns_when_an_entire_stream_has_no_first_contact_times(dept):
    t = dept.attendances.copy()
    t["path"] = np.where(t.attendance_id % 40 == 0, "minor", "main")
    t.loc[t.path == "minor", "seen"] = pd.NaT
    # A legitimate fallback would also need to be documented for this group.
    try:
        r = ht.ed(t, staff=dept.staff, seen="seen", group="path", weeks=8, refits=0)
    except (ValueError, ht.ColumnError) as exc:
        assert any(w in str(exc).lower() for w in ("seen", "minor", "stream", "contact"))
        return
    bad = r.diagnostics().query("not passed")
    assert not bad.empty, r.details["fit"].query("group == 'minor'").to_string(index=False)


def test_ed_checks_combined_demand_before_simulation(dept):
    # Both components are below the limit. Their product is 2.25, above it.
    change = ht.Scenario.combine("both", ht.Scenario("a", admissions=1.5),
                                 ht.Scenario("b", admissions=1.5))
    with pytest.raises((ValueError, ht.ColumnError), match="(?i)double|twice|arrival|demand|factor|multipl"):
        ht.ed(dept.attendances, staff=10, minutes=30, scenarios=[change], weeks=8, refits=0)


def test_ed_zero_arrivals_are_handled_explicitly(dept):
    change = ht.Scenario("closed", admissions=0)
    try:
        r = ht.ed(dept.attendances, staff=10, minutes=30, scenarios=[change], weeks=8, refits=0)
    except (ValueError, ht.ColumnError) as exc:
        assert any(w in str(exc).lower() for w in ("zero", "arrival", "patient", "attendance", "demand"))
        return
    row = r.details["compared"].set_index("scenario").loc[change.name]
    assert row["attendances per day"] == 0
    assert pd.isna(row["mean wait (minutes)"])


def test_no_historical_range_cannot_verify_an_agreed_total():
    t = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=120), "count": 100})
    try:
        r = ht.forecast(t, when="date", value="count", horizon=28, total=50000)
    except (ValueError, ht.ColumnError) as exc:
        assert "total" in str(exc).lower()
        return
    checks = r.diagnostics()
    support = checks[checks.check == "the agreed total is one the history supports"]
    assert not r.ok and not support.passed.any(), checks.to_string(index=False)


def test_positive_total_without_a_pattern_is_rejected_clearly():
    t = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=210), "count": 0})
    with pytest.raises((ValueError, ht.ColumnError), match="(?i)zero|total|scale|pattern|positive"):
        ht.forecast(t, when="date", value="count", horizon=28, total=500,
                    methods=["recent average"])


# ---- beside the reviewer's cases ---------------------------------------------------------------------


def test_one_stream_can_be_taken_to_nothing_and_parts_for_different_streams_are_not_multiplied_together(dept):
    none = ht.Scenario("no minors", admissions=0, groups="minors")
    apart = ht.Scenario.combine("both up", ht.Scenario("a", admissions=1.5, groups="minors"), ht.Scenario("b", admissions=1.6, groups="majors"))
    made = ht.ed(dept.attendances, group="stream", staff=10, minutes=30, weeks=8, refits=0, scenarios=[none, apart])
    by = made.details["compared"].set_index("scenario")["attendances per day"]
    assert by["no minors"] == pytest.approx(0.45 * by["baseline"], rel=0.1)
    assert by["both up"] == pytest.approx(1.55 * by["baseline"], rel=0.1)
    together = ht.Scenario.combine("same stream twice", ht.Scenario("a", admissions=1.5, groups="minors"), ht.Scenario("b", admissions=1.5, groups="minors"))
    with pytest.raises(ValueError, match="2.25"):
        ht.ed(dept.attendances, group="stream", staff=10, minutes=30, weeks=8, refits=0, scenarios=[together])
    ranged = ht.Scenario.combine("ranges", ht.Scenario("a", admissions=(1.0, 1.5)), ht.Scenario("b", admissions=(1.0, 1.5)))
    with pytest.raises(ValueError, match="more than doubles"):  # the top of the ranges together, not each alone
        ht.ed(dept.attendances, staff=10, minutes=30, weeks=8, refits=0, scenarios=[ranged])


def test_a_group_whose_times_are_not_like_the_ones_it_borrows_fails_the_check_on_its_own_fit(dept):
    t = dept.attendances.copy()
    quick = t["attendance_id"] % 10 == 0  # a tenth of patients, seen somewhere the column does not record, and gone in half an hour
    t["path"] = np.where(quick, "streamed away", "main")
    t.loc[quick, "seen"] = pd.NaT
    t.loc[quick, "departed"] = t.loc[quick, "arrived"] + pd.Timedelta(minutes=30)
    made = ht.ed(t, staff=dept.staff, seen="seen", group="path", weeks=8, refits=0)
    failed = {c.name: c.detail for c in made.checks if not c.passed}
    assert "'streamed away'" in failed["every group has first-seen times of its own"]
    assert "'streamed away'" in failed["each group's simulated times match its own in your table"]
    whole = ht.ed(dept.attendances, staff=dept.staff, seen="seen", group="stream", weeks=8, refits=0)
    assert {c.name: c.passed for c in whole.checks}["each group's simulated times match its own in your table"] is True


def test_an_agreed_total_with_a_range_to_set_it_beside_still_passes_and_zero_is_refused_with_groups_too():
    rng = np.random.default_rng(1)
    t = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=400), "count": rng.poisson(100, 400), "site": "a"})
    near = ht.forecast(t, when="date", value="count", how="sum", horizon=28, total=2850)
    assert {c.name: c.passed for c in near.checks}["the agreed total is one the history supports"] is True
    with pytest.raises(ValueError, match="no pattern"):
        ht.forecast(t.assign(count=0), when="date", value="count", how="sum", horizon=28, total=500, group="site", methods=["recent average"])
