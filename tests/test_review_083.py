"""Regression proposals for the 0.8.3 theatre simulator, using synthetic data.

Run with python -m pytest -q test_hospitools_083.py.
"""
import pandas as pd
import pytest

import hospitools as ht

MINUTE = pd.Timedelta(minutes=1)
HISTORICAL = "sessions per week needed, booked as now"
RULE = "sessions per week needed, booked to the rule"


def lists(patterns, length=240, gap=0):
    rows = []
    for index, pattern in enumerate(patterns):
        opens = pd.Timestamp("2026-01-05 08:00") + pd.Timedelta(days=index)
        cursor = opens
        for name, minutes in pattern:
            rows.append((index, opens, opens + length * MINUTE, cursor, cursor + minutes * MINUTE, name))
            cursor += (minutes + gap) * MINUTE
    return pd.DataFrame(rows, columns=["session", "open", "close", "start", "end", "procedure"])


def plan(data, **kwargs):
    defaults = dict(session="session", start="start", end="end", session_start="open",
                    session_end="close", procedure="procedure", runs=2000, seed=0)
    return ht.sessions(data, **(defaults | kwargs))


UNCHANGED = "chance of overrun with the booking unchanged"


@pytest.fixture(scope="module")
def pairs():
    # Each baseline list holds exactly two cases in the model, regardless
    # of which of the two procedures the random stream draws.
    return lists([[("L", 110), ("S", s)] for s in [95, 105] * 300], gap=10)


@pytest.mark.parametrize("allow_late,expected", [(False, 0.125), (True, 0.50)])
def test_the_same_pairs_are_replayed_even_when_the_scenario_defers_cases(pairs, allow_late, expected):
    result = plan(pairs, runs=4000, late_finish=allow_late, scenarios=[ht.Scenario("slow", turnaround=3)])
    rows = result.details["scenarios"].set_index("scenario")
    assert rows.loc["baseline", "cases per session"] == 2
    assert rows.loc["baseline", "chance of overrun"] == 0
    # At 30 minutes between cases, only L followed by S taking 105 minutes
    # can overrun with the stopping rule. P = 1/2 * 1/2 * 1/2.
    # If lists can run late, LL and S(105) then L also overrun.
    assert rows.loc["slow", UNCHANGED] == pytest.approx(expected, abs=.012)


@pytest.fixture(scope="module")
def oversized():
    data = lists([[("A", 60)] * 4] * 95 + [[("B", 260)]] * 10)
    return plan(data, needed=60, session_cost=1200, scenarios=[ht.Scenario("faster", turnaround=.5)])


def test_no_weekly_price_for_a_plan_the_headline_refuses(oversized):
    assert isinstance(oversized.headline[RULE], str)
    assert not oversized.ok
    table = oversized.details["booking rule"]
    assert table["sessions per week needed"].isna().all()
    assert table["cost per week"].isna().all()
    assert isinstance(oversized.headline[HISTORICAL], float)


def test_no_recommended_booking_when_a_procedure_exceeds_the_session(oversized):
    assert "cost per completed treatment booked that way" not in oversized.headline
    assert isinstance(oversized.headline["minutes to leave free for a 20% chance of overrun"], str)
    assert oversized.details["scenarios"]["cases per session"].isna().all()


def test_rare_eligible_starts_either_preserve_the_mix_or_flag_truncation():
    # One booking per list. Half take 120 minutes, half take 240.
    # Only one start in a thousand is on time. The long cases must wait.
    data = lists([[("S", 120)], [("L", 240)]] * 500)
    data.loc[data.session > 0, ["start", "end"]] += 10 * MINUTE
    r = plan(data, gap_minutes=0, late_finish=False, needed=60, session_cost=1200, runs=4000)
    weekly = r.headline[RULE]
    if isinstance(weekly, str):
        assert not r.ok
        assert r.details["booking rule"]["cost per week"].isna().all()
        assert "limit" in weekly.lower() or "truncat" in weekly.lower()
    else:
        # 30 short cases take 30 lists and 30 long ones take 30 * 1000 in expectation.
        assert weekly == pytest.approx(30030, rel=.1)


def test_half_the_starts_on_time_is_still_estimable():
    data = lists([[("S", 120)], [("L", 240)]] * 500)
    data.loc[data.session % 4 < 2, ["start", "end"]] += 10 * MINUTE
    r = plan(data, gap_minutes=0, late_finish=False, needed=60)
    assert r.headline[RULE] == pytest.approx(90, rel=.04)


def test_distinct_absences_in_synthetic_lists_are_identifiable():
    data = ht.synthetic.make_theatres(seed=0, weeks=52, absent=.1).cases
    assert not data.duplicated().any()
    r = ht.sessions(data, session="session_id", session_start="session_start",
                    session_end="session_end", start="case_start", end="case_end",
                    procedure="procedure", outcome="outcome", completed="completed",
                    absent="did not attend", needed=50, late_finish=False)
    assert r.headline["bookings"] == len(data)
    assert r.ok


# ---- added with the fixes in 0.8.4 -----------------------------------------------------------------------------------
@pytest.mark.parametrize("allow_late", [False, True])
def test_a_scenario_that_changes_nothing_leaves_unchanged_lists_at_the_baseline_risk(allow_late):
    theatres = ht.synthetic.make_theatres(seed=3, weeks=40)
    result = ht.sessions(theatres.cases, session="session_id", start="case_start", end="case_end", session_start="session_start",
                         session_end="session_end", procedure="procedure", late_finish=allow_late, scenarios=[ht.Scenario("same", turnaround=1.0)])
    rows = result.details["scenarios"].set_index("scenario")
    assert rows.loc["same", UNCHANGED] == rows.loc["baseline", "chance of overrun"]


def test_a_case_that_starts_one_day_in_four_is_followed_to_its_end():
    data = lists([[("S", 120)], [("L", 240)]] * 500)
    data.loc[data.session % 4 < 3, ["start", "end"]] += 10 * MINUTE
    r = plan(data, gap_minutes=0, late_finish=False, needed=60)
    # 30 short cases take a list each; 30 long ones take four each
    assert r.headline[RULE] == pytest.approx(150, rel=.05)
    assert "every line of work was followed to its end" not in [check.name for check in r.checks]
    assert "work followed to its end" not in r.details["booking rule"]


def test_everything_about_an_oversized_procedure_agrees(oversized):
    assert oversized.headline["refits meeting the risk and fitting all procedures out of 40"] == 0
    assert "every procedure fits in a session" in [check.name for check in oversized.checks if not check.passed]
    scenarios = oversized.details["scenarios"]
    assert "sessions per week needed" not in scenarios or scenarios["sessions per week needed"].isna().all()
    assert "cost per week booked that way" not in oversized.headline


def test_synthetic_bookings_are_told_apart_and_the_plain_table_is_as_it_was():
    with_absence = ht.synthetic.make_theatres(seed=4, weeks=20, absent=0.2).cases
    assert with_absence["booking_id"].is_unique
    assert "booking_id" not in ht.synthetic.make_theatres(seed=4, weeks=20).cases
