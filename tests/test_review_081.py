"""Public API checks and proposed reporting contracts for hospitools 0.8.2.

Run with python -m pytest -q test_hospitools_081.py. The last two tests
also specify proposed output columns for risk and cost comparisons.
"""
import math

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


def test_booking_uses_the_observed_mean_even_when_it_is_an_exact_fit():
    data = lists([[("A", 50)] * 4] * 100, gap=10)
    # 20% start fifty minutes late. Mean plan = 10 + 4*50 + 3*10 = 240.
    for col in ["start", "end"]:
        data.loc[data.session % 5 == 0, col] += 50 * MINUTE
    for seed in (0, 1):
        result = plan(data, needed=60, risk=0.25, seed=seed)
        first = result.details["booking rule"].iloc[0]
        assert first["cases per session"] == 4
        assert first["chance of overrun"] == pytest.approx(0.20, abs=0.04)
        assert result.headline[RULE] == 15


def test_historical_rate_cannot_price_work_never_done_in_that_length():
    short = lists([[("short", 30)] * 8] * 50)
    long = lists([[("long", 240)] * 2] * 50, length=480)
    long["session"] += 50
    result = plan(pd.concat([short, long], ignore_index=True), needed=80, session_length=240)
    # The incoming 80 comprise 64 short and 16 long. Even perfect packing needs 24 lists.
    assert result.headline[RULE] >= 24
    assert isinstance(result.headline[HISTORICAL], str)
    assert not result.ok


def test_missing_turnaround_evidence_is_flagged():
    result = plan(lists([[("A", 120)]] * 60), needed=60)
    assert not result.ok
    assert any(not c.passed and "turnaround" in c.name for c in result.checks)


def test_observed_zero_turnaround_is_different_from_no_observations():
    result = plan(lists([[("A", 120)] * 2] * 60), needed=60)
    assert result.ok
    assert result.headline[RULE] == 30


def test_full_guide_includes_every_maximal_mix():
    result = plan(lists([[(name, 60) for name in "ABCD"]] * 60))
    # Four types, four cases and repetition allowed.
    assert len(result.details["booking guide"]) == math.comb(4 + 4 - 1, 4)


def test_an_unattainable_risk_cannot_have_a_recommended_buffer():
    result = plan(lists([[("A", 30)]] * 30 + [[("A", 250)]] * 20), needed=20, risk=0.20)
    assert not result.ok
    assert isinstance(result.headline[RULE], str)
    assert isinstance(result.headline["minutes to leave free for a 20% chance of overrun"], str)


def test_zero_remaining_work_requires_no_sessions_even_if_the_rule_is_infeasible():
    result = plan(lists([[("A", 300)]] * 60), needed=0)
    assert result.headline[RULE] == result.headline[HISTORICAL] == 0


def test_a_full_simulation_chain_is_not_counted_as_an_empty_session():
    result = plan(lists([[("A", 2)] * 100] * 50, length=480), needed=240)
    assert result.headline[RULE] == 1
    assert result.headline["cases per session booked that way"] == 240


def test_scenario_table_includes_the_baseline_for_comparison():
    result = plan(lists([[("A", 50)] * 4] * 60, gap=10), needed=60,
                  scenarios=[ht.Scenario("faster", turnaround=0.5)])
    rows = result.details["scenarios"].set_index("scenario")
    assert rows.loc["baseline", "sessions per week needed"] == result.headline[RULE]


def test_refits_record_whether_a_risk_feasible_rule_was_found():
    data = lists([[("A", 160)], [("A", 160)], [("A", 160)], [("A", 160)], [("A", 280)]] * 20)
    result = plan(data, risk=0.22, needed=60)
    assert 0 < result.headline["refits meeting the risk and fitting all procedures out of 40"] < 40


def test_cost_input_includes_zero_minutes_over_for_on_time_lists():
    data = lists([[("A", 160)]] * 80 + [[("A", 280)]] * 20)
    result = plan(data, risk=0.25)
    trial = result.details["booking rule"].iloc[0]
    assert trial["mean minutes over per session"] == pytest.approx(40 * trial["chance of overrun"])
