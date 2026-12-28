"""Independent theatre checks for 0.8.0. Run with python -m pytest -q test_hospitools_080.py."""
import numpy as np
import pandas as pd
import pytest

import hospitools as ht

MINUTE = pd.Timedelta(minutes=1)
AS_NOW = "sessions per week needed, booked as now"
TO_RULE = "sessions per week needed, booked to the rule"


def lists(patterns, length=240, gap=0, late=0):
    rows = []
    for i, pattern in enumerate(patterns):
        start = pd.Timestamp("2026-01-05 08:00") + pd.Timedelta(days=i)
        t = start + late * MINUTE
        for name, minutes in pattern:
            rows.append((i, start, start + length * MINUTE, t, t + minutes * MINUTE, name))
            t += (minutes + gap) * MINUTE
    return pd.DataFrame(rows, columns=["session", "open", "close", "start", "end", "proc"])


def plan(table, **options):
    columns = dict(session="session", start="start", end="end", session_start="open",
                   session_end="close", procedure="proc", runs=2000, seed=0)
    return ht.sessions(table, **(columns | options))


def test_three_booking_patterns_for_the_same_four_hour_session():
    short, long = ("short", 45), ("long", 90)
    data = lists([[short] * 4, [long, short, short], [long] * 2] * 24, gap=10, late=15)
    result = plan(data, needed=6)
    guide = result.details["booking guide"].set_index("number of cases")
    assert set(guide.index) == {2, 3, 4}
    assert guide["minutes unused at the end"].to_dict() == {2: 35, 3: 25, 4: 15}
    assert (guide["chance of overrun"] == 0).all()
    assert result.headline[AS_NOW] == 2


def test_capacity_cannot_beat_packing_every_list_to_the_minute():
    # 324 short and 36 long cases. For 120 treatments, 108 short fill
    # nine sessions and 12 long fill twelve more, even with perfect packing.
    data = lists([[("short", 20)] * 12] * 27 + [[("long", 240)]] * 36)
    result = plan(data, needed=120)
    assert result.headline[AS_NOW] == 21
    assert result.headline[TO_RULE] >= 21


def test_an_unbookable_procedure_cannot_disappear_from_the_workload():
    data = lists([[("short", 60)] * 4] * 40 + [[("long", 300)]] * 20)
    result = plan(data, needed=60)
    assert not result.ok
    assert isinstance(result.headline[TO_RULE], str)


def test_identical_duration_samples_do_not_force_two_procedures_to_run_slow_together():
    # Half fast and half slow for both procedures. Only two slow cases overrun.
    cases = [[("A", a), ("B", b)] for a in (90, 140) for b in (90, 140)] * 40
    result = plan(lists(cases), risk=0.35, runs=10000)
    guide = result.details["booking guide"]
    mixed = guide[guide.cases.str.contains("A") & guide.cases.str.contains("B")]
    assert len(mixed) == 1
    assert mixed["chance of overrun"].iloc[0] == pytest.approx(0.25, abs=0.03)
    replay = result.details["replay"].iloc[0]
    assert replay["share expected to overrun"] == pytest.approx(0.25, abs=0.08)


def test_mixed_lengths_compare_like_with_like():
    half = lists([[("A", 30)] * 8] * 30)
    full = lists([[("A", 30)] * 16] * 30, length=480)
    full["session"] += len(half.session.unique())
    data = pd.concat([half, full], ignore_index=True)
    assert plan(data, session_length=240, needed=48).headline[AS_NOW] == 6
    assert plan(data, session_length=480, needed=48).headline[AS_NOW] == 3


def test_cannot_claim_a_historical_rate_for_an_unobserved_length():
    data = lists([[("A", 30)] * 8] * 60)
    result = plan(data, session_length=480, needed=48)
    assert isinstance(result.headline[AS_NOW], str)
    assert result.headline[TO_RULE] == 3


def test_no_sessions_recommended_at_a_risk_no_rule_can_meet():
    data = lists([[("A", 30)]] * 30 + [[("A", 250)]] * 20)
    result = plan(data, needed=20, risk=0.2)
    assert not result.ok
    assert isinstance(result.headline[TO_RULE], str)


def test_guide_can_check_the_last_case_at_its_search_limit():
    result = plan(lists([[("A", 6)] * 40] * 50), needed=40)
    assert result.headline[TO_RULE] == 1
    assert result.details["booking guide"]["number of cases"].tolist() == [40]


def test_replay_counts_the_case_that_pushes_a_long_list_over_time():
    result = plan(lists([[("A", 6)] * 41] * 50))
    row = result.details["replay"].iloc[0]
    assert row["share expected to overrun"] == row["share that overran"] == 1


def test_only_compare_planned_and_actual_when_both_are_known():
    data = lists([[("A", 30), ("A", 90)]] * 60)
    data["planned"] = [30, np.nan] * 60
    result = plan(data, planned="planned")
    assert result.details["durations"].iloc[0]["booked less taken"] == 0


def test_infinite_booking_minutes_are_refused():
    data = lists([[("A", 60)] * 3] * 60).assign(planned=np.inf)
    with pytest.raises(ht.ColumnError):
        plan(data, planned="planned")


def test_shorter_gaps_can_allow_an_extra_case():
    data = lists([[("A", 30)] * 5] * 60, gap=10, late=20)
    result = plan(data, needed=42, scenarios=[ht.Scenario("half", turnaround=0.5)])
    rates = result.details["scenarios"].set_index("scenario")["cases per session"]
    assert rates.to_dict() == {"baseline": 5, "half": 6}


# ---- added with the fixes -------------------------------------------------------------------------------

import importlib

S = importlib.import_module("hospitools.sessions")


def history_of(pools, shares=None, gaps=(0.0,), lates=(0.0,)):
    total = sum(len(pool) for pool in pools.values())
    return S._History(pools, np.array(gaps), np.array(lates), shares or {name: len(pool) / total for name, pool in pools.items()})


@pytest.mark.parametrize("pools", [
    {"short": [20.0] * 90, "long": [240.0] * 10},
    {"a": [25.0, 30.0, 35.0] * 20, "b": [80.0, 95.0, 120.0] * 10, "c": [150.0, 170.0, 230.0] * 4},
    {"quick": [10.0] * 50, "medium": [60.0] * 30, "slow": [200.0] * 15, "slowest": [239.0] * 5},
])
def test_the_cases_booked_are_in_the_proportions_of_the_work_that_came_in(pools):
    # the permanent property: nothing is dropped for being awkward to fit, so what is done is what arrived
    history = history_of({name: np.array(pool) for name, pool in pools.items()})
    curve, booked = S._rule(history, 240, 4000, 0, booked=True)
    total = sum(booked.values())
    assert total > 20_000
    for name, share in history.shares.items():
        assert booked[name] / total == pytest.approx(share, abs=0.015), name
    assert (curve["cases per session"] > 0).all() and curve["chance of overrun"].between(0, 1).all()


def test_the_tutorial_lists_book_each_procedure_as_often_as_it_arrives():
    made = ht.synthetic.make_theatres(seed=1, weeks=40)
    minutes = (made.cases["case_end"] - made.cases["case_start"]) / MINUTE
    pools = {name: minutes[made.cases["procedure"] == name].to_numpy() for name in made.cases["procedure"].unique()}
    history = history_of(pools, gaps=(14.0,), lates=(8.0,))
    _, booked = S._rule(history, 240, 4000, 0, booked=True)
    total = sum(booked.values())
    for name, share in history.shares.items():
        assert booked[name] / total == pytest.approx(share, abs=0.012), name


def test_two_procedures_with_the_same_times_do_not_share_random_numbers():
    pool = np.array([90.0, 140.0] * 40)
    history = history_of({"A": pool, "B": pool.copy(), "C": pool + 1})
    assert history.keys["A"][:2] == history.keys["B"][:2] and history.keys["A"] != history.keys["B"]
    durations, _, _ = history.draw(4000, 3, 0)
    assert abs(np.corrcoef(durations["A"][:, 0], durations["B"][:, 0])[0, 1]) < 0.05
    assert abs(np.corrcoef(durations["A"][:, 0], durations["A"][:, 1])[0, 1]) < 0.05
    again, _, _ = history.draw(4000, 3, 0)
    assert (again["A"] == durations["A"]).all()


def test_as_now_is_only_ever_about_sessions_of_the_length_asked_for():
    half = lists([[("A", 30)] * 8] * 30)
    full = lists([[("A", 30)] * 16] * 30, length=480)
    full["session"] += 30
    result = plan(pd.concat([half, full], ignore_index=True), session_length=240, needed=48)
    assert result.headline["cases per session"] == 12 and result.headline["cases per session, in sessions of 240 minutes"] == 8
    assert result.headline["booked as now range"] == "6.00 to 6.00"
    assert any("as sessions of 240 minutes were booked in the table" in line for line in result.assumptions)
    never = plan(lists([[("A", 30)] * 8] * 60), session_length=480, needed=48)
    assert "no session in the table was planned at 480 minutes" in never.headline[AS_NOW] and "booked as now range" not in never.headline


def test_a_withheld_figure_says_why_and_scenarios_withhold_theirs():
    too_long = plan(lists([[("short", 60)] * 4] * 40 + [[("long", 300)]] * 20), needed=60, scenarios=[ht.Scenario("quick", turnaround=0.5)])
    assert "long takes longer on average than a session of 240 minutes" in too_long.headline[TO_RULE]
    assert "sessions per week needed" not in too_long.details["scenarios"].columns
    assert {"every procedure fits in a session"} <= {c.name for c in too_long.checks if not c.passed}
    risky = plan(lists([[("A", 30)]] * 30 + [[("A", 250)]] * 20), needed=20, risk=0.2)
    assert "no amount of time left free brings the chance of overrun to 20%" in risky.headline[TO_RULE]
    assert isinstance(risky.headline[AS_NOW], float)  # what the lists did is still reported


def test_booked_times_are_compared_case_by_case_and_counted():
    data = lists([[("A", 30), ("A", 90)]] * 60)
    data["planned"] = [45, np.nan] * 60
    row = plan(data, planned="planned").details["durations"].iloc[0]
    assert row["cases with a booked time"] == 60 and row["minutes booked now, on average"] == 45 and row["booked less taken"] == 15
    none = plan(data.assign(planned=np.nan), planned="planned").details["durations"].iloc[0]
    assert none["cases with a booked time"] == 0 and np.isnan(none["booked less taken"])
    for bad in (np.inf, -np.inf, -5):
        with pytest.raises(ht.ColumnError):
            plan(data.assign(planned=bad), planned="planned")


def test_a_session_of_very_many_short_cases_is_handled_to_the_last_case():
    result = plan(lists([[("A", 2)] * 100] * 50, length=240), needed=100)  # two-minute cases: 120 fit, 100 were done
    assert result.details["booking guide"]["number of cases"].tolist() == [120]
    assert result.headline[TO_RULE] == pytest.approx(100 / 120) and result.headline[AS_NOW] == 1
    assert result.details["replay"]["share expected to overrun"].iloc[0] == 0
