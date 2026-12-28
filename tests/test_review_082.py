"""Regression cases for the hospitools 0.8.2 sessions review.

Run with python -m pytest -q test_hospitools_082.py.
These are proposed behaviours. No patient data or other test files needed.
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


def late(data, m):
    data[['start','end']] += m * MINUTE
    return data

REFITS = "refits meeting the risk and fitting all procedures out of 40"
UNCHANGED = "chance of overrun with the booking unchanged"


@pytest.fixture(scope="module")
def mixed():
    # Equal numbers of short and long cases. The long cases cannot start
    # under the stopping rule unless the scenario removes the late start.
    data = late(lists([[("short", 60)] * 4] * 30 + [[("long", 240)]] * 120), 10)
    return plan(data, late_finish=False, session_cost=1200, needed=60,
                scenarios=[ht.Scenario("on time", late_start=0)])


def test_short_cases_cannot_stand_in_for_long_cases(mixed):
    assert isinstance(mixed.headline[RULE], str)
    assert not mixed.ok
    assert mixed.headline[REFITS] == 0
    assert "cost per week booked that way" not in mixed.headline
    assert mixed.details["booking rule"]["cost per week"].isna().all()


def test_scenario_can_restore_feasibility(mixed):
    weekly = mixed.details["scenarios"].set_index("scenario")["sessions per week needed"]
    assert pd.isna(weekly["baseline"])
    assert 37.5 <= weekly["on time"] <= 60


def test_a_zero_completion_rule_is_never_recommended():
    data = late(lists([[("long", 240)]] * 60), 10)
    result = plan(data, late_finish=False, gap_minutes=0, session_cost=1200, needed=60)
    assert result.headline[REFITS] == 0
    assert "cost per completed treatment booked that way" not in result.headline
    assert "complet" in result.headline[RULE]


def test_fixed_bookings_are_held_fixed():
    data = lists([[("A", 55)] * 4] * 60, gap=5)
    rows = plan(data, scenarios=[ht.Scenario("slower", turnaround=2)]).details["scenarios"].set_index("scenario")
    # Four at 55 plus three gaps of 5 lasts 235 minutes. At 10 it takes 250.
    assert rows.loc["baseline", "cases per session"] == 4
    assert rows.loc["slower", "cases per session"] == 3
    assert rows.loc["slower", "chance of overrun"] == 0
    assert rows.loc["slower", UNCHANGED] == 1


@pytest.mark.parametrize("fate", ["absent", "deferred"])
def test_a_procedure_with_no_durations_stays_in_the_denominator(fate):
    data = lists([[("A", 60)] * 4 + [("B", 20)]] * 60)
    data["outcome"] = "done"
    data.loc[data.procedure == "B", ["start", "end", "outcome"]] = [pd.NaT, pd.NaT, fate]
    result = plan(data, needed=60, outcome="outcome", completed="done", **{fate: fate})
    outcomes = result.details["outcomes"].set_index("procedure")
    assert outcomes["booked"].sum() == result.headline["bookings"] == 300
    assert outcomes.loc["B", "booked"] == 60
    assert not result.ok


def test_learned_absence_rates_are_refitted():
    # Each list has three completions. Half have two further bookings
    # that did not attend. Session resamples vary the absence rate alone.
    data = lists([[("A", 60)] * n for n in [3, 5] * 30])
    data["outcome"] = "done"
    data.loc[data.groupby("session").cumcount() >= 3, ["start", "end", "outcome"]] = [pd.NaT, pd.NaT, "absent"]
    result = plan(data, outcome="outcome", completed="done", absent="absent", needed=60, extra=0)
    lo, hi = map(float, result.headline["completed per session range"].split(" to "))
    assert lo < 3 < hi


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_one_risk_curve_per_extra_booking_count(backend):
    pytest.importorskip(backend)
    result = plan(lists([[("A", 60)] * 4] * 60), absent_rate=.1, extra=2)
    plot = result.plot(backend=backend)
    if backend == "matplotlib":
        import matplotlib.pyplot as plt
        xs = [line.get_xdata() for line in plot.lines]
        plt.close(plot.figure)
    else:
        xs = [line.x for line in plot.data]
    assert len(xs) == 3
    assert all(pd.Index(x).is_monotonic_increasing for x in xs)


@pytest.mark.parametrize("allow_late", [False, True])
def test_five_bookings_have_known_expected_outcomes(allow_late):
    result = plan(lists([[("A", 60)] * 4] * 60), absent_rate=.1, late_finish=allow_late,
                  session_cost=1200, overrun_cost=10, unused_cost=1, needed=60)
    curve = result.details["booking rule"]
    five = curve[(curve["extra cases booked"] == 1) & (curve["minutes left free"] == 0)].iloc[0]
    p = .9 ** 5
    assert five["chance of overrun"] == pytest.approx(p if allow_late else 0, abs=.02)
    assert five["completed per session"] == pytest.approx(4.5 if allow_late else 4.5 - p, abs=.03)
    assert five["deferred per session"] == pytest.approx(0 if allow_late else p, abs=.02)
    assert five["minutes unused at the end"] == pytest.approx(60 * (p - .5), abs=1)
    assert five["mean minutes over per session"] == pytest.approx(60 * p if allow_late else 0, abs=1)
    cost = 1200 + 10 * five["mean minutes over per session"] + five["minutes unused at the end"]
    assert five["cost per week"] == pytest.approx(cost * 60 / five["completed per session"])


# ---- added with the fixes in 0.8.3 -----------------------------------------------------------------------------------
import importlib

import numpy as np

S = importlib.import_module("hospitools.sessions")


@pytest.mark.parametrize("absent", [None, {"short": 0.02, "medium": 0.4, "long": 0.15}])
def test_the_stopping_rule_never_changes_which_work_is_done(absent):
    # A permanent property. Cases put off are booked again until they are done,
    # so over many sessions the cases completed are in the proportions of the
    # work, however often the long ones are the ones put off.
    rng = np.random.default_rng(3)
    pools = {"short": rng.normal(40, 8, 300).clip(10), "medium": rng.normal(90, 20, 300).clip(20), "long": rng.normal(200, 15, 300).clip(100)}
    shares = {"short": 0.5, "medium": 0.3, "long": 0.2}
    history = S._History(pools, rng.gamma(2, 6, 500), rng.normal(8, 10, 300), shares)
    curve, done = S._rule(history, 240, 6000, 0, booked=True, absent=absent, extras=(0,), late_finish=False)
    assert curve["deferred per session"].iloc[0] > 0.005  # the rule is biting
    total = sum(done.values())
    for name, share in shares.items():
        assert done[name] / total == pytest.approx(share, abs=0.01)


def test_a_stopping_rule_that_never_bites_changes_nothing():
    # Cases, gaps and starts that never vary run exactly as booked, so no case is ever turned away: the lines of work
    # must then be run on the same numbers, case for case, as with no stopping rule.
    history = S._History({"a": np.full(200, 50.0), "b": np.full(200, 120.0)}, np.full(300, 5.0), np.zeros(200), {"a": 0.6, "b": 0.4})
    stop = S._rule(history, 240, 2000, 0, absent={"a": 0.1, "b": 0.1}, late_finish=False)
    free = S._rule(history, 240, 2000, 0, absent={"a": 0.1, "b": 0.1})
    assert (stop["deferred per session"] == 0).all()
    assert stop["work followed to its end"].all()
    pd.testing.assert_frame_equal(stop.drop(columns="work followed to its end"), free)


def test_a_case_that_can_start_only_on_some_days_costs_sessions_not_work():
    # Every case takes the whole session. Half the lists start ten minutes
    # late, and the stopping rule turns the case away on those days: it is
    # booked again, so each case takes two sessions on average.
    data = lists([[("long", 240)]] * 120)
    data.loc[data.session % 2 == 1, ["start", "end"]] += 10 * MINUTE
    result = plan(data, late_finish=False, gap_minutes=0, needed=60, runs=4000)
    assert result.headline[RULE] == pytest.approx(120, rel=0.08)
    assert result.headline["chance of overrun booked that way"] == 0
    assert result.headline["deferred per session booked that way"] == pytest.approx(0.5, abs=0.04)
    assert not [check.name for check in result.checks if not check.passed and "stopping rule" in check.name]


def test_the_stopping_rule_does_not_depend_on_names():
    data = late(lists([[("b", 60)] * 2 + [("a", 100)]] * 40 + [[("a", 100)] * 2] * 40), 5)
    renamed = data.assign(procedure=data.procedure.map({"a": "zeta", "b": "alpha"}))
    one, two = (plan(table, late_finish=False, needed=60).headline for table in (data, renamed))
    assert one == two


def test_a_rare_procedure_never_done_joins_the_other_rare_ones():
    data = lists([[("A", 60)] * 3 + [("C", 30)]] * 5 + [[("A", 60)] * 4] * 55 + [[("A", 60)] * 3 + [("B", 30)]] * 3)
    data["outcome"] = "done"
    data.loc[data.procedure == "B", ["start", "end", "outcome"]] = [pd.NaT, pd.NaT, "absent"]
    result = plan(data, needed=60, outcome="outcome", completed="done", absent="absent")
    outcomes = result.details["outcomes"].set_index("procedure")
    assert outcomes["booked"].sum() == result.headline["bookings"] == len(data)
    assert outcomes.loc["other procedures", "booked"] == 8
    assert "every booked procedure has a completed case" not in [check.name for check in result.checks]
    assert isinstance(result.headline[RULE], float)


def test_a_procedure_never_done_does_not_set_the_absence_rate_of_the_others():
    data = lists([[("A", 60)] * 4 + [("B", 20)]] * 60)
    data["outcome"] = "done"
    data.loc[data.procedure == "B", ["start", "end", "outcome"]] = [pd.NaT, pd.NaT, "absent"]
    result = plan(data, outcome="outcome", completed="done", absent="absent")
    outcomes = result.details["outcomes"].set_index("procedure")
    assert outcomes.loc["A", "share that does not go ahead, as used"] == 0
    assert pd.isna(outcomes.loc["B", "share that does not go ahead, as used"])
    assert "not given" in result.headline["minutes to leave free for a 20% chance of overrun"]


def test_an_absence_rate_given_is_held_fixed_in_the_ranges():
    data = lists([[("A", 60)] * 3] * 60)
    result = plan(data, absent_rate=0.25, needed=60, extra=0)
    lo, hi = map(float, result.headline["completed per session range"].split(" to "))
    assert lo == hi == pytest.approx(3, abs=0.05)  # the same on every reading: only Monte Carlo error is left
    assert not any("learns again" in line for line in result.assumptions)


def test_unchanged_booking_under_a_scenario_that_helps_is_no_riskier():
    theatres = ht.synthetic.make_theatres(seed=2, weeks=40)
    result = ht.sessions(theatres.cases, session="session_id", start="case_start", end="case_end", session_start="session_start", session_end="session_end",
                         procedure="procedure", scenarios=[ht.Scenario("quicker", turnaround=0.75), ht.Scenario("on time", late_start=0)])
    rows = result.details["scenarios"].set_index("scenario")
    base = rows.loc["baseline", "chance of overrun"]
    # the same lists with shorter gaps, or starting on time, can only finish sooner
    assert rows.loc["quicker", UNCHANGED] < base
    assert rows.loc["on time", UNCHANGED] < base
    assert pd.isna(rows.loc["baseline", UNCHANGED])


def test_one_line_when_no_extra_bookings_are_tried():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    plot = plan(lists([[("A", 60)] * 4] * 60)).plot(backend="matplotlib")
    assert len(plot.lines) == 1
    plt.close(plot.figure)
