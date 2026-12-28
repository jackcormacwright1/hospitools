"""sessions with bookings that do not go ahead, extra bookings, a stopping rule and costs: tested on lists whose answers are arithmetic."""

import importlib

import numpy as np
import pandas as pd
import pytest

import hospitools as ht

S = importlib.import_module("hospitools.sessions")
MINUTE = pd.Timedelta(minutes=1)
COLUMNS = dict(session="session", start="start", end="end", session_start="open", session_end="close", procedure="procedure")
OUTCOME = dict(outcome="outcome", completed="done", absent="dna")


def booked_lists(sessions=200, booked=4, minutes=60, every=10, length=240, name="A", deferred_every=None):
    """Lists of ``booked`` cases where every ``every``-th booking does not go ahead and the rest run back to back."""
    rows, number = [], 0
    for index in range(sessions):
        opens = pd.Timestamp("2026-01-05 08:00") + pd.Timedelta(days=index)
        clock = opens
        for _ in range(booked):
            number += 1
            if every and number % every == 0:
                rows.append((index, opens, opens + length * MINUTE, pd.NaT, pd.NaT, name, "dna"))
            elif deferred_every and number % deferred_every == 0:
                rows.append((index, opens, opens + length * MINUTE, pd.NaT, pd.NaT, name, "out of time"))
            else:
                rows.append((index, opens, opens + length * MINUTE, clock, clock + minutes * MINUTE, name, "done"))
                clock += minutes * MINUTE
    return pd.DataFrame(rows, columns=["session", "open", "close", "start", "end", "procedure", "outcome"])


def plan(data, **options):
    return ht.sessions(data, **(COLUMNS | dict(runs=20000, seed=0) | options))


def row_of(result, extra, buffer=0):
    rule = result.details["booking rule"]
    return rule[(rule["extra cases booked"] == extra) & (rule["minutes left free"] == buffer)].iloc[0]


# ---- the worked example: four-hour lists, hour-long cases, nine in ten attend ---------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_four_booked_or_five_when_one_in_ten_does_not_come(seed):
    result = plan(booked_lists(), **OUTCOME, risk=0.2, needed=36, seed=seed)
    four, five = row_of(result, 0), row_of(result, 1)
    assert four["cases per session"] == 4 and five["cases per session"] == 5
    assert four["completed per session"] == pytest.approx(3.6, abs=0.03) and five["completed per session"] == pytest.approx(4.5, abs=0.03)
    assert four["absent per session"] == pytest.approx(0.4, abs=0.03) and five["absent per session"] == pytest.approx(0.5, abs=0.03)
    assert four["chance of overrun"] == 0 and five["chance of overrun"] == pytest.approx(0.9**5, abs=0.02)  # five overrun only when all five come
    assert four["mean minutes over per session"] == 0 and five["mean minutes over per session"] == pytest.approx(60 * 0.9**5, abs=1.5)
    assert four["minutes unused at the end"] == pytest.approx(24, abs=1.5) and five["minutes unused at the end"] == pytest.approx(5.4294, abs=0.8)
    assert (result.details["booking rule"]["deferred per session"] == 0).all()
    # one list in five may overrun: the fifth case is ruled out
    assert result.headline["extra cases to book beyond the rule"] == 0 and result.headline["cases per session booked that way"] == 4
    assert result.headline["sessions per week needed, booked to the rule"] == pytest.approx(10, rel=0.01)
    assert result.headline["share of bookings that did not go ahead"] == 0.1
    assert result.ok


def test_accepting_the_risk_books_the_fifth_and_completes_more():
    result = plan(booked_lists(), **OUTCOME, risk=0.65, needed=36)
    assert result.headline["extra cases to book beyond the rule"] == 1 and result.headline["cases per session booked that way"] == 5
    assert result.headline["completed per session booked that way"] == pytest.approx(4.5, abs=0.03)
    assert result.headline["sessions per week needed, booked to the rule"] == pytest.approx(8, rel=0.01)
    none = plan(booked_lists(), **OUTCOME, risk=0.65, extra=0)
    assert set(none.details["booking rule"]["extra cases booked"]) == {0} and none.headline["cases per session booked that way"] == 4


def test_a_stopping_rule_trades_overruns_for_cases_put_off():
    result = plan(booked_lists(), **OUTCOME, risk=0.2, late_finish=False)
    five = row_of(result, 1)
    assert five["chance of overrun"] == 0 and five["mean minutes over per session"] == 0
    assert five["completed per session"] == pytest.approx(4.5 - 0.9**5, abs=0.03)  # 3.90951
    assert five["deferred per session"] == pytest.approx(0.9**5, abs=0.02)
    assert five["completed per session"] + five["absent per session"] + five["deferred per session"] == pytest.approx(5)
    assert result.headline["extra cases to book beyond the rule"] == 1  # no overruns now, and more is completed
    assert result.headline["deferred per session booked that way"] == pytest.approx(0.59, abs=0.02)
    assert any("stopping rule applies" in line for line in result.assumptions)


# ---- what must hold whatever is booked -----------------------------------------------------------------------


def test_every_booking_has_exactly_one_end_in_every_way_of_booking():
    for late in (True, False):
        rule = plan(booked_lists(), **OUTCOME, extra=2, late_finish=late, runs=4000).details["booking rule"]
        ends = rule["completed per session"] + rule["absent per session"] + rule["deferred per session"]
        assert np.allclose(ends, rule["cases per session"])
        assert (rule[["chance of overrun"]].to_numpy() >= 0).all() and (rule["chance of overrun"] <= 1).all()
        assert (rule["completed per session"] <= rule["cases per session"]).all()


def test_with_everyone_attending_the_outcome_column_changes_nothing():
    data = booked_lists(every=0)
    plain = plan(data.drop(columns="outcome"), needed=40, runs=2000)
    told = plan(data, outcome="outcome", completed="done", needed=40, runs=2000)
    pd.testing.assert_frame_equal(plain.details["booking rule"], told.details["booking rule"])
    assert plain.headline["sessions per week needed, booked to the rule"] == told.headline["sessions per week needed, booked to the rule"] == 10
    assert "extra cases booked" not in plain.details["booking rule"].columns  # nothing to overbook against
    assert "bookings" in told.headline and "bookings" not in plain.headline


def test_a_session_where_nobody_came_stays_in_the_count():
    data = booked_lists(sessions=60, every=0)
    data.loc[data["session"] < 6, ["start", "end", "outcome"]] = [pd.NaT, pd.NaT, "dna"]  # six whole lists lost
    result = plan(data, **OUTCOME, runs=2000)
    assert result.headline["sessions"] == 60 and result.headline["cases"] == 216 and result.headline["bookings"] == 240
    assert result.headline["cases per session"] == 3.6 and result.headline["share of bookings that did not go ahead"] == 0.1
    assert len(result.table) == 60 and (result.table["cases"] == 0).sum() == 6
    assert result.table.loc[result.table["cases"] == 0, "overran"].eq(False).all()
    assert result.details["replay"].iloc[0]["cases in the session"] == "none"


def test_cases_put_off_for_want_of_time_are_never_taken_for_chance():
    result = plan(booked_lists(every=0, deferred_every=8), outcome="outcome", completed="done", absent="dna", deferred="out of time", runs=2000)
    assert result.headline["share of bookings deferred because the list ran out of time"] == 0.125
    assert result.headline["share of bookings that did not go ahead"] == 0
    assert "extra cases booked" not in result.details["booking rule"].columns  # nothing was absent, so nothing extra is tried
    outcomes = result.details["outcomes"].iloc[0]
    assert outcomes["deferred, out of time"] == 100 and outcomes["share that does not go ahead, as used"] == 0
    assert any("never a reason to book more" in line for line in result.assumptions)


def test_the_cases_completed_are_in_the_proportions_of_the_work_whoever_fails_to_come():
    pools = {"reliable": np.full(60, 40.0), "unreliable": np.full(40, 40.0), "long": np.full(20, 110.0)}
    history = S._History(pools, np.zeros(1), np.zeros(1), {"reliable": 0.5, "unreliable": 0.33, "long": 0.17})
    _, done = S._rule(history, 240, 6000, 0, booked=True, absent={"reliable": 0.02, "unreliable": 0.4, "long": 0.15}, extras=(0,))
    total = sum(done.values())
    for name, share in history.shares.items():
        assert done[name] / total == pytest.approx(share, abs=0.015), name


def test_what_is_booked_does_not_depend_on_the_seed():
    made = ht.synthetic.make_theatres(seed=2, weeks=30, scale=0.5)
    names = dict(session="session_id", start="case_start", end="case_end", session_start="session_start", session_end="session_end")
    first = ht.sessions(made.cases, **names, runs=1000, seed=0).details["booking rule"]["cases per session"]
    for seed in (1, 2, 3):
        assert ht.sessions(made.cases, **names, runs=1000, seed=seed).details["booking rule"]["cases per session"].equals(first)  # one kind of case: the booking is fixed


# ---- an assumption in place of data, and the synthetic lists ----------------------------------------------------


def test_an_assumed_rate_is_used_and_called_an_assumption():
    data = booked_lists(every=0).drop(columns="outcome")
    result = plan(data, absent_rate=0.1, risk=0.2)
    assert row_of(result, 0)["completed per session"] == pytest.approx(3.6, abs=0.03)
    assert any("an assumption given, not learned" in line for line in result.assumptions)
    over = plan(booked_lists(), **OUTCOME, absent_rate=0.25)  # the table says one in ten; the assumption wins
    assert row_of(over, 0)["completed per session"] == pytest.approx(3.0, abs=0.04)
    assert over.details["outcomes"]["share that does not go ahead, as used"].iloc[0] == 0.25


def test_the_synthetic_absence_rate_is_recovered_and_costs_cases():
    made = ht.synthetic.make_theatres(seed=3, weeks=40, scale=0.5, absent=0.12)
    names = dict(session="session_id", start="case_start", end="case_end", session_start="session_start", session_end="session_end", procedure="procedure")
    same = ht.synthetic.make_theatres(seed=3, weeks=40, scale=0.5)
    assert len(made.cases) == len(same.cases) and "outcome" not in same.cases.columns  # the same bookings, whoever comes
    result = ht.sessions(made.cases, **names, outcome="outcome", completed="completed", absent="did not attend", runs=2000, needed=50)
    assert result.headline["share of bookings that did not go ahead"] == pytest.approx(0.12, abs=0.025)
    used = result.details["outcomes"]["share that does not go ahead, as used"]
    assert used.between(0.04, 0.22).all()
    rule = result.details["booking rule"]
    assert (rule["completed per session"] < rule["cases per session"]).all()
    assert result.headline["sessions per week needed, booked to the rule"] > 0


# ---- costs ---------------------------------------------------------------------------------------------------------


def test_costs_are_the_arithmetic_on_minutes_over_and_unused_and_choose_the_policy():
    result = plan(booked_lists(), **OUTCOME, risk=0.65, needed=36, overrun_cost=12, unused_cost=4, session_cost=2000)
    rule = result.details["booking rule"]
    expected = 2000 + 12 * rule["mean minutes over per session"] + 4 * rule["minutes unused at the end"]
    assert np.allclose(rule["cost per session"], expected)
    assert np.allclose(rule["cost per completed treatment"], expected / rule["completed per session"])
    assert np.allclose(rule["cost per week"], rule["sessions per week needed"] * rule["cost per session"])
    allowed = rule[rule["chance of overrun"] <= 0.65]
    best = allowed.sort_values("cost per completed treatment").iloc[0]
    assert result.headline["cost per completed treatment booked that way"] == best["cost per completed treatment"]
    assert result.headline["extra cases to book beyond the rule"] == 1  # five booked: about 2,447 over 4.5 against 2,096 over 3.6
    assert result.headline["cost per week booked that way"] == pytest.approx(best["cost per week"])
    # an overrun that costs enough makes four the cheaper list, though five is within the risk accepted
    dear = plan(booked_lists(), **OUTCOME, risk=0.65, overrun_cost=400, unused_cost=4, session_cost=2000)
    assert dear.headline["extra cases to book beyond the rule"] == 0


def test_without_a_session_cost_it_is_a_score_and_without_any_cost_nothing_is_priced():
    scored = plan(booked_lists(), **OUTCOME, overrun_cost=3, unused_cost=1, runs=2000)
    assert "loss score per session" in scored.details["booking rule"].columns and "cost per session" not in scored.details["booking rule"].columns
    assert any("a score for comparing ways of booking, not a cost" in line for line in scored.assumptions)
    plain = plan(booked_lists(), **OUTCOME, runs=2000)
    assert not [column for column in plain.details["booking rule"].columns if "cost" in column or "loss" in column]


# ---- turnaround, and what is refused -------------------------------------------------------------------------------------


def test_a_gap_given_stands_in_where_none_was_seen():
    single = booked_lists(sessions=60, booked=1, minutes=100, every=0).drop(columns="outcome")
    silent = plan(single, runs=2000)
    assert not silent.ok and silent.headline["cases per session booked that way"] == 2  # two at a hundred minutes with nothing between
    told = plan(single, runs=2000, gap_minutes=45)
    assert told.ok and told.headline["cases per session booked that way"] == 1 and told.headline["minutes between cases, on average"] == 45
    assert any("45 minutes, as given" in line for line in told.assumptions)


def test_what_cannot_be_answered_is_refused_by_name():
    data = booked_lists()
    with pytest.raises(ValueError, match="which values of 'outcome' mean the case was done"):
        plan(data, outcome="outcome")
    with pytest.raises(ValueError, match="no outcome column was given"):
        plan(data.drop(columns="outcome"), absent="dna")
    with pytest.raises(ht.ColumnError, match="not in 'outcome'"):
        plan(data, outcome="outcome", completed="finished")
    with pytest.raises(ht.ColumnError, match="not named as completed, absent or deferred"):
        plan(data, outcome="outcome", completed="done")
    with pytest.raises(ValueError, match="more than one of"):
        plan(data, outcome="outcome", completed=["done", "dna"], absent="dna")
    with pytest.raises(ht.ColumnError, match="is missing on"):
        plan(data.assign(end=pd.NaT), **OUTCOME)
    with pytest.raises(ht.ColumnError, match="no case in the table was done"):
        plan(data[data["outcome"] == "dna"], outcome="outcome", completed="done", absent="dna") if False else plan(data.assign(outcome="dna", start=pd.NaT, end=pd.NaT), outcome="outcome", completed=[], absent="dna")
    with pytest.raises(ht.ColumnError, match="Nineteen in twenty|nineteen in twenty"):
        plan(booked_lists(every=0).assign(outcome=lambda t: np.where(np.arange(len(t)) % 40 == 0, "done", "dna"), start=lambda t: t["start"].where(np.arange(len(t)) % 40 == 0), end=lambda t: t["end"].where(np.arange(len(t)) % 40 == 0)), **OUTCOME)
    for bad in (dict(absent_rate=1.0), dict(absent_rate=-0.1), dict(extra=-1), dict(overrun_cost=-1), dict(session_cost=float("inf")), dict(unused_cost="lots"),
                dict(late_finish="yes"), dict(gap_minutes=-5)):
        with pytest.raises(ValueError):
            plan(data, **OUTCOME, **bad)
