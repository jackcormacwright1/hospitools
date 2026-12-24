"""queue: Erlang's formulas, checked against published values and against each other."""

import math

import numpy as np
import pytest

import hospitools as ht
from hospitools.queueing import erlang_b, erlang_c


@pytest.mark.parametrize("load, servers, blocked", [(1, 1, 0.5), (5, 10, 0.01838), (10, 10, 0.21458), (20, 30, 0.00846), (100, 100, 0.07570)])
def test_erlang_b_matches_the_published_tables(load, servers, blocked):
    assert erlang_b(load, servers) == pytest.approx(blocked, abs=5e-5)


@pytest.mark.parametrize("load, servers, waits", [(0.5, 1, 0.5), (1.5, 2, 9 / 14), (8, 10, 0.40918), (2, 3, 4 / 9)])
def test_erlang_c_matches_known_answers(load, servers, waits):
    assert erlang_c(load, servers) == pytest.approx(waits, abs=5e-5)


def test_a_single_server_gives_the_textbook_wait():
    # one server, half busy: the chance of waiting is the share of time busy, and the mean wait is rho / (mu - lambda)
    result = ht.queue(arrivals=2, service=0.25, servers=1)
    assert result.headline["share of time busy"] == pytest.approx(0.5)
    assert result.headline["chance of waiting"] == pytest.approx(0.5)
    assert result.headline["mean wait"] == pytest.approx(0.5 / (4 - 2))
    assert result.ok is False  # half wait, and the target is nine in ten served without waiting


def test_a_simulated_queue_agrees_with_the_formula():
    # 3 servers, arrivals at 6 an hour, 20 minutes each: simulate 200,000 arrivals and compare
    rng = np.random.default_rng(1)
    arrive = np.cumsum(rng.exponential(1 / 6, 200_000))
    takes = rng.exponential(1 / 3, len(arrive))
    free_at, waits = np.zeros(3), np.empty(len(arrive))
    for i, (t, s) in enumerate(zip(arrive, takes)):
        k = free_at.argmin()
        begin = max(t, free_at[k])
        waits[i], free_at[k] = begin - t, begin + s
    result = ht.queue(arrivals=6, service=1 / 3, servers=3, within=0.25)
    assert (waits > 0).mean() == pytest.approx(result.headline["chance of waiting"], abs=0.01)
    assert waits.mean() == pytest.approx(result.headline["mean wait"], rel=0.05)
    assert (waits <= 0.25).mean() == pytest.approx(result.headline["share served within 0.25"], abs=0.01)


def test_the_servers_needed_are_the_fewest_that_meet_the_target():
    result = ht.queue(arrivals=40, service=4.2, target=0.95)
    needed = result.headline["servers needed"]
    table = result.to_frame().set_index("servers")
    assert table.loc[needed, "meets the target"] and not table.loc[needed - 1, "meets the target"]
    assert needed > 40 * 4.2  # more than the average number busy, or the queue never clears
    assert "servers" not in result.headline  # none was given, so nothing is said about any particular number


def test_too_few_servers_is_said_plainly_and_never_given_a_wait():
    result = ht.queue(arrivals=10, service=1, servers=8)
    assert not result.ok and math.isinf(result.headline["mean wait"])
    failed = {c.name: c.detail for c in result.checks if not c.passed}
    assert "grows without end" in failed["the servers can keep up"] and "At least 11" in failed["the servers can keep up"]


def test_more_servers_never_make_waiting_worse():
    table = ht.queue(arrivals=12, service=0.9, servers=14).to_frame()
    assert (np.diff(table["chance of waiting"]) <= 0).all() and (np.diff(table["chance of being turned away if nobody can wait"]) < 0).all()


@pytest.mark.parametrize("bad", [dict(arrivals=0, service=1), dict(arrivals=5, service=-1), dict(arrivals="6", service=1),
                                 dict(arrivals=5, service=1, servers=0), dict(arrivals=5, service=1, target=1.5),
                                 dict(arrivals=5, service=1, within=-1), dict(arrivals=float("nan"), service=1)])
def test_values_that_make_no_sense_are_refused(bad):
    with pytest.raises(ValueError):
        ht.queue(**bad)


def test_mismatched_units_are_caught_when_they_give_an_absurd_load():
    with pytest.raises(ValueError, match="same unit of time"):
        ht.queue(arrivals=5000, service=240)  # 5,000 a day and 240 minutes: the units do not match


def test_the_result_records_how_it_was_made_and_draws():
    pytest.importorskip("matplotlib")
    result = ht.queue(arrivals=6, service=1 / 3, servers=3)
    assert result.settings["tool"] == "queue" and result.settings["servers"] == 3 and "rows in table" not in result.settings
    assert any("steady rate" in line for line in result.assumptions)
    result.plot()
