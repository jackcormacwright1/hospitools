"""How many sessions does the activity need, how likely are they to overrun, and which mixes of cases use the time best?

A session is a planned block of time: a theatre list. Everything is learned
from cases as they really ran: how long each kind of case takes, how long
passes between one case and the next, and how late the first one starts. A
booked list is then run many times by drawing each of those from the
history, and the share of runs that finish after the planned end is its
chance of overrunning.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from itertools import count

import numpy as np
import pandas as pd

from hospitools._ahead import span
from hospitools._core import record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import ColumnError, copied_rows_check, label_groups, resolve_columns, whole_number
from hospitools.results import Check, Result
from hospitools.scenarios import BASELINE, Scenario, check_scenarios, describe

_SUPPORTS = {"sessions"}
_MIN_SESSIONS = 10  # sessions, at the very least, to learn from
_MIN_CASES = 10  # cases of a procedure before it is given durations of its own
_MAX_KINDS = 6  # procedures the booking guide combines: the commonest
_MAX_MIXES = 5000  # mixes the guide will weigh up before it stops and says so
_MAX_IN_A_SESSION = 40  # cases in one session, at most, that anything here considers
_REREAD_UP_TO = 500  # cases of a procedure below which each run re-reads the history: above it there is nothing to be unsure of
_OTHER = "other procedures"
_STEP = 5  # minutes between the buffers tried


def _mark(values: np.ndarray) -> list[int]:
    """Numbers that stand for some durations, whatever they are called and whatever order they came in."""
    hashed = hashlib.blake2b(np.sort(np.round(np.asarray(values, dtype=float), 6)).tobytes(), digest_size=8).digest()
    value = int.from_bytes(hashed, "big")
    return [value >> 32, value & 0xFFFFFFFF]


class _History:
    """What the cases show, ready to be drawn from: durations by procedure, gaps between cases, and late starts."""

    def __init__(self, pools: dict, gaps: np.ndarray, lates: np.ndarray, shares: dict):
        self.pools = {name: np.sort(np.asarray(pool, dtype=float)) for name, pool in pools.items()}
        self.gaps = np.sort(np.asarray(gaps, dtype=float)) if len(gaps) else np.zeros(1)
        self.lates = np.sort(np.asarray(lates, dtype=float))
        self.shares = shares  # the share of all cases that each procedure is
        # A pool's random numbers are chosen by its data. Two procedures that happen to hold exactly the same times
        # would then share them, and run slow together; they are told apart by a number given in name order.
        marks = {name: tuple(_mark(pool)) for name, pool in self.pools.items()}
        ordered = sorted(self.pools, key=str)
        self.keys = {name: [*marks[name], sum(1 for other in ordered[: ordered.index(name)] if marks[other] == marks[name])] for name in self.pools}

    def typical(self, scenario: Scenario = BASELINE) -> tuple[float, float]:
        """The average gap and the average late start as the history has them, after a scenario's changes: what a booking office would plan on."""
        turnaround = np.prod([part.turnaround for part in scenario.parts]) if scenario.parts else 1.0
        earlier = np.prod([part.late_start for part in scenario.parts]) if scenario.parts else 1.0
        return float(self.gaps.mean() * turnaround), float(np.where(self.lates > 0, self.lates * earlier, self.lates).mean())

    def order(self) -> list:
        """The procedures in an order given by their data, so that what they are called decides nothing it need not."""
        return sorted(self.pools, key=lambda name: (self.keys[name], str(name)))

    def draw(self, runs: int, most: int, seed: int, scenario: Scenario = BASELINE, starts: int = 1):
        """Durations for up to ``most`` cases of each procedure, as many gaps, and ``starts`` late starts, for every run.

        Each source of chance has its own stream, chosen by its data, so that the same list is run on the same
        numbers under every scenario and whatever the procedures are called.
        """
        def from_pool(pool, key, shape):
            rng = np.random.default_rng([seed, *key])
            if len(pool) <= _REREAD_UP_TO:  # each run reads the history from its own resampling of it
                reading = np.take_along_axis(np.broadcast_to(pool, (runs, len(pool))), rng.integers(0, len(pool), size=(runs, len(pool))), axis=1)
                return np.take_along_axis(reading, rng.integers(0, len(pool), size=shape), axis=1)
            return pool[rng.integers(0, len(pool), size=shape)]

        durations = {name: from_pool(pool, [1, *self.keys[name]], (runs, most)) for name, pool in self.pools.items()}
        turnaround = np.prod([part.turnaround for part in scenario.parts]) if scenario.parts else 1.0
        earlier = np.prod([part.late_start for part in scenario.parts]) if scenario.parts else 1.0
        gaps = from_pool(self.gaps, [2, *_mark(self.gaps)], (runs, most)) * turnaround
        late = from_pool(self.lates, [3, *_mark(self.lates)], (runs, starts))
        late = np.where(late > 0, late * earlier, late)  # an early start is left alone
        return durations, gaps, (late[:, 0] if starts == 1 else late)


def _finish(counts: dict, durations: dict, gaps: np.ndarray, late: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """When a list with these numbers of each procedure finishes, in minutes after the planned start, and its minutes of operating."""
    used = np.zeros(len(late))
    for name, n in counts.items():
        if n:
            used = used + durations[name][:, :n].sum(axis=1)
    cases = sum(counts.values())
    between = gaps[:, : max(cases - 1, 0)].sum(axis=1)
    return late + used + between, used


def _guide(history: _History, kinds: list, length: float, risk: float, runs: int, seed: int, most: int) -> tuple[pd.DataFrame, bool]:
    """Every full mix of the commonest procedures that fits the session at the risk accepted: one more case of anything would not."""
    durations, gaps, late = history.draw(runs, most, seed)
    sums = {name: np.c_[np.zeros(runs), np.cumsum(durations[name], axis=1)] for name in kinds}
    between = np.c_[np.zeros(runs), np.cumsum(gaps, axis=1)]

    def weigh(counts):
        cases = sum(counts)
        if cases > most:  # further than was drawn: ``most`` is already more than can fit
            return 1.0, None, None
        used = sum(sums[name][:, n] for name, n in zip(kinds, counts))
        finish = late + used + between[:, max(cases - 1, 0)]
        return float((finish > length).mean()), used, finish

    fits, full, stopped = {}, [], False
    stack = [tuple(1 if k == j else 0 for k in range(len(kinds))) for j in range(len(kinds))]
    while stack:
        counts = stack.pop()
        if counts in fits or sum(counts) > most:
            continue
        chance, used, finish = weigh(counts)
        fits[counts] = chance <= risk
        if not fits[counts]:
            continue
        if len(fits) > _MAX_MIXES:
            stopped = True
            break
        more = [tuple(n + (k == j) for k, n in enumerate(counts)) for j in range(len(kinds))]
        if not any(weigh(larger)[0] <= risk for larger in more):  # nothing more will go in
            full.append({
                "cases": ", ".join(f"{n} × {name}" for name, n in zip(kinds, counts) if n), "number of cases": sum(counts),
                "chance of overrun": chance, "minutes operating": float(used.mean()), "share of the session used": float(used.mean() / length),
                "minutes unused at the end": float(np.maximum(length - finish, 0).mean()), "minutes over when it overruns": float(np.maximum(finish - length, 0)[finish > length].mean()) if chance else 0.0,
            })
        stack.extend(more)
    table = pd.DataFrame(full)
    if len(table):
        table = table.sort_values(["share of the session used", "cases"], ascending=[False, True], kind="stable").reset_index(drop=True)
    return table, stopped


_QUEUE = 64  # cases put off that one line of work can hold waiting to be booked again
_PATIENCE = 6  # bookings made, for each case in a line of work, before giving up on following the line to its end


def _never_started(history: _History, length: float, scenario: Scenario = BASELINE) -> list:
    """Procedures that the stopping rule would never let start: too long, at their average, for the earliest a session begins."""
    if not len(history.lates):
        return []
    earlier = np.prod([part.late_start for part in scenario.parts]) if scenario.parts else 1.0
    soonest = float(np.where(history.lates > 0, history.lates * earlier, history.lates).min())
    return sorted((name for name, pool in history.pools.items() if soonest + pool.mean() > length), key=str)


def _rule(history: _History, length: float, runs: int, seed: int, scenario: Scenario = BASELINE, booked: bool = False,
          absent: dict | None = None, extras: tuple = (0,), late_finish: bool = True, most: int = _MAX_IN_A_SESSION,
          planned_on: Scenario | None = None):
    """Sessions booked one after another from the work as it comes, for every buffer: what each way of booking gives.

    The work is a long line of cases in the proportions the history shows. Each is booked at its procedure's expected
    time. When the next case would leave less than the buffer free, the session is closed and that case opens the next
    one: it is never dropped, so every case in the line is booked. A case too long for any session is booked on its own.

    What the booking office expects (the average gap, the average late start) comes from the history itself and not
    from the draws, so the seed cannot change what is booked: it only changes how the day then runs. ``planned_on`` is
    the scenario the booking office plans on, where that is not the one the day runs under: with the baseline there,
    the lists are booked as they would have been and only the day changes.

    ``absent`` is the chance that a booked case of each procedure does not go ahead. An absent patient takes no time,
    the cases after move up, and the booking comes round again, so each procedure is booked that much more often and
    the cases completed stay in the proportions of the work. ``extras`` are numbers of cases to book beyond what the
    rule allows.

    With ``late_finish`` off, a case whose turn comes when it could not be expected to end by the planned end is not
    started. That same case is then the first to be booked into the next session, ahead of the work still in the line,
    and again until it is done: so the stopping rule changes how many sessions the work takes and never which work is
    done. A procedure that could never start (see ``_never_started``) holds its line up for good.

    With ``booked``, also gives how many cases of each procedure were completed with no buffer and nothing extra.
    """
    names = history.order()
    miss = np.array([float((absent or {}).get(name, 0.0)) for name in names])
    chains, line = max(runs // 10, 50), max(240, 6 * most)  # so many lines of work, each of so many cases
    durations, gaps, lates = history.draw(chains, line, seed, scenario, starts=line)
    whole = np.concatenate([history.pools[name] for name in names])
    rng = np.random.default_rng([seed, 4, *_mark(whole)])
    coming = np.array([history.shares[name] for name in names]) / (1 - miss)  # absent patients are booked again
    which = rng.choice(len(names), size=(chains, line), p=coming / coming.sum())
    attends = np.random.default_rng([seed, 6, *_mark(whole)]).random((chains, line)) >= miss[which]
    actual = np.take_along_axis(np.stack([durations[name] for name in names], axis=2), which[:, :, None], axis=2)[:, :, 0]
    expected = np.array([history.pools[name].mean() for name in names])[which]
    typical_gap, typical_late = history.typical(scenario if planned_on is None else planned_on)
    buffers = np.arange(0, length / 2 + _STEP, _STEP)
    room = np.tile(length - buffers, len(extras))[:, None]  # (ways of booking, 1): where the booking has to end
    allowed = np.repeat(np.asarray(extras), len(buffers))[:, None]  # and how many cases may be booked beyond it
    shape = (len(room), chains)
    planned, ends, operating = (np.zeros(shape) for _ in range(3))
    holding, beyond, done, missed, put_off, session = (np.zeros(shape, dtype=int) for _ in range(6))
    totals = {name: np.zeros(shape) for name in ("sessions", "overran", "booked", "completed", "absent", "deferred", "operating", "unused", "over")}
    each = np.broadcast_to(np.arange(chains)[None, :], shape)
    # where each line of work has got to, and the cases put off that wait to be booked again: those put off in the
    # session now open (held) are not offered until it has closed
    at, bookings, again = (np.zeros(shape, dtype=int) for _ in range(3))
    queue = np.zeros((*shape, _QUEUE), dtype=int)
    head, waiting, held = (np.zeros(shape, dtype=int) for _ in range(3))
    lost = np.zeros(shape, dtype=bool)  # a line of work that had more cases put off than it could hold
    kept = planned_on is not None and not late_finish
    if kept:
        # The lists are held as the booking office's own day would leave them. A case goes back to be booked again when
        # that day would have turned it away, and not when the changed day does: otherwise the changed day would
        # rebook the lists after it, and the comparison would stop being of the same lists.
        _, usual_gaps, usual_lates = history.draw(chains, line, seed, planned_on, starts=line)
        usual_end, usual_ran = np.zeros(shape), np.zeros(shape, dtype=bool)
    if not late_finish:
        comes_back = np.random.default_rng([seed, 7, *_mark(whole)]).random((chains, line))  # whether a case put off comes the next time
    if booked:
        by_kind, in_open = np.zeros((chains, len(names)), dtype=int), np.zeros((chains, len(names)), dtype=int)
    way, chain = np.indices(shape)

    def next_up():
        """The case each line would book next: one put off before, if any waits, and otherwise the next in the line."""
        back = waiting > 0
        return back, np.where(back, queue[way, chain, head % _QUEUE], np.minimum(at, line - 1))

    def of(values):
        """What the case being booked has, in each line: with nothing ever put off, every line is at the same place."""
        return values[:, step][None, :] if late_finish else values[each, case]

    always, never = np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)
    for step in range(line if late_finish else _PATIENCE * line):
        if late_finish:
            active, back, case = always, never, None
        else:
            active = (at < line) | (waiting > 0)
            if not active.any():
                break
            back, case = next_up()
        fits = active & (holding > 0) & (planned + typical_gap + of(expected) <= room)
        squeezed = active & (holding > 0) & ~fits & (beyond < allowed)  # booked although the rule says the session is full
        closing = active & (holding > 0) & ~fits & ~squeezed  # the session is full: count it, and this case opens the next
        ran = done > 0
        over = np.where(ran, np.maximum(ends - length, 0), 0.0)
        for name, amount in (("sessions", 1), ("overran", over > 0), ("booked", holding), ("completed", done), ("absent", missed), ("deferred", put_off),
                             ("operating", operating), ("unused", np.where(ran, np.maximum(length - ends, 0), length)), ("over", over)):
            totals[name] += np.where(closing, amount, 0)
        if booked:
            by_kind += np.where(closing[0][:, None], in_open, 0)
            in_open = np.where(closing[0][:, None], 0, in_open)
        session += closing
        if not late_finish:  # the session has closed: the cases it put off come first into the next
            waiting, held = np.where(closing, waiting + held, waiting), np.where(closing, 0, held)
            back, case = next_up()
        # the booking
        first = closing | (holding == 0)
        planned = np.where(active, np.where(first, typical_late, planned + typical_gap) + of(expected), planned)  # the first case of a session allows for a late start
        beyond = np.where(closing, 0, beyond + squeezed)
        holding = np.where(closing, 1, holding + active)
        ends, operating = np.where(closing, 0.0, ends), np.where(closing, 0.0, operating)
        done, missed, put_off = (np.where(closing, 0, count) for count in (done, missed, put_off))
        # the day
        here = np.where(back, comes_back[each, again % line] >= miss[which[each, case]], attends[each, case]) if not late_finish else of(attends)
        starts = np.where(done > 0, ends + (of(gaps) if late_finish else gaps[each, bookings % line]), lates[each, session % line])
        stopped = active & here & (starts + of(expected) > length) if not late_finish else never
        goes = active & here & ~stopped
        ends = np.where(goes, starts + of(actual), ends)
        operating = np.where(goes, operating + of(actual), operating)
        done, missed, put_off = done + goes, missed + (active & ~here), put_off + stopped
        if booked:
            np.add.at(in_open, (chain[0][goes[0]], np.broadcast_to(of(which), shape)[0][goes[0]]), 1)
        if late_finish:
            continue
        # on to the next: a case put off, or one that came back and then did not attend, waits for the session after
        head, waiting, again = head + (back & active), waiting - (back & active), again + (back & active)
        at, bookings = at + (~back & active), bookings + active
        again_later = stopped
        if kept:
            usual_ran &= ~closing
            usual_start = np.where(usual_ran, usual_end + usual_gaps[each, (bookings - 1) % line], usual_lates[each, session % line])
            again_later = active & here & (usual_start + of(expected) > length)
            usual_goes = active & here & ~again_later
            usual_end = np.where(usual_goes, usual_start + of(actual), usual_end)
            usual_ran |= usual_goes
        due = again_later | (active & back & ~here)
        lost |= due & (waiting + held >= _QUEUE)
        returns = due & (waiting + held < _QUEUE)
        if returns.any():
            queue[way[returns], chain[returns], ((head + waiting + held) % _QUEUE)[returns]] = case[returns]
            held = held + returns
    count = np.maximum(totals["sessions"].sum(axis=1), 1)
    per = {name: totals[name].sum(axis=1) / count for name in totals}
    curve = pd.DataFrame({
        "minutes left free": np.tile(buffers.astype(float), len(extras)), "extra cases booked": np.repeat(np.asarray(extras), len(buffers)),
        "chance of overrun": per["overran"], "cases per session": per["booked"], "completed per session": per["completed"],
        "absent per session": per["absent"], "deferred per session": per["deferred"], "share of the session used": per["operating"] / length,
        "minutes unused at the end": per["unused"], "mean minutes over per session": per["over"],
    })
    if not late_finish:
        # A line of work not followed to its end has done its quick cases and not yet the ones that wait longest, so
        # what it shows is not the mix of the work. Such a way of booking is marked, and nothing is read off it.
        curve["work followed to its end"] = ~(lost | (at < line) | (waiting > 0)).any(axis=1)
    if not booked:
        return curve
    return curve, {name: int(by_kind[:, k].sum()) for k, name in enumerate(names)}  # with no buffer: completed, in a session that finished


def _choose(curve: pd.DataFrame, risk: float, by: str = "completed per session"):
    """The way of booking that does best among those within the risk accepted, or nothing if none is.

    Best is the most cases completed, or the least cost where costs were given; then the fewest extra cases, then the
    least time left free.
    """
    fine = curve[(curve["chance of overrun"] <= risk) & (curve["completed per session"] > 0) & curve.get("work followed to its end", True)]
    if not len(fine):
        return None
    order = fine.sort_values([by, "extra cases booked", "minutes left free"], ascending=[by != "completed per session", True, True], kind="stable")
    return order.iloc[0]


def _plot(result: Result) -> Chart:
    curve = result.details["booking rule"]
    chart = Chart(title="Chance of overrun by minutes left free in a session", ylabel="chance of overrun", xlabel="minutes left free")
    if "extra cases booked" in curve and curve["extra cases booked"].nunique() > 1:  # each number of extra bookings is its own way of booking
        for position, (extra, part) in enumerate(curve.groupby("extra cases booked", sort=True)):
            label = "no extra bookings" if not extra else f"{extra} extra booking" + ("" if extra == 1 else "s")
            chart.layers.append(Layer("line", label, part["minutes left free"], part["chance of overrun"], colour=position))
    else:
        chart.layers = [Layer("line", "chance of overrun", curve["minutes left free"], curve["chance of overrun"], colour=0)]
    return chart


def _values(given, name: str) -> list:
    """The values of the outcome column that a caller named, as a list."""
    if given is None:
        return []
    return [given] if pd.api.types.is_scalar(given) else list(given)


def sessions(
    table: pd.DataFrame,
    session: str,
    start: str,
    end: str,
    session_start: str,
    session_end: str,
    procedure: str | None = None,
    surgeon: str | None = None,
    planned: str | None = None,
    risk: float = 0.2,
    session_length: float | None = None,
    needed: float | None = None,
    scenarios: Iterable[Scenario] = (),
    level: float = 0.9,
    runs: int = 2000,
    seed: int = 0,
    outcome: str | None = None,
    completed: object = None,
    absent: object = None,
    deferred: object = None,
    absent_rate: float | None = None,
    extra: int = 1,
    late_finish: bool = True,
    gap_minutes: float | None = None,
    overrun_cost: float | None = None,
    unused_cost: float | None = None,
    session_cost: float | None = None,
) -> Result:
    """Say how lists ran, how to book them, and how many sessions an amount of activity needs.

    Parameters
    ----------
    table
        One row per case that was done; or, with ``outcome``, one row per
        case that was booked, whether or not it went ahead.
    session
        Name of the column saying which session each case was in: a list
        identifier, the same on every case of that list.
    start, end
        Names of the columns holding when each case started and finished.
        Needed for every case that was done.
    session_start, session_end
        Names of the columns holding when the session was planned to start
        and to end, the same on every case of a session.
    procedure
        Name of the column holding what was done. Each procedure with enough
        cases gets durations of its own.
    surgeon
        Name of the column holding who operated. Used to show where a
        surgeon's times differ from the procedure's, and when the lists are
        replayed as they were booked.
    planned
        Name of the column holding the minutes each case was booked for.
        Shown against what the cases took.
    risk
        The chance of a session overrunning that you accept: 0.2 for one
        list in five.
    session_length
        Minutes in the session to plan for. Defaults to the commonest
        planned length in the table.
    needed
        Treatments a week to complete: for example
        ``unbooked treatments per week needed`` from ``waiting_list``. The
        result then says how many sessions a week that takes.
    scenarios
        ``Scenario`` objects: ``turnaround=0.8`` for a fifth less time
        between cases, ``late_start=0.5`` for late starts halved.
    level
        Width of the ranges.
    runs
        How many times each list is run.
    seed
        Same seed, same answer.
    outcome
        Name of the column saying what became of each booking. With it, the
        table is one row per booked case.
    completed
        The value, or list of values, of ``outcome`` that mean the case was
        done. Required with ``outcome``.
    absent
        The values of ``outcome`` that mean the case did not go ahead for a
        reason that has nothing to do with how full the list was: the
        patient did not arrive, or the case was cancelled. How often this
        happens is learned, by procedure, and booked for.
    deferred
        The values of ``outcome`` that mean the case was put off because the
        list ran out of time. That is a result of how the list was booked,
        not a chance event, so it is counted and reported but never treated
        as a reason to book more.
    absent_rate
        The share of bookings that do not go ahead, as an assumption, where
        the table cannot show it (0.1 for one in ten). Used for every
        procedure, in place of anything learned.
    extra
        The most cases to try booking beyond what the rule allows, where
        some bookings do not go ahead. 1 by default; 0 for none.
    late_finish
        Whether a list may run past its planned end to finish the patients
        who came, which is the default. ``False`` applies a stopping rule: a
        case is not started if it could not be expected to end by the
        planned end, and is counted as deferred.
    gap_minutes
        Minutes between one case ending and the next starting, where the
        table cannot show it because no session in it has two cases.
    overrun_cost, unused_cost, session_cost
        What a minute past the planned end costs, what a minute unused at
        the end costs, and what a session costs. Given any of them, every
        way of booking is priced, and the one recommended is the cheapest
        for each completed treatment among those within the risk accepted.
        Nothing is assumed about these: left out, nothing is priced. Without
        ``session_cost`` the figure is a score for comparing, not a cost.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per session as it ran.
        ``.details["durations"]`` is what each procedure takes and what to
        book it at; ``.details["booking rule"]`` what each way of booking
        gives: cases booked and completed, the chance of overrun, minutes
        over and unused, and cost if asked for;
        ``.details["booking guide"]`` the mixes of cases that fill a
        session at the risk accepted; ``.details["replay"]`` how often the
        lists as booked were expected to overrun, against how often they
        did.

    Examples
    --------
    >>> import hospitools as ht
    >>> made = ht.synthetic.make_theatres(seed=1, weeks=12)
    >>> result = ht.sessions(made.cases, session="session_id", start="case_start", end="case_end",
    ...                      session_start="session_start", session_end="session_end", procedure="procedure", runs=300)
    >>> guide = result.details["booking guide"]
    """
    runs = whole_number(runs, "runs", minimum=100)
    seed = whole_number(seed, "seed", minimum=0)
    extra = whole_number(extra, "extra", minimum=0)

    def number(value, name, what, least=0.0, below=None):
        if value is None:
            return None
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < least or (below is not None and value >= below):
            raise ValueError(f"{name} must be {what}, got {value!r}")
        return float(value)

    for name, value in (("risk", risk), ("level", level)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1, got {value!r}" + (f". For {value:g}%, give {name}={value / 100:g}" if name == "risk" and isinstance(value, (int, float)) and 1 <= value < 100 else ""))
    if session_length is not None and not (isinstance(session_length, (int, float, np.integer, np.floating)) and not isinstance(session_length, bool) and np.isfinite(session_length) and session_length > 0):
        raise ValueError(f"session_length must be a number above 0, in minutes, got {session_length!r}")
    needed = number(needed, "needed", "a number of 0 or more, in treatments a week")
    absent_rate = number(absent_rate, "absent_rate", "the share of bookings that do not go ahead, from 0 to under 1", below=1.0)
    gap_minutes = number(gap_minutes, "gap_minutes", "a number of 0 or more, in minutes")
    overrun_cost = number(overrun_cost, "overrun_cost", "a number of 0 or more, for each minute past the planned end")
    unused_cost = number(unused_cost, "unused_cost", "a number of 0 or more, for each minute unused at the end")
    session_cost = number(session_cost, "session_cost", "a number of 0 or more, for each session")
    if not isinstance(late_finish, (bool, np.bool_)):
        raise ValueError(f"late_finish must be True or False, got {late_finish!r}")
    priced = any(value is not None for value in (overrun_cost, unused_cost, session_cost))
    if outcome is None and any(value is not None for value in (completed, absent, deferred)):
        raise ValueError("completed=, absent= and deferred= name values of the outcome column, and no outcome column was given")
    if outcome is not None and completed is None:
        raise ValueError(f"say which values of {outcome!r} mean the case was done: completed='...' or a list of them")

    given = (("procedure", procedure), ("surgeon", surgeon), ("planned", planned), ("outcome", outcome))
    roles = {"session": session, "start": start, "end": end, "session_start": session_start, "session_end": session_end} | {role: column for role, column in given if column}
    booked_rows = resolve_columns(table, list(roles), roles, datetimes=["start", "end", "session_start", "session_end"])
    notes = list(booked_rows.attrs.get("notes", []))
    if booked_rows.empty:
        raise ColumnError("the table has no rows")
    if outcome:
        kinds_of_end = {"completed": _values(completed, "completed"), "absent": _values(absent, "absent"), "deferred": _values(deferred, "deferred")}
        named = [value for values in kinds_of_end.values() for value in values]
        if len(set(named)) < len(named):
            raise ValueError("a value of the outcome column is named under more than one of completed=, absent= and deferred=")
        seen_values = set(booked_rows["outcome"].dropna().unique())
        unknown = [value for value in kinds_of_end["completed"] if value not in seen_values]
        if unknown:
            raise ColumnError(f"completed={unknown!r} names values that are not in {outcome!r}. It holds: {sorted(map(str, seen_values))}")
        for name in ("absent", "deferred"):  # a table may simply have none of these, but a misspelling should not pass unseen
            unseen = [value for value in kinds_of_end[name] if value not in seen_values]
            if unseen:
                notes.append(f"No booking has the outcome {unseen!r}, named in {name}=. If that is a misspelling, those bookings were refused above or are missing.")
        unplaced = booked_rows["outcome"].isna() | ~booked_rows["outcome"].isin(named)
        if unplaced.any():
            others = sorted(map(str, set(booked_rows.loc[unplaced, "outcome"].dropna().unique())))
            raise ColumnError(
                f"{int(unplaced.sum())} rows have an outcome that is not named as completed, absent or deferred" + (f": {others[:6]}" if others else " (it is empty)")
                + ". Every booking has to be one of the three; leave out the rows that are none of them"
            )
        booked_rows["fate"] = np.select([booked_rows["outcome"].isin(kinds_of_end["completed"]), booked_rows["outcome"].isin(kinds_of_end["absent"])], ["completed", "absent"], "deferred")
    else:
        booked_rows["fate"] = "completed"
    was_done = booked_rows["fate"] == "completed"
    for role, column in (("session", session), ("session_start", session_start), ("session_end", session_end)):
        if booked_rows[role].isna().any():
            raise ColumnError(f"{column!r} is missing on {int(booked_rows[role].isna().sum())} rows. Every case needs its session, its own start and end, and the session's planned start and end")
    for role, column in (("start", start), ("end", end)):
        if booked_rows.loc[was_done, role].isna().any():
            raise ColumnError(f"{column!r} is missing on {int(booked_rows.loc[was_done, role].isna().sum())} rows. Every case" + (" that was done" if outcome else "") + " needs its session, its own start and end, and the session's planned start and end")
    if (booked_rows.loc[was_done, "end"] <= booked_rows.loc[was_done, "start"]).any():
        raise ColumnError(f"{end!r} is not after {start!r} on {int((booked_rows.loc[was_done, 'end'] <= booked_rows.loc[was_done, 'start']).sum())} rows. A case has to take some time")
    if (booked_rows["session_end"] <= booked_rows["session_start"]).any():
        raise ColumnError(f"{session_end!r} is not after {session_start!r} on {int((booked_rows['session_end'] <= booked_rows['session_start']).sum())} rows")
    split = booked_rows.groupby("session", sort=False)[["session_start", "session_end"]].nunique().max(axis=1)
    if (split > 1).any():
        raise ColumnError(
            f"{int((split > 1).sum())} sessions have more than one planned start or end among their cases, for example {split[split > 1].index[0]!r}. "
            f"{session!r} has to name one session, with one planned start and end"
        )
    booked_rows["procedure"] = label_groups(booked_rows["procedure"])[0] if procedure else "all"
    if surgeon:
        booked_rows["surgeon"] = label_groups(booked_rows["surgeon"])[0]
    if planned:
        booked_for = pd.to_numeric(booked_rows["planned"], errors="coerce")
        if (booked_for.notna() != booked_rows["planned"].notna()).any() or (booked_for < 0).any() or np.isinf(booked_for).any():
            raise ColumnError(f"{planned!r} must hold minutes: numbers of 0 or more, or nothing")
        booked_rows["planned"] = booked_for
    if not was_done.any():
        raise ColumnError("no case in the table was done, so there is nothing to learn how long cases take from")

    minute = pd.Timedelta(minutes=1)
    data = booked_rows[was_done].copy()  # the cases that were done: everything about time is learned from these
    data["minutes"] = (data["end"] - data["start"]) / minute
    data = data.sort_values(["session_start", "session", "start", "end", "minutes"], kind="stable").reset_index(drop=True)
    by_session = data.groupby("session", sort=False)
    data["gap"] = (data["start"] - by_session["end"].shift()) / minute  # empty for the first case of a session
    overlapping = int((data["gap"] < 0).sum())
    # every session that had a booking, including any where no case went ahead
    lists = booked_rows.groupby("session", sort=False).agg(session_start=("session_start", "first"), session_end=("session_end", "first"), bookings=("fate", "size"),
                                                           absent=("fate", lambda fate: int((fate == "absent").sum())), deferred=("fate", lambda fate: int((fate == "deferred").sum()))).reset_index()
    ran = by_session.agg(cases=("minutes", "size"), operating=("minutes", "sum"), first_start=("start", "min"), finish=("end", "max"))
    lists = lists.join(ran, on="session").sort_values(["session_start", "session"], kind="stable").reset_index(drop=True)
    lists["cases"] = lists["cases"].fillna(0).astype(int)
    lists["operating"] = lists["operating"].fillna(0.0)
    lists["length"] = (lists["session_end"] - lists["session_start"]) / minute
    lists["late"] = (lists["first_start"] - lists["session_start"]) / minute  # empty where no case went ahead
    lists["over"] = ((lists["finish"] - lists["session_end"]) / minute)
    lists["overran"] = lists["over"] > 0
    count_sessions, count_cases, count_bookings = len(lists), len(data), len(booked_rows)
    if count_sessions < _MIN_SESSIONS:
        raise ColumnError(f"the table holds {count_sessions} sessions; at least {_MIN_SESSIONS} are needed to learn how lists run")
    astray = int(((lists["first_start"] < lists["session_start"] - pd.Timedelta(hours=12)) | (lists["finish"] > lists["session_end"] + pd.Timedelta(hours=12))).sum())

    # ---- what each kind of case takes ----------------------------------------------------------------
    sizes = data["procedure"].value_counts()
    one_pool = len(sizes[sizes >= _MIN_CASES]) == 0  # nothing has enough cases of its own: one pool for everything
    # A procedure that was booked and never done has no durations to learn. A rare one joins the other rare procedures,
    # as it would with a few cases; one booked often, or with no such pool to join, is kept apart and named.
    booked_sizes = booked_rows["procedure"].value_counts()
    shared = one_pool or bool(((sizes > 0) & (sizes < _MIN_CASES)).any())
    unobserved = sorted((name for name in booked_sizes.index if name not in sizes.index and (booked_sizes[name] >= _MIN_CASES or not shared)), key=str)
    few = sorted(set(booked_rows["procedure"]) - set(sizes[sizes >= _MIN_CASES].index) - set(unobserved))
    kind_of_procedure = {name: ("all" if one_pool else _OTHER if name in few else name) for name in set(booked_rows["procedure"]) - set(unobserved)}
    taken = set(kind_of_procedure.values())
    for name in unobserved:
        kind_of_procedure[name] = name if name not in taken else f"{name} (never done)"
    unobserved_kinds = [kind_of_procedure[name] for name in unobserved]
    data["kind"] = data["procedure"].map(kind_of_procedure)
    booked_rows["kind"] = booked_rows["procedure"].map(kind_of_procedure)
    kinds_by_size = data["kind"].value_counts()
    pools = {name: data.loc[data["kind"] == name, "minutes"].to_numpy() for name in kinds_by_size.index}
    shares = {name: float(kinds_by_size[name] / count_cases) for name in kinds_by_size.index}
    seen_gaps = data["gap"].dropna().clip(lower=0).to_numpy()
    gaps = np.array([gap_minutes]) if gap_minutes is not None else seen_gaps
    lates = lists["late"].dropna().to_numpy()
    history = _History(pools, gaps, lates, shares)

    # how often a booking does not go ahead, by procedure where there are enough bookings to say
    outcomes = booked_rows.groupby("kind")["fate"].value_counts().unstack(fill_value=0).reindex(columns=["completed", "absent", "deferred"], fill_value=0)
    learned = outcomes.reindex(list(pools)).fillna(0)  # a procedure never done says nothing of how often the others are missed
    overall_miss = float(learned["absent"].sum() / max(learned.sum().sum(), 1))
    miss = {}
    for name in pools:
        row = outcomes.loc[name] if name in outcomes.index else pd.Series({"completed": 0, "absent": 0, "deferred": 0})
        miss[name] = absent_rate if absent_rate is not None else float(row["absent"] / row.sum()) if row.sum() >= 30 else overall_miss
    if any(rate >= 0.95 for rate in miss.values()):
        raise ColumnError("nineteen in twenty bookings of a procedure, or more, did not go ahead. Check which values of the outcome column are named as absent")
    absences = any(rate > 0 for rate in miss.values())
    extras = tuple(range(extra + 1)) if absences else (0,)

    lengths = lists["length"].round().value_counts()
    length = float(session_length) if session_length is not None else float(sorted(lengths[lengths == lengths.max()].index)[0])
    scenarios = check_scenarios(scenarios, "sessions", _SUPPORTS)
    for scenario in scenarios:
        if any(part.groups for part in scenario.parts):
            raise ValueError(f"scenario {scenario.name!r} names groups. sessions changes turnaround and late starts for every list alike")

    # ---- question 6: which mixes use the time best --------------------------------------------------------
    commonest = sorted(pools, key=lambda name: (-len(pools[name]), history.keys[name]))[:_MAX_KINDS]
    quickest = max(min(float(pool.mean()) for pool in pools.values()), 1.0)
    most = int(min(max(_MAX_IN_A_SESSION, np.ceil(length / quickest) + 2), 400))  # more cases than a session of this length could hold
    guide, stopped = _guide(history, commonest, length, risk, runs, seed, most)

    # ---- question 5: how likely an overrun is, booked as now and booked to a rule ---------------------------
    too_long = sorted(str(name) for name, pool in pools.items() if pool.mean() > length)

    def price(curve: pd.DataFrame, undone: bool = False) -> pd.DataFrame:
        """Add what each way of booking costs, and the sessions it needs, where those were asked for. Work that cannot all be done needs no number of sessions."""
        curve = curve.copy()
        if priced:
            unit = "cost" if session_cost is not None else "loss score"
            curve[f"{unit} per session"] = (session_cost or 0.0) + (overrun_cost or 0.0) * curve["mean minutes over per session"] + (unused_cost or 0.0) * curve["minutes unused at the end"]
            curve[f"{unit} per completed treatment"] = (curve[f"{unit} per session"] / curve["completed per session"]).where(curve["completed per session"] > 0)
        if needed is not None:
            sound = (curve["completed per session"] > 0) & (not undone) & curve.get("work followed to its end", True)
            curve["sessions per week needed"] = (needed / curve["completed per session"]).where(sound) if needed else 0.0
            if priced:
                curve[f"{unit} per week"] = curve["sessions per week needed"] * curve[f"{unit} per session"]
        return curve

    def never_starts(past: _History, scenario: Scenario = BASELINE) -> list:
        """Procedures the stopping rule would never let start, so that the work could not all be done."""
        return [] if late_finish else [str(name) for name in _never_started(past, length, scenario)]

    judged_by = ("cost per completed treatment" if session_cost is not None else "loss score per completed treatment") if priced else "completed per session"
    stuck = never_starts(history)
    soonest = float(lates.min()) if len(lates) else 0.0
    never = (f"with the stopping rule a case of {', '.join(stuck)} is never started, since sessions begin {soonest:g} minutes late at the least and "
             + ("it takes" if len(stuck) == 1 else "they take") + f" too long to be expected to end within {length:g} minutes. That work is never completed, so no number of sessions delivers it")
    undone = (  # why the work cannot all be done, whatever is booked: then nothing is recommended, in the headline or in any table
        "not given: no case of " + ", ".join(map(str, unobserved)) + " was completed, so nothing shows how long " + ("it takes" if len(unobserved) == 1 else "they take") if unobserved else
        f"not given: {', '.join(too_long)} " + ("takes" if len(too_long) == 1 else "take") + f" longer on average than a session of {length:g} minutes" if too_long else
        "not given: " + never if stuck else None
    )
    curve = price(_rule(history, length, runs, seed, absent=miss, extras=extras, late_finish=bool(late_finish), most=most), bool(undone))
    within = _choose(curve, risk, judged_by)
    reached = bool((curve["chance of overrun"] <= risk).any())  # some way of booking keeps to the risk
    cut_short = int((~curve["work followed to its end"]).sum()) if "work followed to its end" in curve else 0
    if not undone and reached and within is None:  # every way within the risk was cut short, or completes nothing
        undone = ("not given: the simulation reached its limit before the work was done. Some cases are put off so often that their lines of work could not be "
                  "followed to the end, and what was seen by then is not the mix of the work" if cut_short else "not given: no way of booking within the risk completes any case")
    chosen = None if undone else within
    usable = chosen is not None  # a rule that misses the risk asked for, or cannot do all of the work, is not recommended
    least = float(curve["chance of overrun"].min())
    withheld = undone or f"not given: no way of booking tried brings the chance of overrun to {risk:.0%}"

    # the lists as they were really booked, run on what their cases usually take
    replay_runs = min(runs, 400)
    longest = max(int(lists["cases"].max()), 1)  # every case of every list is run, however many there are
    own = {}
    if surgeon:  # a surgeon with enough cases of a procedure is replayed on their own times
        for (kind, who), group in data.groupby(["kind", "surgeon"], sort=True):
            if len(group) >= _MIN_CASES:
                own[(kind, who)] = group["minutes"].to_numpy()
    replay = _History({**pools, **{f"{kind}\x00{who}": pool for (kind, who), pool in own.items()}}, gaps, lates, shares)
    drawn, drawn_gaps, drawn_late = replay.draw(replay_runs, longest, seed)
    expected_chance = np.zeros(count_sessions)
    done_in = {name: cases for name, cases in by_session}
    for row, name in enumerate(lists["session"]):
        cases = done_in.get(name)
        if cases is None:  # nothing went ahead, so nothing could overrun
            continue
        finish = drawn_late.copy()
        taken = dict.fromkeys(replay.pools, 0)
        for kind, who in zip(cases["kind"].to_numpy(), cases["surgeon"].to_numpy() if surgeon else [None] * len(cases)):
            pool_name = f"{kind}\x00{who}" if (kind, who) in own else kind
            finish = finish + drawn[pool_name][:, taken[pool_name]]
            taken[pool_name] += 1
        finish = finish + drawn_gaps[:, : len(cases) - 1].sum(axis=1)
        expected_chance[row] = (finish > lists["length"].iloc[row]).mean()
    seen, said = float(lists["overran"].mean()), float(expected_chance.mean())
    spread = float(np.sqrt((expected_chance * (1 - expected_chance)).sum()) / count_sessions)
    bands = pd.cut(lists["cases"], bins=[-1, 0, 2, 4, 6, 9, np.inf], labels=["none", "1 to 2", "3 to 4", "5 to 6", "7 to 9", "10 or more"])
    replayed = pd.DataFrame({"cases in the session": bands, "overran": lists["overran"], "expected": expected_chance}).groupby("cases in the session", observed=True).agg(
        sessions=("overran", "size"), **{"share that overran": ("overran", "mean"), "share expected to overrun": ("expected", "mean")}).reset_index()

    # ---- question 4: how many sessions the activity needs ----------------------------------------------------
    tail = (1 - level) / 2
    rereads = np.random.default_rng([seed, 5])
    alike = (lists["length"].round() == round(length)).to_numpy()  # sessions planned at the length being planned for
    now_rate = float(lists.loc[alike, "cases"].mean()) if alike.any() else None
    # what those sessions did, against all the work: a rate from lists that never did a procedure says nothing of it
    in_alike = data["session"].isin(lists.loc[alike, "session"])
    never_there = sorted(str(name) for name in pools if not (in_alike & (data["kind"] == name)).any()) if alike.any() else []
    mix_differs = False
    if alike.any() and not alike.all():
        there = data.loc[in_alike, "kind"].value_counts(normalize=True)
        mix_differs = any(abs(float(there.get(name, 0.0)) - shares[name]) > 0.05 for name in pools)
    as_now, to_rule = [], []
    position = pd.Series(np.arange(count_sessions), index=lists["session"])
    of_case = position.loc[data["session"]].to_numpy()  # which session each case is in
    minutes, kind_of, gap_of = data["minutes"].to_numpy(), data["kind"].to_numpy(), data["gap"].clip(lower=0).to_numpy()
    late_of = lists["late"].to_numpy()
    relearn = outcome is not None and absent_rate is None and absences  # how often bookings are missed is learned, so it is unsure too
    if relearn:
        known = booked_rows[booked_rows["kind"].isin(list(pools))]
        booked_in = position.loc[known["session"]].to_numpy()
        missed_row = known["fate"].eq("absent").to_numpy()
        kind_at = pd.Index(list(pools)).get_indexer(known["kind"])
    for _ in range(40):  # the history read again from a resampling of its sessions, to see how far the answers move
        times = np.bincount(rereads.integers(0, count_sessions, size=count_sessions), minlength=count_sessions)  # how often each session is drawn
        again = np.repeat(np.arange(count_cases), times[of_case])
        if (times * alike).sum():
            as_now.append(float((lists["cases"].to_numpy() * times * alike).sum() / (times * alike).sum()))
        reread_pools = {name: (minutes[again][kind_of[again] == name] if (kind_of[again] == name).any() else pools[name]) for name in pools}
        reread_gaps, reread_lates = gap_of[again], np.repeat(late_of, times)
        reread_gaps, reread_lates = reread_gaps[~np.isnan(reread_gaps)], reread_lates[~np.isnan(reread_lates)]
        reread = _History(reread_pools, gaps if gap_minutes is not None or not len(reread_gaps) else reread_gaps, reread_lates if len(reread_lates) else lates, shares)
        if unobserved or too_long or never_starts(reread):
            continue
        miss_again = miss
        if relearn:  # from every booking on the sessions drawn, those where nothing went ahead included
            weight = times[booked_in]
            booked_again = np.bincount(kind_at, weights=weight, minlength=len(pools))
            missed_again = np.bincount(kind_at[missed_row], weights=weight[missed_row], minlength=len(pools))
            overall_again = float(missed_again.sum() / max(booked_again.sum(), 1))
            miss_again = {name: float(missed_again[k] / booked_again[k]) if booked_again[k] >= 30 else overall_again for k, name in enumerate(pools)}
            if any(rate >= 0.95 for rate in miss_again.values()):
                continue
        found = _choose(price(_rule(reread, length, 300, seed, absent=miss_again, extras=extras, late_finish=bool(late_finish), most=most)), risk, judged_by)
        if found is not None and not any(pool.mean() > length for pool in reread_pools.values()):  # only a reading that gives a rule counts towards the range
            to_rule.append(float(found["completed per session"]))
    now_low, now_high = np.quantile(as_now, [tail, 1 - tail]) if as_now else (np.nan, np.nan)
    rule_low, rule_high = np.quantile(to_rule, [tail, 1 - tail]) if to_rule else (np.nan, np.nan)
    some = "" if len(to_rule) == 40 else f" (from the {len(to_rule)} of 40 readings of the history that gave a rule)"

    # ---- what was found ---------------------------------------------------------------------------------------
    over = lists.loc[lists["overran"], "over"]
    headline = {
        "sessions": count_sessions, "cases": count_cases, "cases per session": round(float(lists["cases"].mean()), 2),
        **({f"cases per session, in sessions of {length:g} minutes": round(now_rate, 2)} if lengths.size > 1 and now_rate is not None else {}),
        **({"bookings": count_bookings, "share of bookings that did not go ahead": round(float((booked_rows["fate"] == "absent").mean()), 3),
            "share of bookings deferred because the list ran out of time": round(float((booked_rows["fate"] == "deferred").mean()), 3)} if outcome else {}),
        "share of session time spent operating": round(float(lists["operating"].sum() / lists["length"].sum()), 3),
        "share of sessions that overran": round(seen, 3),
        "minutes over, when a session overran": round(float(over.mean()), 1) if len(over) else 0.0,
        "minutes late starting, on average": round(float(lates.mean()), 1),
        "minutes between cases, on average": round(float(gaps.mean()), 1) if len(gaps) else 0.0,
        "session length planned for (minutes)": length,
    }
    leave_free = f"minutes to leave free for a {risk:.0%} chance of overrun"
    if chosen is not None:
        headline[leave_free] = float(chosen["minutes left free"])
        if absences:
            headline["extra cases to book beyond the rule"] = int(chosen["extra cases booked"])
        headline["cases per session booked that way"] = round(float(chosen["cases per session"]), 2)
        if absences or not late_finish:
            headline["completed per session booked that way"] = round(float(chosen["completed per session"]), 2)
        if not late_finish:
            headline["deferred per session booked that way"] = round(float(chosen["deferred per session"]), 3)
        headline["completed per session range" if absences or not late_finish else "cases per session range"] = span(rule_low, rule_high) + some if to_rule else "not given: no reading of the history gave a rule"
        headline["chance of overrun booked that way"] = round(float(chosen["chance of overrun"]), 3)
        if priced:
            headline[judged_by + " booked that way"] = float(chosen[judged_by])
    else:
        headline[leave_free] = withheld
        if not reached:
            headline["least chance of overrun any way of booking gives"] = round(least, 3)
    headline["refits meeting the risk and fitting all procedures out of 40"] = len(to_rule)
    if needed is not None:
        headline["treatments per week to deliver"] = needed
        if needed == 0:  # nothing to do takes no sessions, whatever the lists are like
            headline["sessions per week needed, booked as now"] = 0.0
            headline["sessions per week needed, booked to the rule"] = 0.0
        else:
            if unobserved:
                headline["sessions per week needed, booked as now"] = undone
            elif now_rate is None:
                headline["sessions per week needed, booked as now"] = f"not given: no session in the table was planned at {length:g} minutes"
            elif never_there:
                headline["sessions per week needed, booked as now"] = (
                    f"not given: sessions of {length:g} minutes in the table never did " + ", ".join(never_there) + ", so their cases per session say nothing of that work"
                )
            elif now_rate == 0:
                headline["sessions per week needed, booked as now"] = f"not given: no case went ahead in a session of {length:g} minutes"
            else:
                headline["sessions per week needed, booked as now"] = float(needed / now_rate)
                headline["booked as now range"] = span(needed / now_high, needed / now_low) if now_low > 0 else "not given"
            if usable and chosen["completed per session"] > 0:
                headline["sessions per week needed, booked to the rule"] = float(needed / chosen["completed per session"])
                headline["booked to the rule range"] = (span(needed / rule_high, needed / rule_low) + some) if to_rule and rule_low > 0 else "not given: no reading of the history gave a rule"
                if priced:
                    headline[judged_by.replace("per completed treatment", "per week") + " booked that way"] = float(chosen[judged_by.replace("per completed treatment", "per week")])
            else:
                headline["sessions per week needed, booked to the rule"] = withheld

    details = {}
    rows = []
    typical_gap = float(gaps.mean()) if len(gaps) else 0.0
    for name in sorted(pools, key=lambda name: (-len(pools[name]), str(name))):
        pool = pools[name]
        row = {"procedure": name, "cases": len(pool), "share of cases": shares[name], "minutes on average": float(pool.mean()), "middle case (minutes)": float(np.median(pool)),
               f"minutes that cover {1 - risk:.0%} of cases": float(np.quantile(pool, 1 - risk)), "spread (standard deviation)": float(pool.std(ddof=1)) if len(pool) > 1 else 0.0,
               "minutes to book, with the gap after": float(pool.mean() + typical_gap)}
        if planned:
            booked_now = data.loc[data["kind"] == name, "planned"]
            known = booked_now.notna()  # only where a booked time was recorded: the comparison is case by case
            row["cases with a booked time"] = int(known.sum())
            row["minutes booked now, on average"] = float(booked_now[known].mean()) if known.any() else np.nan
            row["booked less taken"] = float((booked_now[known] - data.loc[booked_now.index[known], "minutes"]).mean()) if known.any() else np.nan
        rows.append(row)
    durations = pd.DataFrame(rows)
    if not procedure:
        durations = durations.drop(columns=["procedure", "share of cases"])
    details["durations"] = durations
    if surgeon and own:
        details["durations by surgeon"] = pd.DataFrame([
            {"procedure": kind, "surgeon": who, "cases": len(pool), "minutes on average": float(pool.mean()),
             "against the procedure as a whole": float(pool.mean() - pools[kind].mean())}
            for (kind, who), pool in sorted(own.items(), key=lambda item: (str(item[0][0]), str(item[0][1])))
        ])
    if outcome or absent_rate is not None:
        table_of_outcomes = outcomes.reindex(list(pools) + unobserved_kinds).fillna(0).astype(int).rename(columns={"completed": "completed", "absent": "did not go ahead", "deferred": "deferred, out of time"})
        table_of_outcomes.insert(0, "booked", table_of_outcomes.sum(axis=1))
        table_of_outcomes["share that does not go ahead, as used"] = [miss.get(name, np.nan) for name in table_of_outcomes.index]
        details["outcomes"] = table_of_outcomes.rename_axis("procedure").reset_index()
    shown = curve if absences or not late_finish else curve.drop(columns=["extra cases booked", "completed per session", "absent per session", "deferred per session"])
    if "work followed to its end" in shown and shown["work followed to its end"].all():  # only worth a column when it says something
        shown = shown.drop(columns="work followed to its end")
    details["booking rule"] = shown
    details["booking guide"] = guide  # all of it: cutting it short is for whoever prints it
    details["replay"] = replayed
    if lengths.size > 1:
        mix = data.assign(length=data["session"].map(lists.set_index("session")["length"].round())).groupby("length")["kind"].value_counts(normalize=True).unstack(fill_value=0.0)
        mix.loc["all sessions"] = pd.Series(shares)
        mix.insert(0, "sessions", [int((lists["length"].round() == value).sum()) if value != "all sessions" else count_sessions for value in mix.index])
        details["mix by session length"] = mix.rename_axis("minutes planned").reset_index()

    if scenarios:
        def as_row(name, best):
            if best is None:
                return {"scenario": name, "minutes left free": np.nan, "cases per session": np.nan, "chance of overrun": np.nan}
            row = {"scenario": name, "minutes left free": float(best["minutes left free"]), "cases per session": float(best["cases per session"]),
                   **({"completed per session": float(best["completed per session"])} if absences or not late_finish else {}),
                   "chance of overrun": float(best["chance of overrun"]), "share of the session used": float(best["share of the session used"])}
            if absences:
                row["extra cases booked"] = int(best["extra cases booked"])
            if needed is not None and not too_long and best["completed per session"] > 0:
                row["sessions per week needed"] = float(needed / best["completed per session"]) if needed else 0.0
            return row

        rows = [as_row("baseline", chosen)]
        for scenario in scenarios:
            blocked = bool(unobserved or too_long or never_starts(history, scenario))
            changed = price(_rule(history, length, runs, seed, scenario, absent=miss, extras=extras, late_finish=bool(late_finish), most=most), blocked)
            best = None if blocked else _choose(changed, risk, judged_by)
            row = as_row(scenario.name, best)
            if chosen is not None:
                if best is not None:
                    row["change in cases per session"] = float(best["cases per session"] - chosen["cases per session"])
                # the lists as the baseline books them, with only the day changed: the booking office plans on the history as it is
                kept = _rule(history, length, runs, seed, scenario, absent=miss, extras=extras, late_finish=bool(late_finish), most=most, planned_on=BASELINE)
                same = kept[(kept["minutes left free"] == chosen["minutes left free"]) & (kept["extra cases booked"] == chosen["extra cases booked"])].iloc[0]
                row["chance of overrun with the booking unchanged"] = float(same["chance of overrun"])
            rows.append(row)
        details["scenarios"] = pd.DataFrame(rows)
        details["scenario definitions"] = describe(scenarios)

    out = lists.rename(columns={"session_start": "planned start", "session_end": "planned end", "operating": "minutes operating",
                                "length": "minutes planned", "late": "minutes late starting", "over": "minutes past the planned end"})
    out["share of the session used"] = out["minutes operating"] / out["minutes planned"]
    out = out[["session", "planned start", "planned end", "minutes planned", *(["bookings", "absent", "deferred"] if outcome else []), "cases", "minutes operating",
               "share of the session used", "minutes late starting", "minutes past the planned end", "overran"]]

    assumptions = [
        f"Everything about time is learned from {count_cases:,} cases in {count_sessions:,} sessions as they ran. A case takes from {start!r} to {end!r}; "
        f"a session is planned from {session_start!r} to {session_end!r}, and has overrun if its last case ends after that.",
        "A booked list is run by drawing, for each case, a time that a case of that procedure really took; between cases, a gap that really "
        "passed between two cases; and at the start, how late a session really started. " + (
            "The order of the cases does not matter to when the list finishes, and is not modelled." if late_finish else
            "With a stopping rule the order matters: cases are taken in the order they were booked, with those put off before coming first."),
        "Cases on a list are taken to be independent: a slow first case says nothing about the second. The replay tests this: if lists "
        "overran more often than their cases' usual times say they should, a check fails.",
        f"The booking rule is: take the work as it comes, in the proportions the history shows; book each case at the minutes its procedure "
        f"takes on average plus the average gap, allowing for the average late start; and when the next case would leave less than the buffer "
        f"free, close the session and open the next with that case. No case is dropped for being awkward to fit. " + (
            "What is booked depends only on those averages, as the history has them: the seed changes how the day runs and never what is booked. " if late_finish else
            "The averages booked on are as the history has them, and never from the draws; a case the day puts off is booked first into the next list. ") +
        f"Buffers are tried in "
        f"steps of {_STEP} minutes, on a session of {length:g} minutes.",
        (f"Of the ways of booking with a chance of overrun of {risk:.0%} or less, the one given is the cheapest for each completed treatment, at the costs supplied."
         if priced else f"Of the ways of booking with a chance of overrun of {risk:.0%} or less, the one given completes the most cases; then the fewest extra bookings, then the least time left free."),
        f"The booking guide combines the {len(commonest)} commonest " + ("procedures" if procedure else "kinds of case") + ". A mix is listed when it fits at the "
        "risk accepted and one more case of any of them would not" + (". It takes every booked case to go ahead, so with absences it errs on the side of caution." if absences else "."),
        f"Ranges come from reading the history 40 times over from a resampling of its sessions; only the readings that give a rule within the risk "
        f"count towards them. For a procedure with up to {_REREAD_UP_TO} cases, each run of a list also draws from its own resampling of that procedure's times.",
    ]
    if absences:
        source = (f"{absent_rate:.0%} of bookings are taken not to go ahead, for every procedure: an assumption given, not learned." if absent_rate is not None else
                  f"How often a booking does not go ahead is learned from {outcome!r}, by procedure where there are thirty bookings and from all of them together otherwise.")
        assumptions.append(
            source + " Each booking is independent of the others. A patient who does not come takes no time and the cases after move up; the gaps "
            "between cases are the gaps the history shows, which already hold any time lost that way, so it is not counted twice. Their booking comes "
            "round again, so each procedure is booked that much more often and the cases completed are in the proportions of the work."
        )
        assumptions.append(
            f"Up to {extra} more " + ("case is" if extra == 1 else "cases are") + " tried on top of what the rule allows. If everyone comes, the list runs long: that is in its chance of overrun."
            if extra else "No extra bookings are tried (extra=0)."
        )
    else:
        assumptions.append(
            "Every case that was booked is taken to happen. The table does not say which bookings did not go ahead; give outcome= with one row "
            "for each booking, or absent_rate= as an assumption."
        )
    if outcome and kinds_of_end["deferred"]:
        assumptions.append(
            "Cases put off because a list ran out of time are counted and shown. They are a result of how lists were booked, so they are "
            "not treated as chance, and are never a reason to book more."
        )
    assumptions.append(
        "A list may run past its planned end to finish everyone who came." if late_finish else
        "A stopping rule applies (late_finish=False): a case is not started if, at its average length, it would end after the planned end. It is "
        "counted as deferred, and is the first case booked into the next session, ahead of the work still waiting, and again until it is done. "
        "So the stopping rule changes how many sessions the work takes and never which work gets done: the cases completed stay in the "
        "proportions of the work. Fewer overruns bought this way are paid for in sessions."
    )
    if relearn:
        assumptions.append("Each of the 40 readings learns again how often bookings do not go ahead, from the bookings on the sessions it drew, so the ranges hold that uncertainty too.")
    if scenarios:
        assumptions.append(
            "For each scenario, the chance of overrun with the booking unchanged is for the lists exactly as the baseline books them, cases and "
            "all, with only the day running differently. The other figures are for lists booked afresh by someone who knows of the change."
        )
    if gap_minutes is not None:
        assumptions.append(f"The gap between cases is {gap_minutes:g} minutes, as given, and not what the table shows.")
    if priced:
        assumptions.append(
            "Costs are as supplied: " + ", ".join(f"{value:g} {what}" for value, what in ((overrun_cost, "for each minute past the planned end"),
                                                                                          (unused_cost, "for each minute unused at the end"), (session_cost, "for each session")) if value is not None)
            + ". Minutes over and minutes unused are averaged over every session, those that ended on time included. Time idle between cases is not priced"
            + ("." if session_cost is not None else ". With no cost for a session, the figure is a score for comparing ways of booking, not a cost.")
        )
    if few and not one_pool:
        assumptions.append(f"Procedures with fewer than {_MIN_CASES} cases share one set of durations, as {_OTHER!r}: " + ", ".join(str(name) for name in few[:8]) + (f", and {len(few) - 8} more" if len(few) > 8 else "") + ".")
    elif one_pool and procedure:
        assumptions.append(f"No procedure has {_MIN_CASES} cases, so every case shares one set of durations.")
    if lengths.size > 1:
        assumptions.append(
            f"Sessions were planned at {lengths.size} different lengths. How they ran is measured against each one's own length; the booking rule "
            f"and guide are for {length:g} minutes" + (", the commonest" if session_length is None else "") + ". Give session_length= for another."
        )
    if stopped:
        assumptions.append(f"The booking guide stopped after weighing up {_MAX_MIXES:,} mixes that fit. With cases this short against a session this long, it is not complete.")
    if needed is not None:
        assumptions.append(
            f"Sessions needed are the treatments a week divided by cases completed per session: as sessions of {length:g} minutes were booked in the table, "
            "and as the rule would book the work. The activity is taken to have the mix of procedures the table has: if what is waiting is a "
            "different mix, the sessions needed are different too. They are an average: a rota is whole sessions."
            + (f" Booked as now is for the mix that sessions of {length:g} minutes did, which is not the mix of all the work: see the mix by session length." if mix_differs and not never_there else "")
        )
    assumptions += notes

    half = count_sessions // 2
    early, late_half = data[data["session"].isin(lists["session"].iloc[:half])], data[data["session"].isin(lists["session"].iloc[half:])]
    drifted = []
    for name, pool in pools.items():
        a, b = early.loc[early["kind"] == name, "minutes"], late_half.loc[late_half["kind"] == name, "minutes"]
        if len(a) >= _MIN_CASES and len(b) >= _MIN_CASES:
            error = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
            if abs(b.mean() - a.mean()) > max(3 * error, 0.1 * pool.mean()):
                drifted.append(f"{name}: {a.mean():.0f} minutes in the earlier half of the sessions, {b.mean():.0f} in the later")
    tolerance = 0.05 + 2 * spread
    checks = [
        Check(
            "enough sessions to learn from", count_sessions >= 50,
            f"{count_sessions} sessions and {count_cases:,} cases" + ("" if count_sessions >= 50 else ": under fifty sessions, so how often lists overran is known only roughly"),
        ),
        Check(
            "lists overran about as often as their cases' usual times say", abs(seen - said) <= tolerance,
            f"{seen:.0%} of sessions overran; run on what their cases usually take, {said:.0%} were expected to" + (
                "" if abs(seen - said) <= tolerance else
                ". The gap is more than chance allows. Cases on the same list are not independent, or late starts and gaps go with the "
                "length of the list: the chances of overrun here are " + ("too low" if seen > said else "too high")),
        ),
        Check(
            "the risk accepted can be reached", reached,
            (f"leaving {within['minutes left free']:g} minutes free" + (f" and booking {int(within['extra cases booked'])} extra" if absences else "") + f" gives a {within['chance of overrun']:.0%} chance of overrun") if within is not None else
            "some way of booking keeps to it, though none can be recommended: see the other checks" if reached else
            f"no way of booking tried, up to half the session left free, brings the chance of overrun below {least:.0%}: "
            "late starts or single long cases overrun a session on their own. No buffer and no sessions needed are given",
        ),
        Check(
            "the turnaround between cases was observed", len(seen_gaps) > 0 or gap_minutes is not None,
            (f"{gap_minutes:g} minutes, as given" if gap_minutes is not None else f"{len(seen_gaps):,} gaps between one case and the next") if len(seen_gaps) or gap_minutes is not None else
            "no session in the table has two cases, so nothing shows how long passes between one case and the next. It is taken to be nothing, "
            "which books lists of several cases too full. Give gap_minutes=",
        ),
        Check(
            "what cases take has not shifted", not drifted,
            "each procedure took about the same in the earlier and later halves of the sessions" if not drifted else
            "; ".join(drifted[:4]) + (f"; and {len(drifted) - 4} more" if len(drifted) > 4 else "") + ". The durations used are the average of both",
        ),
        Check(
            "no case starts before the one before it has ended", overlapping == 0,
            "none" if overlapping == 0 else
            f"{overlapping} cases start before the previous case in the same session ended. Either the session ran in two rooms, or times are "
            "wrong. Each is counted as following on with no gap",
        ),
        Check(
            "cases fall on their session's day", astray == 0,
            "all do" if astray == 0 else f"{astray} sessions have a case more than twelve hours outside the planned session. Check that {session!r} names one list on one day",
        ),
    ]
    if cut_short:
        checks.append(Check(
            "every line of work was followed to its end", False,
            f"{cut_short} of {len(curve)} ways of booking reached the simulation's limit with cases still waiting to be booked again. What they show "
            "by then favours the cases that get done quickly, so they are left out of the recommendation and given no sessions needed or weekly cost",
        ))
    if unobserved:
        checks.append(Check(
            "every booked procedure has a completed case", False,
            ", ".join(f"{name} ({int(booked_sizes[name])} bookings)" for name in unobserved) + ": booked and never done, so nothing shows how long "
            "a case takes. That work cannot be planned, and no rule or number of sessions is given. Leave those bookings out to plan the rest, or "
            "give them the name of a procedure that was done if they are the same work",
        ))
    if stuck:
        checks.append(Check("the stopping rule lets every procedure start", False, never + ". Allow lists to finish late, start them on time, or plan a longer session"))
    if never_there:
        checks.append(Check(
            "sessions of the length planned for did every kind of work", False,
            f"sessions of {length:g} minutes in the table never did " + ", ".join(never_there) + ". Their cases per session cannot price that work, so no figure is given "
            "for booking as now. The rule books all the work, and its figure stands",
        ))
    if too_long:
        checks.append(Check(
            "every procedure fits in a session", False,
            ", ".join(too_long) + (" takes" if len(too_long) == 1 else " take") + f" longer on average than the {length:g} minutes planned for. Such a case "
            "is booked on its own and overruns; no sessions needed are given for a rule that cannot book all of the work",
        ))
    if len(guide) == 0:
        checks.append(Check("some mix of cases fits the session", False, f"no single case of the commonest procedures fits {length:g} minutes with a {risk:.0%} chance of overrun or less"))
    copied = copied_rows_check(table, len(set(roles.values())))
    if copied:
        checks.append(copied)

    settings = record_settings(
        "sessions", table, {"session": session, "start": start, "end": end, "session_start": session_start, "session_end": session_end,
                            "procedure": procedure, "surgeon": surgeon, "planned": planned, "outcome": outcome},
        risk=risk, session_length=length, needed=needed, scenarios=[s.name for s in scenarios], level=level, runs=runs, seed=seed,
        completed=None if completed is None else str(completed), absent=None if absent is None else str(absent), deferred=None if deferred is None else str(deferred),
        absent_rate=absent_rate, extra=extra, late_finish=bool(late_finish), gap_minutes=gap_minutes, overrun_cost=overrun_cost, unused_cost=unused_cost, session_cost=session_cost,
    )
    return Result("sessions", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
