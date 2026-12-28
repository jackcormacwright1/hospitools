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


def _rule(history: _History, length: float, runs: int, seed: int, scenario: Scenario = BASELINE, booked: bool = False):
    """Sessions booked one after another from the work as it comes, for every buffer: the risk and the cases that gives.

    The work is a long line of cases in the proportions the history shows. Each is booked at its procedure's expected
    time. When the next case would leave less than the buffer free, the session is closed and that case opens the next
    one: it is never dropped, so every case in the line is done, in the proportions it came in. A case too long for
    any session is booked on its own.

    With ``booked``, also gives how many cases of each procedure were booked with no buffer.
    """
    names = history.order()
    chains, line = max(runs // 10, 50), 240  # so many lines of work, each of so many cases
    durations, gaps, lates = history.draw(chains, line, seed, scenario, starts=line)
    rng = np.random.default_rng([seed, 4, *_mark(np.concatenate([history.pools[name] for name in names]))])
    which = rng.choice(len(names), size=(chains, line), p=[history.shares[name] for name in names])
    actual = np.take_along_axis(np.stack([durations[name] for name in names], axis=2), which[:, :, None], axis=2)[:, :, 0]
    expected = np.array([history.pools[name].mean() for name in names])[which]
    typical_gap, typical_late = float(gaps.mean()), float(lates.mean())
    buffers = np.arange(0, length / 2 + _STEP, _STEP)
    room = (length - buffers)[:, None]  # (buffers, 1): where the booking has to end
    shape = (len(buffers), chains)
    planned, ends, operating, holding = (np.zeros(shape) for _ in range(4))
    session = np.zeros(shape, dtype=int)
    closed, overran, cases, used, unused = (np.zeros(shape) for _ in range(5))
    each = np.arange(chains)[None, :]
    for place in range(line):
        longer = planned + typical_gap + expected[:, place]
        fits = (holding > 0) & (longer <= room)
        closing = (holding > 0) & ~fits  # the session is full: count it, and this case opens the next
        closed += closing
        overran += closing & (ends > length)
        cases += np.where(closing, holding, 0)
        used += np.where(closing, operating, 0)
        unused += np.where(closing, np.maximum(length - ends, 0), 0)
        session += closing
        planned = np.where(fits, longer, typical_late + expected[:, place])
        ends = np.where(fits, ends + gaps[:, place] + actual[:, place], lates[each, session] + actual[:, place])
        operating = np.where(fits, operating + actual[:, place], actual[:, place])
        holding = np.where(fits, holding + 1, 1)
    done = np.maximum(closed.sum(axis=1), 1)
    curve = pd.DataFrame({
        "minutes left free": buffers.astype(float), "chance of overrun": overran.sum(axis=1) / done, "cases per session": cases.sum(axis=1) / done,
        "share of the session used": used.sum(axis=1) / done / length, "minutes unused at the end": unused.sum(axis=1) / done,
    })
    if not booked:
        return curve
    in_closed = np.arange(line)[None, :] < cases[0][:, None]  # with no buffer: the cases that went into a finished session
    return curve, {name: int((which[in_closed] == k).sum()) for k, name in enumerate(names)}


def _choose(curve: pd.DataFrame, risk: float) -> pd.Series:
    """The least buffer that brings the chance of overrun down to the risk accepted, or the largest tried if none does."""
    fine = curve[curve["chance of overrun"] <= risk]
    return fine.iloc[0] if len(fine) else curve.iloc[-1]


def _plot(result: Result) -> Chart:
    curve = result.details["booking rule"]
    chart = Chart(title="Chance of overrun by minutes left free in a session", ylabel="chance of overrun", xlabel="minutes left free")
    chart.layers = [Layer("line", "chance of overrun", curve["minutes left free"], curve["chance of overrun"], colour=0)]
    return chart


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
) -> Result:
    """Say how lists ran, how to book them, and how many sessions an amount of activity needs.

    Parameters
    ----------
    table
        One row per case that was done.
    session
        Name of the column saying which session each case was in: a list
        identifier, the same on every case of that list.
    start, end
        Names of the columns holding when each case started and finished.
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
        Treatments a week to deliver: for example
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

    Returns
    -------
    Result
        ``.to_frame()`` has one row per session as it ran.
        ``.details["durations"]`` is what each procedure takes and what to
        book it at; ``.details["booking rule"]`` the chance of overrun and
        the cases per session for each amount of time left free;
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
    for name, value in (("risk", risk), ("level", level)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1, got {value!r}" + (f". For {value:g}%, give {name}={value / 100:g}" if name == "risk" and isinstance(value, (int, float)) and 1 <= value < 100 else ""))
    for name, value in (("session_length", session_length), ("needed", needed)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0 or (name == "session_length" and value == 0)):
            raise ValueError(f"{name} must be a number " + ("above 0, in minutes" if name == "session_length" else "of 0 or more, in treatments a week") + f", got {value!r}")

    given = (("procedure", procedure), ("surgeon", surgeon), ("planned", planned))
    roles = {"session": session, "start": start, "end": end, "session_start": session_start, "session_end": session_end} | {role: column for role, column in given if column}
    data = resolve_columns(table, list(roles), roles, datetimes=["start", "end", "session_start", "session_end"])
    notes = list(data.attrs.get("notes", []))
    if data.empty:
        raise ColumnError("the table has no rows")
    for role, column in (("session", session), ("start", start), ("end", end), ("session_start", session_start), ("session_end", session_end)):
        if data[role].isna().any():
            raise ColumnError(f"{column!r} is missing on {int(data[role].isna().sum())} rows. Every case needs its session, its own start and end, and the session's planned start and end")
    if (data["end"] <= data["start"]).any():
        raise ColumnError(f"{end!r} is not after {start!r} on {int((data['end'] <= data['start']).sum())} rows. A case has to take some time")
    if (data["session_end"] <= data["session_start"]).any():
        raise ColumnError(f"{session_end!r} is not after {session_start!r} on {int((data['session_end'] <= data['session_start']).sum())} rows")
    split = data.groupby("session", sort=False)[["session_start", "session_end"]].nunique().max(axis=1)
    if (split > 1).any():
        raise ColumnError(
            f"{int((split > 1).sum())} sessions have more than one planned start or end among their cases, for example {split[split > 1].index[0]!r}. "
            f"{session!r} has to name one session, with one planned start and end"
        )
    data["procedure"] = label_groups(data["procedure"])[0] if procedure else "all"
    if surgeon:
        data["surgeon"] = label_groups(data["surgeon"])[0]
    if planned:
        booked_for = pd.to_numeric(data["planned"], errors="coerce")
        if (booked_for.notna() != data["planned"].notna()).any() or (booked_for < 0).any() or np.isinf(booked_for).any():
            raise ColumnError(f"{planned!r} must hold minutes: numbers of 0 or more, or nothing")
        data["planned"] = booked_for

    minute = pd.Timedelta(minutes=1)
    data["minutes"] = (data["end"] - data["start"]) / minute
    data = data.sort_values(["session_start", "session", "start", "end", "minutes"], kind="stable").reset_index(drop=True)
    by_session = data.groupby("session", sort=False)
    data["gap"] = (data["start"] - by_session["end"].shift()) / minute  # empty for the first case of a session
    overlapping = int((data["gap"] < 0).sum())
    lists = by_session.agg(
        session_start=("session_start", "first"), session_end=("session_end", "first"), cases=("minutes", "size"),
        operating=("minutes", "sum"), first_start=("start", "min"), finish=("end", "max"),
    ).reset_index()
    lists["length"] = (lists["session_end"] - lists["session_start"]) / minute
    lists["late"] = (lists["first_start"] - lists["session_start"]) / minute
    lists["over"] = (lists["finish"] - lists["session_end"]) / minute
    lists["overran"] = lists["over"] > 0
    count_sessions, count_cases = len(lists), len(data)
    if count_sessions < _MIN_SESSIONS:
        raise ColumnError(f"the table holds {count_sessions} sessions; at least {_MIN_SESSIONS} are needed to learn how lists run")
    astray = int(((lists["first_start"] < lists["session_start"] - pd.Timedelta(hours=12)) | (lists["finish"] > lists["session_end"] + pd.Timedelta(hours=12))).sum())

    # ---- what each kind of case takes ----------------------------------------------------------------
    sizes = data["procedure"].value_counts()
    few = sorted(sizes[sizes < _MIN_CASES].index)
    data["kind"] = data["procedure"].where(~data["procedure"].isin(few), _OTHER) if len(sizes) > len(few) else data["procedure"]
    if len(few) and len(sizes) == len(few):  # nothing has enough cases of its own: one pool for everything
        data["kind"] = "all"
    kinds_by_size = data["kind"].value_counts()
    pools = {name: data.loc[data["kind"] == name, "minutes"].to_numpy() for name in kinds_by_size.index}
    shares = {name: float(kinds_by_size[name] / count_cases) for name in kinds_by_size.index}
    gaps = data["gap"].dropna().clip(lower=0).to_numpy()
    history = _History(pools, gaps, lists["late"].to_numpy(), shares)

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
    curve = _rule(history, length, runs, seed)
    chosen = _choose(curve, risk)
    reached = bool(chosen["chance of overrun"] <= risk)

    # the lists as they were really booked, run on what their cases usually take
    replay_runs = min(runs, 400)
    longest = int(lists["cases"].max())  # every case of every list is run, however many there are
    own = {}
    if surgeon:  # a surgeon with enough cases of a procedure is replayed on their own times
        for (kind, who), group in data.groupby(["kind", "surgeon"], sort=True):
            if len(group) >= _MIN_CASES:
                own[(kind, who)] = group["minutes"].to_numpy()
    replay = _History({**pools, **{f"{kind}\x00{who}": pool for (kind, who), pool in own.items()}}, gaps, lists["late"].to_numpy(), shares)
    drawn, drawn_gaps, drawn_late = replay.draw(replay_runs, longest, seed)
    expected_chance = np.zeros(count_sessions)
    for row, (_, cases) in zip(count(), by_session):
        finish = drawn_late.copy()
        taken = dict.fromkeys(replay.pools, 0)
        for kind, who in zip(cases["kind"].to_numpy(), cases["surgeon"].to_numpy() if surgeon else [None] * len(cases)):
            name = f"{kind}\x00{who}" if (kind, who) in own else kind
            finish = finish + drawn[name][:, taken[name]]
            taken[name] += 1
        finish = finish + drawn_gaps[:, : len(cases) - 1].sum(axis=1)
        expected_chance[row] = (finish > lists["length"].iloc[row]).mean()
    seen, said = float(lists["overran"].mean()), float(expected_chance.mean())
    spread = float(np.sqrt((expected_chance * (1 - expected_chance)).sum()) / count_sessions)
    bands = pd.cut(lists["cases"], bins=[0, 2, 4, 6, 9, np.inf], labels=["1 to 2", "3 to 4", "5 to 6", "7 to 9", "10 or more"])
    replayed = pd.DataFrame({"cases in the session": bands, "overran": lists["overran"], "expected": expected_chance}).groupby("cases in the session", observed=True).agg(
        sessions=("overran", "size"), **{"share that overran": ("overran", "mean"), "share expected to overrun": ("expected", "mean")}).reset_index()

    # ---- question 4: how many sessions the activity needs ----------------------------------------------------
    tail = (1 - level) / 2
    rereads = np.random.default_rng([seed, 5])
    alike = (lists["length"].round() == round(length)).to_numpy()  # sessions planned at the length being planned for
    now_rate = float(lists.loc[alike, "cases"].mean()) if alike.any() else None
    too_long = sorted(str(name) for name, pool in pools.items() if pool.mean() > length)
    as_now, to_rule = [], []
    position = pd.Series(np.arange(count_sessions), index=lists["session"])
    of_case = position.loc[data["session"]].to_numpy()  # which session each case is in
    minutes, kind_of, gap_of = data["minutes"].to_numpy(), data["kind"].to_numpy(), data["gap"].clip(lower=0).to_numpy()
    for _ in range(40):  # the history read again from a resampling of its sessions, to see how far the answers move
        times = np.bincount(rereads.integers(0, count_sessions, size=count_sessions), minlength=count_sessions)  # how often each session is drawn
        again = np.repeat(np.arange(count_cases), times[of_case])
        if (times * alike).sum():
            as_now.append(float((lists["cases"].to_numpy() * times * alike).sum() / (times * alike).sum()))
        reread_pools = {name: (minutes[again][kind_of[again] == name] if (kind_of[again] == name).any() else pools[name]) for name in pools}
        reread_gaps = gap_of[again]
        reread = _History(reread_pools, reread_gaps[~np.isnan(reread_gaps)], np.repeat(lists["late"].to_numpy(), times), shares)
        to_rule.append(_choose(_rule(reread, length, 300, seed), risk)["cases per session"])
    now_low, now_high = np.quantile(as_now, [tail, 1 - tail]) if as_now else (np.nan, np.nan)
    rule_low, rule_high = np.quantile(to_rule, [tail, 1 - tail])

    # ---- what was found ---------------------------------------------------------------------------------------
    over = lists.loc[lists["overran"], "over"]
    headline = {
        "sessions": count_sessions, "cases": count_cases, "cases per session": round(float(lists["cases"].mean()), 2),
        **({f"cases per session, in sessions of {length:g} minutes": round(now_rate, 2)} if lengths.size > 1 and now_rate is not None else {}),
        "share of session time spent operating": round(float(lists["operating"].sum() / lists["length"].sum()), 3),
        "share of sessions that overran": round(seen, 3),
        "minutes over, when a session overran": round(float(over.mean()), 1) if len(over) else 0.0,
        "minutes late starting, on average": round(float(lists["late"].mean()), 1),
        "minutes between cases, on average": round(float(gaps.mean()), 1) if len(gaps) else 0.0,
        "session length planned for (minutes)": length,
        f"minutes to leave free for a {risk:.0%} chance of overrun": float(chosen["minutes left free"]),
        "cases per session booked that way": round(float(chosen["cases per session"]), 2),
        "cases per session range": span(rule_low, rule_high),
        "chance of overrun booked that way": round(float(chosen["chance of overrun"]), 3),
    }
    usable = reached and not too_long  # a rule that misses the risk asked for, or cannot book some of the work, is not recommended
    withheld = (f"not given: {', '.join(too_long)} " + ("takes" if len(too_long) == 1 else "take") + f" longer on average than a session of {length:g} minutes" if too_long else
                f"not given: no amount of time left free brings the chance of overrun to {risk:.0%}")
    if needed is not None:
        headline["treatments per week to deliver"] = float(needed)
        if now_rate is None:
            headline["sessions per week needed, booked as now"] = f"not given: no session in the table was planned at {length:g} minutes"
        else:
            headline["sessions per week needed, booked as now"] = float(needed / now_rate)
            headline["booked as now range"] = span(needed / now_high, needed / now_low)
        if usable and chosen["cases per session"] > 0:
            headline["sessions per week needed, booked to the rule"] = float(needed / chosen["cases per session"])
            headline["booked to the rule range"] = span(needed / rule_high, needed / rule_low) if rule_low > 0 else "not given: some readings of the history fit no case at all"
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
    details["booking rule"] = curve
    details["booking guide"] = guide.head(25) if len(guide) else guide
    details["replay"] = replayed

    if scenarios:
        rows = [{"scenario": "baseline", "minutes left free": float(chosen["minutes left free"]), "cases per session": float(chosen["cases per session"]),
                 "chance of overrun": float(chosen["chance of overrun"]), "share of the session used": float(chosen["share of the session used"])}]
        for scenario in scenarios:
            changed = _rule(history, length, runs, seed, scenario)
            best = _choose(changed, risk)
            same_buffer = changed[changed["minutes left free"] == chosen["minutes left free"]].iloc[0]
            row = {"scenario": scenario.name, "minutes left free": float(best["minutes left free"]), "cases per session": float(best["cases per session"]),
                   "chance of overrun": float(best["chance of overrun"]), "share of the session used": float(best["share of the session used"]),
                   "change in cases per session": float(best["cases per session"] - chosen["cases per session"]),
                   "chance of overrun with the buffer unchanged": float(same_buffer["chance of overrun"])}
            if needed is not None and best["cases per session"] > 0 and best["chance of overrun"] <= risk and not too_long:
                row["sessions per week needed"] = float(needed / best["cases per session"])
            rows.append(row)
        details["scenarios"] = pd.DataFrame(rows)
        details["scenario definitions"] = describe(scenarios)

    out = lists.rename(columns={"session": "session", "session_start": "planned start", "session_end": "planned end", "operating": "minutes operating",
                                "length": "minutes planned", "late": "minutes late starting", "over": "minutes past the planned end"})
    out["share of the session used"] = out["minutes operating"] / out["minutes planned"]
    out = out[["session", "planned start", "planned end", "minutes planned", "cases", "minutes operating", "share of the session used",
               "minutes late starting", "minutes past the planned end", "overran"]]

    assumptions = [
        f"Everything is learned from {count_cases:,} cases in {count_sessions:,} sessions as they ran. A case takes from {start!r} to {end!r}; "
        f"a session is planned from {session_start!r} to {session_end!r}, and has overrun if its last case ends after that.",
        "A booked list is run by drawing, for each case, a time that a case of that procedure really took; between cases, a gap that really "
        "passed between two cases; and at the start, how late a session really started. The order of the cases does not matter to when "
        "the list finishes, and is not modelled.",
        "Cases on a list are taken to be independent: a slow first case says nothing about the second. The replay tests this: if lists "
        "overran more often than their cases' usual times say they should, a check fails.",
        f"Every case that was booked is taken to happen. Cancellations on the day and patients who do not arrive are not in this version, "
        "so cases per session, and the sessions an amount of activity needs, are a little optimistic.",
        f"The booking rule is: take the work as it comes, in the proportions the history shows; book each case at the minutes its procedure "
        f"takes on average plus the average gap, allowing for the average late start; and when the next case would leave less than the buffer "
        f"free, close the session and open the next with that case. No case is dropped for being awkward to fit, so the cases done are in the "
        f"proportions of the work. The buffer given is the least, in steps of {_STEP} minutes, that brings the chance of overrun to {risk:.0%} "
        f"on a session of {length:g} minutes.",
        f"The booking guide combines the {len(commonest)} commonest " + ("procedures" if procedure else "kinds of case") + ". A mix is listed when it fits at the "
        "risk accepted and one more case of any of them would not.",
        f"Ranges come from reading the history 40 times over from a resampling of its sessions. For a procedure with up to {_REREAD_UP_TO} cases, "
        "each run of a list also draws from its own resampling of that procedure's times.",
    ]
    if few and len(sizes) > len(few):
        assumptions.append(f"Procedures with fewer than {_MIN_CASES} cases share one set of durations, as {_OTHER!r}: " + ", ".join(str(name) for name in few[:8]) + (f", and {len(few) - 8} more" if len(few) > 8 else "") + ".")
    elif few:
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
            f"Sessions needed are the treatments a week divided by cases per session: as sessions of {length:g} minutes were booked in the table, "
            "and as the rule would book the same mix of cases. The activity is taken to have the mix of procedures the table has: if "
            "what is waiting is a different mix, the sessions needed are different too."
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
            f"leaving {chosen['minutes left free']:g} minutes free gives a {chosen['chance of overrun']:.0%} chance of overrun" if reached else
            f"even with {chosen['minutes left free']:g} minutes left free, half the session, the chance of overrun is {chosen['chance of overrun']:.0%}: "
            "late starts or single long cases overrun a session on their own",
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
                            "procedure": procedure, "surgeon": surgeon, "planned": planned},
        risk=risk, session_length=length, needed=needed, scenarios=[s.name for s in scenarios], level=level, runs=runs, seed=seed,
    )
    return Result("sessions", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
