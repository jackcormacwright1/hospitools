"""Where will the waiting list be, who on it will have waited too long, and what activity gets it to a target?

The list is rolled forward a week at a time, by how long each person has
waited. Everyone still waiting gets a week older, the week's new pathways
join, some leave untreated, and the week's treatments are shared out. How many
are treated and who is picked are kept apart: the history says how many
treatments there are in a week, and separately how likely someone is to be
picked at each length of wait. Changing who is picked therefore never changes
how many are treated.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hospitools._ahead import span
from hospitools._core import WEEK, record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import ColumnError, as_moment, copied_rows_check, label_groups, refuse_group_called_all, resolve_columns, whole_number
from hospitools.results import Check, Result
from hospitools.scenarios import BASELINE, ORDERS, Scenario, check_scenarios, describe

_SUPPORTS = {"demand", "treatments", "removals", "order", "timing"}
_MIN_HISTORY = 8  # weeks of history, at the very least, to learn rates from
_MIN_EXITS = 60  # treatments in a band of weeks waited before it is given a rate of its own
_MIN_REMOVALS = 30  # and removals, which are fewer, so their bands are wider
_MIN_OWN = 20  # exits before a priority within a group is given rates of its own at all
_CLEARLY_UNLIKE = 10.83  # two bands this far apart would agree by chance one time in a thousand
_MULTIPLIERS = (1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0)  # of present activity, tried in the search
_FEWER = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)  # tried as well when the target is already likely to be met


@dataclass
class _Past:
    """The table laid out for the engine: who is waiting now, and what happened in each week of the history."""

    now: pd.Timestamp
    classes: pd.DataFrame  # one row per class of pathway: its group and its priority
    group_of: np.ndarray  # which group each class belongs to
    groups: list
    current: np.ndarray  # (classes, weeks waited): waiting now, with no date booked, and able to be treated this week
    exposure: np.ndarray  # (history weeks, classes, weeks waited): on the list at some point in the week
    treated: np.ndarray  # the same shape: treated in the week
    removed: np.ndarray  # the same shape: left untreated in the week
    added: np.ndarray  # the same shape: joined in the week able to be treated in it, by weeks waited at the end of it
    sizes: np.ndarray  # (history weeks + 1, groups): waiting at each week's end, the first being the start of the history
    over: np.ndarray  # (history weeks + 1, thresholds): of those, how many had waited each threshold or more
    labelled: bool  # whether exits are known to be treatments or removals
    pick_exposure: np.ndarray | None = None  # as exposure, but only those who could have been treated that week
    held_now: np.ndarray | None = None  # (classes, weeks waited, weeks until available): waiting now, not yet able to be treated
    added_held: np.ndarray | None = None  # (history weeks, classes, weeks waited, weeks until available less one): joined not yet able to be treated
    reserved: np.ndarray | None = None  # (classes, weeks waited now, week booked for): waiting now with a date; the last slot is beyond the forecast
    booked_in_activity: bool = True  # whether a booked treatment uses one of its week's treatments
    overdue: int = 0  # waiting now with a booked date that has passed
    treated_unavailable: int = 0  # treated in the history before the date they were available from
    unavailable_now: int = 0  # waiting now with a date they are available from that falls in a later week, booked or not
    booked_too_soon: int = 0  # waiting now with a booked date before the date they are available from
    marks: list = None  # for each group, numbers that stand for its data: its random numbers are chosen by them

    def __post_init__(self):
        if self.pick_exposure is None:
            self.pick_exposure = self.exposure
        if self.marks is None:
            self.marks = _marks(self)

    def joined(self) -> np.ndarray:
        """(history weeks, classes, weeks waited): everybody who joined in each week, whether or not they could be treated in it."""
        return self.added if self.added_held is None else self.added + self.added_held.sum(axis=3)

    def everyone(self) -> np.ndarray:
        """(classes, weeks waited): everybody waiting now, whether or not they are booked or available."""
        out = self.current.copy()
        if self.held_now is not None:
            out += self.held_now.sum(axis=2)
        if self.reserved is not None:
            out += self.reserved.sum(axis=2)
        return out


def _digest(*arrays) -> tuple[int, int]:
    """Two numbers that stand for some counts, the same whatever empty weeks waited are added at the end."""
    last = max((int(np.flatnonzero(a.reshape(-1, a.shape[-1]).any(axis=0))[-1]) + 1 if a.any() else 0) for a in arrays)
    hashed = hashlib.blake2b(digest_size=8)
    for a in arrays:
        hashed.update(np.ascontiguousarray(a[..., :last], dtype=np.int64).tobytes())
        hashed.update(b"|")
    value = int.from_bytes(hashed.digest(), "big")
    return value >> 32, value & 0xFFFFFFFF


def _history_of(past: _Past, members) -> tuple:
    """Everything known about some classes, in a form that does not depend on what they are called."""
    return past.everyone()[members], past.exposure[:, members], past.treated[:, members], past.removed[:, members], past.joined()[:, members]


def _marks(past: _Past) -> list:
    """For each group, numbers made from its data. Two groups with the same data throughout are told apart in order."""
    found = [_digest(*_history_of(past, np.flatnonzero(past.group_of == g))) for g in range(len(past.groups))]
    return [(*mark, sum(1 for other in found[:g] if other == mark)) for g, mark in enumerate(found)]


def _lay_out(data: pd.DataFrame, now: pd.Timestamp, history: int, thresholds, horizon: int, labelled: bool, booked_in_activity: bool = True) -> _Past:
    """Count the table into weeks ending on ``now``, by class and by whole weeks waited at the end of each week."""
    classes = data[["group", "priority"]].drop_duplicates().sort_values(["group", "priority"], kind="stable").reset_index(drop=True)
    index = {pair: k for k, pair in enumerate(zip(classes["group"], classes["priority"]))}
    which = np.fromiter((index[pair] for pair in zip(data["group"], data["priority"])), dtype=int, count=len(data))
    groups = list(dict.fromkeys(classes["group"]))
    group_of = classes["group"].map({g: k for k, g in enumerate(groups)}).to_numpy()

    start, clock, end = data["start"].to_numpy(), data["clock"].to_numpy(), data["end"].to_numpy()
    moment = now.to_datetime64()
    open_now = (np.isnat(end) | (end >= moment)) & (start < moment)
    week = np.timedelta64(7, "D")
    first = moment - history * week
    waited_now = ((moment - clock) // week).astype(int)
    longest = int(waited_now[open_now].max(initial=0))
    ages = max(longest, int(((np.where(np.isnat(end), moment, end) - clock) // week).max(initial=0))) + horizon + 2

    def weeks_until(when, origin):
        """Whole weeks from ``origin`` until each date; 0 for no date or one already past."""
        known = np.where(np.isnat(when), origin, when)  # no date counts as no wait
        return np.maximum((known - origin) // week, 0).astype(int)

    # someone with a date they are available from cannot be treated before the week that date falls in
    free_from = data["available"].to_numpy() if "available" in data else None
    dated = data["booked"].to_numpy() if "booked" in data else None
    joined_week = first + np.maximum((start - first) // week, 0) * week  # the start of the week each pathway joined in
    wait_at_joining = weeks_until(free_from, joined_week) if free_from is not None else np.zeros(len(data), dtype=int)
    wait_now = weeks_until(free_from, moment) if free_from is not None else np.zeros(len(data), dtype=int)
    has_date = open_now & ~np.isnat(dated) & (dated >= moment) if dated is not None else np.zeros(len(data), dtype=bool)
    overdue = int((open_now & ~np.isnat(dated) & (dated < moment)).sum()) if dated is not None else 0
    not_yet = int((open_now & (wait_now > 0)).sum())
    too_soon_booked = int((has_date & ~np.isnat(free_from) & (dated < free_from)).sum()) if free_from is not None and dated is not None else 0
    in_history = (start >= first) & (start < moment)
    furthest = max(int(wait_at_joining[in_history].max(initial=0)), int(wait_now[open_now & ~has_date].max(initial=0)))
    slots = min(furthest, horizon) + 1 if furthest else 0  # how far ahead anyone has to be held back, in weeks

    def count(mask, age):
        out = np.zeros((len(classes), ages), dtype=np.int64)
        np.add.at(out, (which[mask], np.clip(age[mask], 0, ages - 1)), 1)
        return out

    def count_held(mask, age, wait):
        out = np.zeros((len(classes), ages, slots), dtype=np.int64)
        np.add.at(out, (which[mask], np.clip(age[mask], 0, ages - 1), np.clip(wait[mask], 0, slots - 1)), 1)
        return out

    shape = (history, len(classes), ages)
    exposure, pick_exposure, treated, removed, added = (np.zeros(shape, dtype=np.int64) for _ in range(5))
    added_held = np.zeros((*shape, slots), dtype=np.int64) if slots else None
    sizes = np.zeros((history + 1, len(groups)), dtype=np.int64)
    over = np.zeros((history + 1, len(thresholds)), dtype=np.int64)
    group_row = group_of[which]
    was_treated = data["treated"].to_numpy()
    too_soon = 0
    for j in range(history + 1):
        edge = first + j * week  # the end of week j - 1, and the start of week j
        waiting = (start < edge) & (np.isnat(end) | (end >= edge))
        waited = ((edge - clock) // week).astype(int)
        sizes[j] = np.bincount(group_row[waiting], minlength=len(groups))
        over[j] = [(waiting & (waited >= n)).sum() for n in thresholds]
        if j == history:
            break
        ends = edge + week
        at_end = ((ends - clock) // week).astype(int)  # whole weeks waited by the end of this week
        joins = (start >= edge) & (start < ends)
        leaves = (end >= edge) & (end < ends) & ~np.isnat(end)
        able = np.ones(len(data), dtype=bool) if free_from is None else (np.isnat(free_from) | (free_from < ends))
        exposure[j] = count(waiting | joins, at_end)
        pick_exposure[j] = count((waiting | joins) & able, at_end)
        added[j] = count(joins & able, at_end)
        if slots:
            added_held[j] = count_held(joins & ~able, at_end, wait_at_joining - 1)  # held in the slot one below the weeks still to wait
        if labelled:
            treated[j] = count(leaves & was_treated, at_end)
            removed[j] = count(leaves & ~was_treated, at_end)
            too_soon += int((leaves & was_treated & ~able).sum())
        else:
            removed[j] = count(leaves, at_end)  # how they left is not known, so all are simply exits
    current = count(open_now & ~has_date & (wait_now == 0), waited_now)
    held_now = count_held(open_now & ~has_date & (wait_now > 0), waited_now, wait_now) if slots else None
    reserved = None
    if has_date.any():
        reserved = np.zeros((len(classes), ages, horizon + 1), dtype=np.int64)
        np.add.at(reserved, (which[has_date], np.clip(waited_now[has_date], 0, ages - 1), np.minimum(weeks_until(dated, moment)[has_date], horizon)), 1)

    # Within a group, classes are put in an order given by their data, so that what a priority is called decides nothing.
    past = _Past(now, classes, group_of, groups, current, exposure, treated, removed, added, sizes, over, labelled, pick_exposure,
                 held_now, added_held, reserved, booked_in_activity, overdue, too_soon, not_yet, too_soon_booked, marks=[])
    keys = [_digest(*_history_of(past, np.array([c]))) for c in range(len(classes))]
    order = np.array(sorted(range(len(classes)), key=lambda c: (group_of[c], keys[c], c)))
    past.classes = classes.iloc[order].reset_index(drop=True)
    for name in ("current", "reserved", "held_now"):
        if getattr(past, name) is not None:
            setattr(past, name, getattr(past, name)[order])
    for name in ("exposure", "pick_exposure", "treated", "removed", "added", "added_held"):
        if getattr(past, name) is not None:
            setattr(past, name, getattr(past, name)[:, order])
    past.marks = _marks(past)
    return past


def _unlike(events_a, waiting_a, events_b, waiting_b) -> float:
    """How strongly two neighbouring bands disagree about the rate: twice the log of the likelihood ratio, 0 if they agree."""
    waiting = waiting_a + waiting_b
    if waiting_a <= 0 or waiting_b <= 0:
        return 0.0  # a band nobody was in says nothing against its neighbour
    rate = (events_a + events_b) / waiting
    total = 0.0
    for events, on_list in ((events_a, waiting_a), (events_b, waiting_b)):
        if events > 0:
            total += events * np.log(events / (on_list * rate))
    return 2.0 * total


def _bands(events: np.ndarray, waiting: np.ndarray, enough: int) -> np.ndarray:
    """Where to cut weeks waited into bands, each with a rate of its own.

    Every week waited starts as its own band, and the two neighbours that agree best are joined, again and again. A
    band is left alone once it has ``enough`` events. A band with fewer is also left alone if it clearly disagrees with
    both neighbours: weeks in which plenty of people waited and nobody was treated are evidence that nobody is treated
    then, and joining them to the weeks after would spread treatment back onto people who never get it.
    """
    edges = list(range(len(events)))
    counts, on_list = [float(v) for v in events], [float(v) for v in waiting]
    while len(edges) > 1:
        best, where = None, None
        for k in range(len(edges) - 1):
            if counts[k] >= enough and counts[k + 1] >= enough:
                continue
            gap = _unlike(counts[k], on_list[k], counts[k + 1], on_list[k + 1])
            if best is None or gap < best:
                best, where = gap, k
        if best is None or best > _CLEARLY_UNLIKE:
            break
        counts[where] += counts.pop(where + 1)
        on_list[where] += on_list.pop(where + 1)
        edges.pop(where + 1)
    return np.array(edges)


@dataclass
class _Rates:
    """What each run believes about the list: its own reading of the history, from its own resampling of the weeks."""

    pick: np.ndarray  # (runs, classes, weeks waited): how likely to be picked for treatment, relative to others
    leave: np.ndarray  # the same shape: the chance each week of leaving untreated
    bands: list  # for each class, the edges of its bands of weeks waited
    pooled: np.ndarray  # for each class, whether its rates had to be shared with the rest of its group


def _learn(past: _Past, weights: np.ndarray) -> _Rates:
    """Rates by class and band of weeks waited, once for every run, each run counting the weeks its resampling drew.

    Being picked and leaving untreated are banded separately: removals are far fewer, so their bands are wider.
    """
    runs, (history, classes, ages) = len(weights), past.exposure.shape
    pick, leave = np.zeros((runs, classes, ages)), np.zeros((runs, classes, ages))
    bands, pooled = [], np.zeros(classes, dtype=bool)
    for c in range(classes):
        members = np.array([c])
        if (past.treated[:, c] + past.removed[:, c]).sum() < _MIN_OWN:  # too few of its own: it takes its group's rates
            members, pooled[c] = np.flatnonzero(past.group_of == past.group_of[c]), True
        cuts = {}
        for name, rate, counts, at_risk, enough in (("pick", pick, past.treated, past.pick_exposure, _MIN_EXITS), ("leave", leave, past.removed, past.exposure, _MIN_REMOVALS)):
            waiting = weights @ at_risk[:, members].sum(axis=1)
            edges = _bands(counts[:, members].sum(axis=(0, 1)), at_risk[:, members].sum(axis=(0, 1)), enough)
            events = weights @ counts[:, members].sum(axis=1)
            by_band = np.add.reduceat(events, edges, axis=1) / np.maximum(np.add.reduceat(waiting, edges, axis=1), 1)
            rate[:, c] = np.repeat(by_band, np.diff(np.r_[edges, ages]), axis=1)
            cuts[name] = edges
        bands.append(cuts)
    return _Rates(pick, np.clip(leave, 0.0, 1.0), bands, pooled)


@dataclass
class _Future:
    """What one set of simulated futures came to. Every array has runs first, then weeks."""

    waiting: np.ndarray  # (runs, weeks + 1, groups)
    over: np.ndarray  # (runs, weeks + 1, thresholds)
    treated: np.ndarray  # (runs, weeks)
    unused: np.ndarray  # (runs, weeks): treatments there was nobody to give to
    removed: np.ndarray
    added: np.ndarray


def _oldest_first(state: np.ndarray, slots: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Take ``slots`` people from the longest waiters down. ``state`` is (runs, classes, weeks waited).

    People who have waited the same number of weeks are indistinguishable here, so where a week's slots run out
    part-way through such a set, who is taken is a fair draw across the classes: the order the classes happen to be
    listed in decides nothing.
    """
    by_age = state.sum(axis=1)  # (runs, weeks waited)
    older = np.cumsum(by_age[:, ::-1], axis=1)[:, ::-1] - by_age  # how many have waited longer than each age
    from_age = np.clip(slots[:, None] - older, 0, by_age)
    whole = from_age == by_age
    taken = np.where(whole[:, None, :], state, 0)
    runs, part = np.nonzero(~whole & (from_age > 0))  # at most one age in each run is only partly taken
    if len(runs):
        there, left = state[runs, :, part], from_age[runs, part]  # (cases, classes), and how many to take in each case
        others = there.sum(axis=1)
        for c in range(there.shape[1]):  # class by class: how many of those taken fall in this class
            others = others - there[:, c]
            got = rng.hypergeometric(there[:, c], others, left)
            taken[runs, c, part] = got
            left = left - got
    return taken


def _as_now(state: np.ndarray, slots: np.ndarray, pick: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Share ``slots`` treatments out in proportion to how likely each person is to be picked, never taking more than are there."""
    runs = state.shape[0]
    whole = state
    # Only as many weeks waited as anyone has: the draw below uses random numbers differently when there are empty
    # weeks after the last person, and how many of those there are depends on how far ahead the forecast runs.
    top = int(np.flatnonzero(state.any(axis=(0, 1)))[-1]) + 1 if state.any() else 1
    state, pick = state[:, :, :top], pick[:, :, :top]
    taken = np.zeros_like(state)
    left = slots.copy()
    for _ in range(8):  # a draw can ask for more than a cell holds; what it could not have goes round again
        room = state - taken
        weight = (room * pick).reshape(runs, -1)
        total = weight.sum(axis=1)
        going = (left > 0) & (total > 0)
        if not going.any():
            break
        share = np.where(going[:, None], weight / np.where(total > 0, total, 1.0)[:, None], 0.0)
        share[~going, 0] = 1.0
        draw = rng.multinomial(np.where(going, left, 0), share).reshape(state.shape)
        got = np.minimum(draw, room)
        taken += got
        left = left - got.sum(axis=(1, 2))
    # places still unfilled go to whoever is left, longest waiters first: reached only when everyone the history
    # shows being picked has gone, and it keeps the number treated the same whatever the order
    short = left > 0
    if short.any():
        rest = (state - taken)[short]
        taken[short] += _oldest_first(rest, np.minimum(left[short], rest.sum(axis=(1, 2))), rng)
    out = np.zeros_like(whole)
    out[:, :, :top] = taken
    return out


def _allocate(state, slots, order, pick, ranks, rng):
    """Who is treated this week in one group. Returns the same shape as ``state``."""
    slots = np.minimum(slots, state.sum(axis=(1, 2)))
    if order == "as now":
        return _as_now(state, slots, pick, rng)
    if order == "longest first":
        return _oldest_first(state, slots, rng)
    taken, left = np.zeros_like(state), slots.copy()  # priority then longest: the most urgent first, longest waiters within
    for rank in np.unique(ranks):
        level = ranks == rank
        got = _oldest_first(state[:, level], np.minimum(left, state[:, level].sum(axis=(1, 2))), rng)
        taken[:, level] = got
        left = left - got.sum(axis=(1, 2))
    return taken


def _simulate(past: _Past, rates: _Rates, drawn: np.ndarray, scenario: Scenario, order: str, ranks, thresholds, seed: int,
              activity: float = 1.0) -> _Future:
    """Roll the list forward a week at a time, for every run at once.

    ``drawn`` (runs, weeks) says which week of the history each future week takes its additions and its number of
    treatments from, the two together, so that a quiet week is quiet for both. ``activity`` multiplies treatments
    throughout, for the search. The same ``seed`` gives every scenario the same weeks drawn and the same streams of
    random numbers, so that scenarios differ only by what they change.
    """
    runs, weeks = drawn.shape
    groups = len(past.groups)
    state = np.broadcast_to(past.current, (runs, *past.current.shape)).copy()
    held = None if past.held_now is None else np.broadcast_to(past.held_now, (runs, *past.held_now.shape)).copy()  # (runs, classes, weeks waited, weeks until available)
    waiting = np.zeros((runs, weeks + 1, groups), dtype=np.int64)
    over = np.zeros((runs, weeks + 1, len(thresholds)), dtype=np.int64)
    treated, unused, removed, added = (np.zeros((runs, weeks), dtype=np.int64) for _ in range(4))
    by_group = [np.flatnonzero(past.group_of == g) for g in range(groups)]
    done = past.treated.sum(axis=2)  # (history weeks, classes): treatments in each week of the history
    # One stream for each source of chance in each group, so that a scenario cannot shift the draws of anything it does
    # not change: a draw uses more or fewer random numbers as the list it is made from grows or shrinks, and with one
    # stream between them a change in one group moved every group after it. A group's streams are chosen by its data
    # (everything counted about it), never by its name or its place in the order.
    streams = [[np.random.default_rng([seed, 20 + k, *past.marks[g]]) for k in range(6)] for g in range(groups)]
    # for rounding a multiplied number of treatments, the same in every scenario; drawn a week at a time, so that a
    # longer forecast begins with the same numbers as a shorter one
    up = np.stack([streams[g][5].random((weeks, runs)).T for g in range(groups)], axis=2)

    # People with a date are known one by one, so what they add to each count is worked out once, for every run alike.
    booked_waiting, booked_over, booked_treated = np.zeros((weeks + 1, groups), dtype=np.int64), np.zeros((weeks + 1, len(thresholds)), dtype=np.int64), np.zeros((weeks, groups), dtype=np.int64)
    if past.reserved is not None:
        later = past.reserved[:, :, ::-1].cumsum(axis=2)[:, :, ::-1]  # booked for this week of the forecast or a later one
        last = past.reserved.shape[2] - 1
        for edge in range(weeks + 1):
            still = later[:, :, min(edge, last)]  # (classes, weeks waited now): not yet treated at this week's end
            booked_waiting[edge] = [still[cs].sum() for cs in by_group]
            booked_over[edge] = [still[:, max(n - edge, 0):].sum() for n in thresholds]
        for t in range(min(weeks, last)):
            booked_treated[t] = [past.reserved[cs, :, t].sum() for cs in by_group]

    def record(t):
        waiting[:, t] = np.stack([state[:, cs].sum(axis=(1, 2)) for cs in by_group], axis=1) + booked_waiting[t]
        over[:, t] = np.stack([state[:, :, n:].sum(axis=(1, 2)) for n in thresholds], axis=1) + booked_over[t]
        if held is not None:
            waiting[:, t] += np.stack([held[:, cs].sum(axis=(1, 2, 3)) for cs in by_group], axis=1)
            over[:, t] += np.stack([held[:, :, n:].sum(axis=(1, 2, 3)) for n in thresholds], axis=1)

    record(0)
    dates = pd.DatetimeIndex(past.now + WEEK * np.arange(weeks))
    parts = [(part, part.active(dates), None if part.groups is None else np.isin(np.array(past.groups), part.groups)) for part in scenario.parts]
    checked = set()
    for t in range(weeks):
        state[:, :, 1:] = state[:, :, :-1].copy()  # everyone still waiting is a week older
        state[:, :, 0] = 0
        if held is not None:
            held[:, :, 1:] = held[:, :, :-1].copy()
            held[:, :, 0] = 0
            state += held[:, :, :, 0]  # those whose date has come can be treated from this week
            held[:, :, :, :-1] = held[:, :, :, 1:].copy()  # and everyone else is a week nearer theirs
            held[:, :, :, -1] = 0
        arriving = past.added[drawn[:, t]]  # (runs, classes, weeks waited): the additions of the week each run drew
        arriving_held = None if held is None else past.added_held[drawn[:, t]]
        demand, pace, loss, picked_by = np.ones(groups), np.full(groups, float(activity)), np.ones(groups), [order] * groups
        for part, on, where in parts:
            if not on[t]:
                continue
            reach = np.ones(groups, dtype=bool) if where is None else where
            demand[reach] *= part.admissions
            pace[reach] *= part.treatments
            loss[reach] *= part.removals
            if part.order is not None:
                picked_by = [part.order if reach[g] else picked_by[g] for g in range(groups)]
            if part.validation and id(part) not in checked:  # a one-off check of the list, in the first week it holds
                checked.add(id(part))
                for g in np.flatnonzero(reach):  # people with a date are not struck off: they are about to be treated
                    for pool in (state,) if held is None else (state, held):
                        struck = streams[g][4].binomial(pool[:, by_group[g]], part.validation)
                        pool[:, by_group[g]] -= struck
                        removed[:, t] += struck.sum(axis=tuple(range(1, struck.ndim)))
        for g, cs in enumerate(by_group):
            joining, leaving, picking, more = streams[g][:4]
            for pool, new in ((state, arriving[:, cs]),) if held is None else ((state, arriving[:, cs]), (held, arriving_held[:, cs])):
                if demand[g] < 1:
                    new = joining.binomial(new, demand[g])
                elif demand[g] > 1:
                    new = new + more.poisson(new * (demand[g] - 1.0))
                pool[:, cs] += new
                added[:, t] += new.sum(axis=tuple(range(1, new.ndim)))
            chance = np.clip(rates.leave[:, cs] * loss[g], 0.0, 1.0)
            gone = leaving.binomial(state[:, cs], chance)
            state[:, cs] -= gone
            removed[:, t] += gone.sum(axis=(1, 2))
            if held is not None:
                gone = leaving.binomial(held[:, cs], chance[..., None])
                held[:, cs] -= gone
                removed[:, t] += gone.sum(axis=(1, 2, 3))
            if not past.labelled:
                continue
            slots = np.floor(done[drawn[:, t]][:, cs].sum(axis=1) * pace[g] + up[:, t, g]).astype(np.int64)
            treated[:, t] += booked_treated[t, g]  # those with a date this week are treated on it, whatever else happens
            if past.booked_in_activity:
                slots = np.maximum(slots - booked_treated[t, g], 0)  # and each uses one of the week's treatments
            taken = _allocate(state[:, cs], slots, picked_by[g], rates.pick[:, cs], None if ranks is None else ranks[cs], picking)
            state[:, cs] -= taken
            given = taken.sum(axis=(1, 2))
            treated[:, t] += given
            unused[:, t] += slots - given
        record(t + 1)
    return _Future(waiting, over, treated, unused, removed, added)


def _plot(result: Result) -> Chart:
    table = result.table
    seen, ahead = table[table["kind"] == "observed"], table[table["kind"] == "forecast"]
    joined = pd.concat([seen.tail(1), ahead])
    chart = Chart(title="Waiting list: " + result.headline["waiting now"].__format__(",") + " waiting now", ylabel="waiting")
    chart.layers = [
        Layer("band", "forecast range", ahead["time"], lower=ahead["waiting lower"], upper=ahead["waiting upper"], colour=0),
        Layer("line", "waiting", seen["time"], seen["waiting"], colour=None),
        Layer("line", "forecast", joined["time"], joined["waiting"], colour=0),
    ]
    longest = [c for c in table.columns if c.endswith("weeks or more")]
    if longest:
        chart.layers.append(Layer("line", longest[-1], table["time"], table[longest[-1]], colour=1))
    return chart


def _arguments(weeks, history, runs, seed, level, confidence, order, thresholds, target, over, within, by):
    """Check what was asked for, the same way for pathways and for counts."""
    weeks = whole_number(weeks, "weeks", minimum=1)
    history = whole_number(history, "history", minimum=_MIN_HISTORY)
    runs = whole_number(runs, "runs", minimum=20)
    seed = whole_number(seed, "seed", minimum=0)
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if order not in ORDERS:
        raise ValueError(f"order must be one of {list(ORDERS)}, got {order!r}")
    thresholds = sorted({whole_number(n, "each threshold", minimum=1) for n in thresholds})
    if over is not None and within is not None:
        raise ValueError("give over= or within=, not both: a target is for one measure")
    for label, n in (("over", over), ("within", within)):
        if n is not None and whole_number(n, label, minimum=1) not in thresholds:
            thresholds = sorted([*thresholds, n])
    if (target is None) != (by is None):
        raise ValueError("target and by go together: a figure to reach, and the date to reach it by")
    if target is None and (over is not None or within is not None):
        raise ValueError("over= and within= say which measure a target is for, and no target was given")
    if target is not None:
        if isinstance(target, bool) or not isinstance(target, (int, float, np.integer, np.floating)) or not np.isfinite(target) or target < 0:
            raise ValueError(f"target must be a number of 0 or more, got {target!r}")
        if within is not None and not target <= 1:
            raise ValueError(
                f"target={target:g} cannot be met or missed: with within= it is the share who have waited less than {within} weeks, "
                f"between 0 and 1" + (f". For {target:g}%, give target={target / 100:g}" if target <= 100 else "")
            )

    return weeks, history, runs, seed, thresholds


def _answer(past: _Past, *, table, roles, start, end, clock_start, outcome, treated, priority, urgent_first, group, thresholds, weeks, used, order, target, over, within, by, by_week, confidence, scenarios, level, runs, seed, now, labelled, notes, after_extract, booked, available_from, booked_in_activity, counts: dict | None = None) -> Result:
    """Learn the rates, roll the list forward, and say what was found. ``counts`` is given when there were no pathways."""
    exits = (past.treated + past.removed).sum()
    if exits == 0:
        raise ColumnError(f"nobody left the list in the {used} weeks before {now:%Y-%m-%d}, so there are no rates to learn")
    scenarios = check_scenarios(scenarios, "waiting_list_counts" if counts else "waiting_list", _SUPPORTS - ({"order"} if counts else set()), groups=past.groups if group else None)
    for scenario in scenarios:
        if any(isinstance(part.admissions, tuple) for part in scenario.parts):
            raise ValueError(f"scenario {scenario.name!r} gives a range for admissions. waiting_list takes one number: run one scenario for each end")
        if not group and any(part.groups for part in scenario.parts):
            raise ValueError(f"scenario {scenario.name!r} names groups, and no group column was given")
    ranks = None
    needs_ranks = order == "priority then longest" or any(part.order == "priority then longest" for s in scenarios for part in s.parts)
    if needs_ranks:
        if priority is None:
            raise ValueError("the order 'priority then longest' needs a priority column")
        if urgent_first is None:
            raise ValueError(
                "the order 'priority then longest' needs urgent_first=: the priorities in order, most urgent first. Which comes "
                f"first cannot be read from a name. {priority!r} holds: {sorted(past.classes['priority'].unique())}"
            )
        listed = [str(v) for v in urgent_first]
        missing = sorted(set(past.classes["priority"]) - set(listed))
        if missing or len(set(listed)) < len(listed):
            raise ValueError(f"urgent_first must list every priority once. Not in it: {missing}" if missing else "urgent_first names a priority twice")
        ranks = past.classes["priority"].map({v: k for k, v in enumerate(listed)}).to_numpy()
    about_treatment = [s.name for s in scenarios if s.kinds() & {"treatments", "order"}]
    if not labelled and (about_treatment or target is not None or order != "as now"):
        asked = f"scenario {about_treatment[0]!r}" if about_treatment else "a target" if target is not None else f"order={order!r}"
        raise ValueError(
            f"{asked} is about treatments, and the table does not say which exits were treatments. Give outcome= and treated=, "
            "or treated=True if every exit was one"
        )

    # ---- learn, and roll forward ---------------------------------------------------------------
    resample = np.random.default_rng([seed, 1])
    weights = resample.multinomial(used, np.full(used, 1 / used), size=runs).astype(float)  # each run's own reading of the history
    weights[0] = 1.0  # one run reads it exactly as it was
    rates = _learn(past, weights)
    # each run draws its future weeks from its own resampling too, so a run that reads the history as busier also
    # expects a busier future: without this the ranges would leave out not knowing the true level of additions
    # (drawn a week at a time, so that a longer forecast begins with exactly the weeks a shorter one drew)
    drawn = (resample.random((weeks, runs)).T[:, :, None] > (np.cumsum(weights, axis=1) / used)[:, None, :-1]).sum(axis=2)

    def run(scenario=BASELINE, activity=1.0, how=order):
        return _simulate(past, rates, drawn, scenario, how, ranks, thresholds, seed, activity)

    base = run()
    tail = (1 - level) / 2

    def middle(values):
        return np.quantile(values, [0.5, tail, 1 - tail], axis=0)

    total = base.waiting.sum(axis=2)
    size, size_low, size_high = middle(total)
    edges = pd.DatetimeIndex(now + WEEK * np.arange(-used, weeks + 1))
    out = pd.DataFrame({"time": edges, "kind": ["observed"] * (used + 1) + ["forecast"] * weeks,
                        "waiting": np.r_[past.sizes.sum(axis=1), size[1:]],
                        "waiting lower": np.r_[np.full(used + 1, np.nan), size_low[1:]],
                        "waiting upper": np.r_[np.full(used + 1, np.nan), size_high[1:]]})
    for k, n in enumerate(thresholds):
        mid, low, high = middle(base.over[:, :, k])
        out[f"{n} weeks or more"] = np.r_[past.over[:, k], mid[1:]]
        out[f"{n} weeks or more lower"] = np.r_[np.full(used + 1, np.nan), low[1:]]
        out[f"{n} weeks or more upper"] = np.r_[np.full(used + 1, np.nan), high[1:]]

    # ---- what the history shows ------------------------------------------------------------------
    per_week = {"added": past.joined().sum() / used, "treated": past.treated.sum() / used, "removed": past.removed.sum() / used}
    waiting_now = int(past.everyone().sum())
    last = f"{edges[-1]:%Y-%m-%d}"
    headline = {"waiting now": waiting_now}
    for k, n in enumerate(thresholds):
        headline[f"waited {n} weeks or more now"] = int(past.over[-1, k])
    headline[f"added per week (last {used} weeks)"] = round(per_week["added"], 1)
    if labelled:
        headline["treated per week"] = round(per_week["treated"], 1)
        headline["removed untreated per week"] = round(per_week["removed"], 1)
        headline["treatments per week that would hold the list level"] = round(max(0.0, per_week["added"] - per_week["removed"]), 1)
    else:
        headline["left per week"] = round(per_week["removed"], 1)
    headline[f"waiting on {last}"] = int(round(size[-1]))
    headline["waiting range"] = span(size_low[-1], size_high[-1])
    for k, n in enumerate(thresholds):
        mid, low, high = middle(base.over[:, -1, k])
        headline[f"waited {n} weeks or more on {last}"] = int(round(mid))
        headline[f"{n} weeks or more range"] = span(low, high)

    usual = past.treated.sum(axis=2)  # (history weeks, classes)
    usual = np.stack([usual[:, past.group_of == g].sum(axis=1) for g in range(len(past.groups))], axis=1)  # (history weeks, groups)
    tight = []  # weeks in which more are booked than a usual week treats
    if booked:
        with_date = int(past.reserved.sum()) if past.reserved is not None else 0
        headline["waiting now with a date booked"] = with_date
    if available_from:
        headline["waiting now and not yet available"] = past.unavailable_now

    details = {}
    if booked and past.reserved is not None:
        per_group = np.stack([past.reserved[past.group_of == g].sum(axis=(0, 1)) for g in range(len(past.groups))], axis=1)  # (week booked for, groups)
        inside = per_group[:weeks]
        rows = [{"week ending": edges[used + t + 1], "booked": int(inside[t].sum()), "treated in a usual week": round(float(usual.sum(axis=1).mean()), 1),
                 "most treated in a week of the history": int(usual.sum(axis=1).max())} for t in range(weeks) if inside[t].sum()]
        if per_group[weeks:].sum():
            rows.append({"week ending": pd.NaT, "booked": int(per_group[weeks:].sum())})
        details["bookings"] = pd.DataFrame(rows)
        tight = [(edges[used + t + 1], past.groups[g], int(inside[t, g]), int(usual[:, g].max())) for t in range(weeks) for g in range(len(past.groups)) if inside[t, g] > usual[:, g].max()]
    flows = pd.DataFrame({"week ending": edges[1 : used + 1], "added": past.joined().sum(axis=(1, 2)), "treated": past.treated.sum(axis=(1, 2)),
                          "removed": past.removed.sum(axis=(1, 2)), "waiting at the end": past.sizes[1:].sum(axis=1)})
    if not labelled:
        flows = flows.drop(columns="treated").rename(columns={"removed": "left"})
    details["flows"] = flows

    ages = np.arange(past.current.shape[1])
    by_age = past.everyone().sum(axis=0)
    details["approaching thresholds"] = pd.DataFrame({
        "threshold (weeks)": thresholds,
        "already over": [int(by_age[n:].sum()) for n in thresholds],
        "crossing within 4 weeks": [int(by_age[max(n - 4, 0) : n].sum()) for n in thresholds],
        "crossing within 13 weeks": [int(by_age[max(n - 13, 0) : n].sum()) for n in thresholds],
    })

    overall = past.treated.sum() / max(past.pick_exposure.sum(), 1)
    profiles = {}
    present = "on the list and available in a week" if available_from else "on the list in a week"
    for name, happened, at_risk, title in (("pick", past.treated, past.pick_exposure, "treated"), ("leave", past.removed, past.exposure, "removed" if labelled else "left")):
        rows = []
        for c, cuts in enumerate(rates.bands):
            members = np.flatnonzero(past.group_of == past.group_of[c]) if rates.pooled[c] else np.array([c])
            for low_age, top_age in zip(cuts[name], np.r_[cuts[name][1:], len(ages)]):
                on_list = at_risk[:, members, low_age:top_age].sum() / used  # the same people the engine learned the rate from
                if on_list == 0:
                    continue
                events = happened[:, members, low_age:top_age].sum() / used
                row = {"group": past.classes["group"][c], "priority": past.classes["priority"][c],
                       "weeks waited": f"{low_age} to {top_age - 1}" if top_age < len(ages) else f"{low_age} or more",
                       (present if name == "pick" else "on the list in a week"): round(on_list, 1), f"{title} in a week": round(events, 1),
                       f"chance of being {title} in a week" if title != "left" else "chance of leaving in a week": events / on_list}
                if name == "pick":
                    row["against the list as a whole"] = (events / on_list) / overall if overall else np.nan
                row["rates shared with its group"] = bool(rates.pooled[c])
                rows.append(row)
        profile = pd.DataFrame(rows)
        for column, used_column in (("group", group), ("priority", priority)):
            if not used_column:
                profile = profile.drop(columns=column, errors="ignore")  # nothing to drop when nobody was ever at risk
        if not rates.pooled.any():
            profile = profile.drop(columns="rates shared with its group", errors="ignore")
        profiles[name] = profile
    if counts:
        pass  # counts cannot show who was treated at each length of wait
    elif labelled:
        details["treatment order"] = profiles["pick"]
        details["removals"] = profiles["leave"]
    else:
        details["leaving the list"] = profiles["leave"]

    if group:
        end_by_group = np.quantile(base.waiting[:, -1], [0.5, tail, 1 - tail], axis=0)
        details["by group"] = pd.DataFrame({
            "group": past.groups, "waiting now": past.sizes[-1],
            "added per week": [past.joined()[:, past.group_of == g].sum() / used for g in range(len(past.groups))],
            **({"treated per week": [past.treated[:, past.group_of == g].sum() / used for g in range(len(past.groups))]} if labelled else {}),
            f"waiting on {last}": np.round(end_by_group[0]).astype(int), "lower": end_by_group[1], "upper": end_by_group[2],
        })

    # ---- scenarios, each on the same futures as the present course -----------------------------------
    if scenarios:
        rows = [{"scenario": "baseline", f"waiting on {last}": int(round(size[-1])), "range": span(size_low[-1], size_high[-1]),
                 **{f"{n} weeks or more": int(round(np.median(base.over[:, -1, k]))) for k, n in enumerate(thresholds)},
                 **({"treated per week": round(float(base.treated.mean()), 1)} if labelled else {})}]
        for scenario in scenarios:
            future = run(scenario)
            ends = future.waiting.sum(axis=2)[:, -1]
            change = np.quantile(ends - total[:, -1], [0.5, tail, 1 - tail])
            row = {"scenario": scenario.name, f"waiting on {last}": int(round(np.median(ends))), "range": span(*np.quantile(ends, [tail, 1 - tail])),
                   "change in waiting": int(round(change[0])), "change range": span(change[1], change[2])}
            for k, n in enumerate(thresholds):
                shift = np.quantile(future.over[:, -1, k] - base.over[:, -1, k], [0.5, tail, 1 - tail])
                row[f"{n} weeks or more"] = int(round(np.median(future.over[:, -1, k])))
                row[f"change in {n} weeks or more"] = int(round(shift[0]))
                row[f"{n} weeks or more change range"] = span(shift[1], shift[2])
            if labelled:
                row["treated per week"] = round(float(future.treated.mean()), 1)
                row["treatments with nobody to give them to, per week"] = round(float(future.unused.mean()), 1)
            rows.append(row)
        details["scenarios"] = pd.DataFrame(rows)
        details["scenario definitions"] = describe(scenarios)

    # ---- the activity that would meet a target ---------------------------------------------------------
    checks = []
    if target is not None:
        k = thresholds.index(over if over is not None else within) if (over is not None or within is not None) else None

        def met(future) -> np.ndarray:
            waiting_then = future.waiting.sum(axis=2)[:, by_week]
            if over is not None:
                return future.over[:, by_week, k] <= target
            if within is not None:
                # counted in whole people: 93 of 100 is 93%, where 1 - 7 / 100 falls a hair short of 0.93
                return (waiting_then - future.over[:, by_week, k]) >= target * waiting_then - 1e-9 * np.maximum(waiting_then, 1)
            return waiting_then <= target

        measure = (f"waited {over} weeks or more" if over is not None else f"share waiting less than {within} weeks" if within is not None else "waiting")
        headline["target"] = f"{measure}: {'at least' if within is not None else 'at most'} {target:g} by {edges[used + by_week]:%Y-%m-%d}"
        chance_now = float(met(base).mean())
        tried = {1.0: chance_now}
        if chance_now >= confidence:  # already likely: step down until it is not
            for multiplier in reversed(_FEWER):
                tried[multiplier] = float(met(run(activity=multiplier)).mean())
                if tried[multiplier] < confidence:
                    break
        else:  # step up, and two steps past the first that is enough, to see that more goes on helping
            past_enough = 0
            for multiplier in _MULTIPLIERS[1:]:
                tried[multiplier] = float(met(run(activity=multiplier)).mean())
                past_enough += tried[multiplier] >= confidence or past_enough > 0
                if past_enough == 3:
                    break
        ladder = sorted(tried)
        enough = [m for m in ladder if tried[m] >= confidence]
        needed = None
        if enough:
            high = enough[0]
            below = [m for m in ladder if m < high]
            low = below[-1] if below else None
            for _ in range(4 if low is not None else 0):  # close in between the last that fell short and the first that did not
                half = (low + high) / 2
                tried[half] = float(met(run(activity=half)).mean())
                low, high = (low, half) if tried[half] >= confidence else (half, high)
            needed = high
        ladder = sorted(tried)
        # Those with a date before the target date are treated whatever the search tries. What it varies is the rest.
        dated_by_week = None
        if past.reserved is not None and past.reserved[:, :, :by_week].sum():
            dated_by_week = np.stack([past.reserved[past.group_of == g, :, :by_week].sum(axis=(0, 1)) for g in range(len(past.groups))], axis=1)  # (weeks to the date, groups)
        booked_per_week = 0.0 if dated_by_week is None else float(dated_by_week.sum() / by_week)

        def unbooked(multiplier: float) -> float:
            """Treatments a week, up to the target date, for people with no date, at this multiple of the history's activity."""
            if dated_by_week is None or not past.booked_in_activity:
                return float(per_week["treated"] * multiplier)
            spare = np.maximum(usual[:, None, :] * multiplier - dated_by_week[None, :, :], 0.0)  # (history weeks, weeks to the date, groups)
            return float(spare.sum(axis=2).mean())

        details["activity needed"] = pd.DataFrame({
            "treatments per week": [booked_per_week + unbooked(m) for m in ladder],  # every digit: two levels can differ in the second decimal
            **({"already booked per week": booked_per_week, "unbooked treatments per week": [unbooked(m) for m in ladder]} if dated_by_week is not None else {}),
            "against now": ladder,
            "chance of meeting the target": [tried[m] for m in ladder],
        })
        # a fall from one level to the next counts only beyond what a finite number of futures would show by chance
        def slack(a, b):
            return 0.05 + 2 * np.sqrt((tried[a] * (1 - tried[a]) + tried[b] * (1 - tried[b])) / runs)

        falls = max((tried[a] - tried[b] for a, b in zip(ladder, ladder[1:]) if tried[a] - tried[b] > slack(a, b)), default=0.0)
        helps = falls == 0
        headline["chance of meeting the target as now"] = round(chance_now, 2)
        if needed is not None and helps:
            future = run(activity=needed)
            lately = slice(max(by_week - 4, 0), by_week)
            # not rounded: the chance beside it is the chance at exactly this many, and printing rounds for the eye
            total = booked_per_week + unbooked(needed)
            headline["treatments per week needed"] = total
            if dated_by_week is not None:
                headline["already booked per week"] = booked_per_week
                headline["unbooked treatments per week needed"] = unbooked(needed)
            headline["more than now" if total >= per_week["treated"] else "fewer than now"] = float(abs(total - per_week["treated"]))
            headline["chance with that many"] = round(tried[needed], 2)
            headline["net additions per week approaching the target date"] = round(float((future.added[:, lately] - future.removed[:, lately]).mean()), 1)
        elif helps:
            headline["treatments per week needed"] = (
                f"not reached with up to {max(ladder):g} times as many: the best chance was {max(tried.values()):.0%}"
            )
        else:
            headline["treatments per week needed"] = "not given: more treatments do not steadily improve this measure"
        checks.append(Check(
            "more treatments bring the target nearer",
            helps,
            "the chance of meeting the target rises, or holds, at every step up in activity" if helps else
            f"the chance of meeting the target falls by {falls:.0%} at one step up in activity. With the present order of "
            "treatment, more activity goes to people who are not the ones the measure counts, and a share can get worse "
            "as the list shrinks. Try order='longest first', or a target on the number waiting",
        ))
        checks.append(Check(
            "the target can be reached",
            needed is not None or not helps,
            "an amount of activity that meets it was found" if needed is not None else
            f"no amount up to {max(ladder):g} times present activity met the target with a chance of {confidence:.0%}: additions, "
            "removals and the order of treatment set a limit that more activity alone does not pass",
        ))

    # ---- what was assumed, and what was checked --------------------------------------------------------
    assumptions = [
        f"The list is taken as it stood on {now:%Y-%m-%d}: {waiting_now:,} waiting. Rates are learned from the {used} weeks before, "
        "counted back from that date in sevens.",
        ("Time waited is as given in " + repr(counts["weeks_waited"]) + ", in whole weeks. " if counts else
         "Time waited is counted in whole weeks from " + (f"{clock_start!r}" if clock_start else f"{start!r}") + ". ")
        + ", ".join(f"'{n} weeks or more' is everyone who has waited {n} whole weeks or longer" for n in thresholds)
        + ", counted at the end of each week.",
        "Each week of the forecast takes its additions" + (" and its number of treatments" if labelled else "") + " from one week of the "
        "history, drawn at random and the two together. The forecast is therefore the recent level carried on: it has no "
        "season and no trend, and nothing planned but not yet begun is in it.",
    ]
    if counts:
        assumptions += [
            "Treatment is longest first. Counts cannot show the order patients are really treated in, and any other order "
            "leaves more long waits than this one: the forecast of long waits is the fewest this activity could leave, not "
            "what to expect. With one row per pathway, waiting_list learns the order really used.",
            "Everyone joins with no time on the clock. Where people join part-way through a wait, as from another list, long "
            "waits are understated again.",
            "Leaving untreated is the same chance each week for everyone waiting, whatever their wait: removals in the history "
            "as a share of those then on the list." if counts["removals"] else
            "No removals were given, so nobody leaves untreated: every exit is a treatment.",
            "The list at the end of each week of the history is worked back from the snapshot and the weekly counts. How "
            "many had waited each length of time then is not known, and is left empty.",
        ]
        if per_week["added"] < per_week["removed"]:
            assumptions.append(
                f"More left untreated ({per_week['removed']:.1f} a week) than joined ({per_week['added']:.1f}), so at recent rates the "
                "list shrinks with no treatments at all. The treatments that would hold it level are given as 0."
            )
    elif labelled:
        assumptions += [
            "How many are treated in a week and who is picked are kept apart. Who is picked follows how likely someone was to be "
            "treated at each length of wait in the history, as a share of those then waiting"
            + (", for each priority separately" if priority else "") + ". Changing who is picked never changes how many are treated.",
            "Leaving untreated is a chance each week that depends on how long someone has waited, learned the same way. Nobody "
            "leaves twice: those removed in a week are not in that week's draw for treatment.",
        ]
        if per_week["added"] < per_week["removed"]:
            assumptions.append(
                f"More left untreated ({per_week['removed']:.1f} a week) than joined ({per_week['added']:.1f}), so at recent rates the "
                "list shrinks with no treatments at all. The treatments that would hold it level are given as 0."
            )
        if order != "as now":
            assumptions.append(f"Treatment is in the order {order!r} throughout, not the order the history shows.")
        if booked:
            assumptions.append(
                f"Someone waiting with a date in {booked!r} that is still to come is treated in the week it falls in. They are not in "
                "the draw for anyone else's treatment, they are not removed, and no scenario moves them. "
                + ("Each uses one of that week's treatments, so the week treats as many as the history shows and not more. "
                   "Where a week has more booked than that, all the booked are still treated. " if booked_in_activity else
                   "They are treated on top of the week's treatments (booked_in_activity=False), so a week with bookings treats more than the history shows. ")
                + "Dates in the history are not used: who was treated when is already in it. New bookings are not forecast: the weekly draw stands for them."
            )
    else:
        assumptions.append(
            f"The table does not say how pathways ended, so every exit is simply an exit, with a chance each week that depends "
            "on how long someone has waited. Nothing here speaks of treatments. Give outcome= and treated= to forecast them."
        )
    assumptions += [] if counts else [
        "A pathway joins with whatever time is already on its clock: the mix of new arrivals, by time already waited"
        + (" and priority" if priority else "") + ", is that of the week drawn.",
    ]
    assumptions += [
        f"The ranges come from {runs} simulated futures. Each also reads the history from its own resampling of the {used} weeks, "
        "so they allow for the rates being known only roughly as well as for chance.",
    ]
    if available_from:
        assumptions.append(
            f"Someone with a date in {available_from!r} cannot be treated before the week it falls in. Until then they wait, are counted, "
            "and can leave untreated like anyone else. The chance of treatment at each length of wait is learned only from those "
            "who could have been treated, and new arrivals are held back for as long as those of the week drawn were."
        )
    if group:
        assumptions.append(f"Each value of {group!r} keeps its own treatments. None are lent to another, even where one has places spare.")
    if target is not None:
        assumptions.append(
            f"The search multiplies treatments in every week" + (f" and every {group!r}" if group else "") + " by the same amount, "
            f"keeps the order of treatment as {order!r}, and looks for the least that meets the target in {confidence:.0%} of futures. "
            "The least tried is no treatments at all"
            + (" beyond those already booked: someone with a date before the target date is treated whatever is tried, so the treatments "
               "needed are those already booked, averaged over the weeks to that date, and the rest. " if booked and past.reserved is not None and past.reserved[:, :, :by_week].sum() else ". ")
            + f"The target is judged at the end of the first week to finish on or after {as_moment(by, 'by'):%Y-%m-%d}: {edges[used + by_week]:%Y-%m-%d}."
        )
    if "net additions per week approaching the target date" in headline:
        assumptions.append(
            "Net additions approaching the target date are additions less untreated removals over the last four simulated weeks "
            "before it (fewer if the date is nearer), at the activity found. They are not the activity that would keep the "
            "target met afterwards: that was not tested, and for a target on long waits it depends on who is treated."
        )
    if rates.pooled.any() and (priority or group):
        few = past.classes[rates.pooled]
        assumptions.append(
            "Too few exits to give these their own rates, so each takes the rates of its whole group: "
            + ", ".join(sorted({" / ".join(str(v) for v, used_column in ((r.group, group), (r.priority, priority)) if used_column) for r in few.itertuples()}))
            + "."
        )
    if after_extract:
        assumptions.append(f"{after_extract} pathways joined on or after {now:%Y-%m-%d} and were left out.")
    assumptions += notes

    halves = used // 2
    def drift(series):
        early, late = series[:halves].mean(), series[-halves:].mean()
        spread = series.std(ddof=1) / np.sqrt(halves) * np.sqrt(2) if len(series) > 2 else 0.0
        return early, late, abs(late - early) > max(0.2 * max(early, late, 1e-9), 3 * spread)

    steady = []
    for label, series in (("additions", flows["added"].to_numpy(float)), ("treatments" if labelled else "exits", flows["treated" if labelled else "left"].to_numpy(float))):
        early, late, moved = drift(series)
        if moved:
            steady.append(f"{label} averaged {early:.1f} a week in the first half of the history and {late:.1f} in the second")
    longest_exit = int(np.flatnonzero((past.treated + past.removed).sum(axis=(0, 1)))[-1])  # the longest anyone who left had waited
    stale = int(past.everyone().sum(axis=0)[3 * max(longest_exit, 1):].sum())  # an empty slice, and so nobody, if no one has waited that long
    checks = [
        Check(
            "enough history to learn the rates from",
            used >= 13,
            f"{used} weeks, with {int(exits):,} exits" + ("" if used >= 13 else ": under a quarter of a year, so one unusual month is a large part of what was learned"),
        ),
        Check(
            "the weeks learned from were steady",
            not steady,
            "additions and " + ("treatments" if labelled else "exits") + " were at much the same level throughout" if not steady else
            "; ".join(steady) + ". The forecast carries on the average of the two, which is neither. Shorten history= to learn from the recent level alone",
        ),
        *(counts["checks"] if counts else [Check(
            "nobody waiting has been on the list far longer than anyone who left",
            stale == 0,
            "none" if stale == 0 else
            f"{stale} people waiting have waited more than three times as long as anyone who left in the history. They are "
            "probably pathways whose end was never recorded, and each is counted as waiting, and as a long wait, throughout",
        )]),
        *checks,
    ]
    if labelled and float(base.unused.mean()) > 0.02 * max(per_week["treated"], 1):
        checks.append(Check(
            "treatments are not left with nobody to give them to", False,
            f"{base.unused.mean():.1f} treatments a week, on average, had no one left to take them: the list empties in some "
            "futures. The forecast of treatments is then lower than the history's, and the list cannot go below nothing",
        ))
    if booked:
        checks.append(Check(
            "no booked date has already passed", past.overdue == 0,
            "none" if past.overdue == 0 else
            f"{past.overdue} people still waiting have a date in {booked!r} before {now:%Y-%m-%d}. Either they were treated and the end "
            "was not recorded, or the date was missed. They are treated here as waiting with no date",
        ))
        if available_from:
            checks.append(Check(
                "nobody is booked before the date they are available from", past.booked_too_soon == 0,
                "none" if past.booked_too_soon == 0 else
                f"{past.booked_too_soon} people waiting have a date in {booked!r} that is before their date in {available_from!r}. The two "
                "cannot both be right. The booking is kept: they are treated on the booked date",
            ))
        checks.append(Check(
            "no week has more booked than the history ever treated in a week", not tight,
            "none" if not tight else
            "; ".join(f"week ending {when:%Y-%m-%d}" + (f", {name}" if group else "") + f": {count} booked, {most} the most treated in a week" for when, name, count, most in tight[:4])
            + (f"; and {len(tight) - 4} more" if len(tight) > 4 else "")
            + ". All the booked are treated in the forecast, which is more than the history says that week can do",
        ))
    if available_from:
        checks.append(Check(
            "nobody was treated before the date they were available from", past.treated_unavailable == 0,
            "none" if past.treated_unavailable == 0 else
            f"{past.treated_unavailable} people in the history were treated in a week before the one their date in {available_from!r} falls in. "
            "The column may not mean what the forecast takes it to mean: check it before relying on the order of treatment",
        ))
    copied = None if counts else copied_rows_check(table, len(set(roles.values())))
    if copied:
        checks.append(copied)

    if counts:
        settings = record_settings(
            "waiting_list_counts", table, {"when": counts["when"], "additions": counts["additions"], "treatments": counts["treatments"], "removals": counts["removals"]},
            snapshot_rows=counts["snapshot_rows"], weeks_waited=counts["weeks_waited"], waiting=counts["waiting"],
            thresholds=thresholds, weeks=weeks, history=used, order=order, target=target, over=over, within=within, by=by,
            confidence=confidence, scenarios=[s.name for s in scenarios], level=level, runs=runs, seed=seed, period_end=now,
        )
        return Result("waiting_list_counts", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
    settings = record_settings(
        "waiting_list", table, {"start": start, "end": end, "clock_start": clock_start, "outcome": outcome, "priority": priority, "group": group,
                                "booked": booked, "available_from": available_from},
        treated=None if treated is None else str(treated), urgent_first=None if urgent_first is None else list(urgent_first),
        thresholds=thresholds, weeks=weeks, history=used, order=order, target=target, over=over, within=within, by=by,
        confidence=confidence, scenarios=[s.name for s in scenarios], level=level, runs=runs, seed=seed, period_end=now, booked_in_activity=bool(booked_in_activity),
    )
    return Result("waiting_list", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)


def waiting_list(
    table: pd.DataFrame,
    start: str,
    end: str,
    clock_start: str | None = None,
    outcome: str | None = None,
    treated: object = None,
    priority: str | None = None,
    urgent_first: Iterable | None = None,
    group: str | None = None,
    thresholds: Iterable[int] = (18, 52),
    weeks: int = 52,
    history: int = 26,
    order: str = "as now",
    target: float | None = None,
    over: int | None = None,
    within: int | None = None,
    by: str | pd.Timestamp | None = None,
    confidence: float = 0.8,
    scenarios: Iterable[Scenario] = (),
    level: float = 0.9,
    runs: int = 200,
    seed: int = 0,
    period_end: str | pd.Timestamp | None = None,
    booked: str | None = None,
    available_from: str | None = None,
    booked_in_activity: bool = True,
) -> Result:
    """Forecast a waiting list, the long waits on it, and the activity that would bring it to a target.

    Parameters
    ----------
    table
        One row per pathway on this list, past and present: everyone waiting
        now, and everyone who left during the history.
    start
        Name of the column holding when each pathway joined this list.
    end
        Name of the column holding when it left. Empty means still waiting.
    clock_start
        Name of the column holding when the wait began, if that was before
        the pathway joined this list: a patient listed for surgery has
        already waited for a first appointment. Time waited is counted from
        here; joining the list is counted from ``start``. Defaults to
        ``start``.
    outcome
        Name of the column saying how each pathway ended.
    treated
        The value, or list of values, of ``outcome`` that mean the patient
        was treated. Every other ending is a removal without treatment. With
        no ``outcome`` column, pass ``treated=True`` to say that every exit
        was a treatment. Left out, exits are counted but not interpreted,
        and nothing that depends on treatments can be asked.
    priority
        Name of the column holding clinical priority. Each priority gets its
        own rates where it has enough history.
    urgent_first
        The priorities in order, most urgent first. Needed only for the
        order ``"priority then longest"``: which priority comes first cannot
        be read from its name.
    group
        Name of a column to split the list by: specialty, site. Each group
        keeps its own treatments; none are lent to another.
    thresholds
        Lengths of wait to count, in weeks: 52 counts everyone who has waited
        52 whole weeks or more at the end of each week.
    weeks
        How many weeks ahead to forecast.
    history
        How many of the most recent weeks to learn from.
    order
        Who is treated first: ``"as now"`` (the order the history shows),
        ``"longest first"`` or ``"priority then longest"``.
    target
        A figure to reach by the date in ``by``. With ``over=52`` it is the
        number who may have waited 52 weeks or more (0 for none). With
        ``within=18`` it is the share who must have waited less than 18
        weeks (0.92 for 92%). With neither, it is the size of the list.
    over, within
        Which measure ``target`` is for: see ``target``.
    by
        The date to reach the target by.
    confidence
        How sure to be of meeting the target: 0.8 finds the activity that
        meets it in 8 simulated futures out of 10.
    scenarios
        ``Scenario`` objects: ``treatments=1.1`` for a tenth more activity,
        ``admissions=1.05`` for more additions, ``removals=``,
        ``validation=`` for a one-off check of the list, ``order=``, with
        ``starts``, ``ends`` and ``groups`` to say when and where.
    level
        Width of the ranges: 0.9 for a range that should hold what happens
        nine times in ten.
    runs
        How many futures to simulate. Each also re-reads the history from a
        resampling of its weeks, so the ranges allow for not knowing the
        rates exactly.
    seed
        Same seed, same answer.
    period_end
        The date of the extract. Defaults to the day after the last date in
        the table.
    booked
        Name of the column holding the date a pathway is booked to be
        treated, empty if it has none. Someone waiting with a date still to
        come is treated in the week it falls in, is not in the draw for
        anyone else's treatment, and is not removed.
    available_from
        Name of the column holding the date before which a pathway cannot be
        treated, empty if it can be at any time. Until the week that date
        falls in, the pathway waits and can leave untreated, but is not in
        the draw for treatment.
    booked_in_activity
        Whether a booked treatment uses one of its week's treatments, which
        is the default: the week's activity is what the history shows, and
        the bookings are part of it. ``False`` treats the booked patients on
        top of it.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per week: the list and the long waits as
        they were, then the forecast with ranges.
        ``.details["treatment order"]`` shows how likely someone is to be
        treated at each length of wait; ``.details["approaching thresholds"]``
        who is about to cross each threshold; ``.details["activity needed"]``
        the chance of meeting the target at each level of activity.

    Examples
    --------
    >>> import hospitools as ht
    >>> made = ht.synthetic.make_waiting_list(seed=1, weeks=60, scale=0.2)
    >>> result = ht.waiting_list(made.pathways, start="joined", clock_start="clock_start", end="ended",
    ...                          outcome="outcome", treated="treated", weeks=26, runs=50, period_end=made.end)
    >>> approaching = result.details["approaching thresholds"]
    """
    weeks, history, runs, seed, thresholds = _arguments(weeks, history, runs, seed, level, confidence, order, thresholds, target, over, within, by)

    # ---- the table ---------------------------------------------------------------------------
    if outcome is None and treated is not None and treated is not True:
        raise ValueError("treated= names values of the outcome column, and no outcome column was given. Pass treated=True to say every exit was a treatment")
    if outcome is not None and (treated is None or treated is True):
        raise ValueError(f"say which values of {outcome!r} mean the patient was treated: treated='...' or a list of them")
    if treated is None and booked is not None:
        raise ValueError("booked= is about treatments, and the table does not say which exits were treatments. Give outcome= and treated=, or treated=True if every exit was one")
    if not isinstance(booked_in_activity, (bool, np.bool_)):
        raise ValueError(f"booked_in_activity must be True or False, got {booked_in_activity!r}")
    given = (("clock", clock_start), ("outcome", outcome), ("priority", priority), ("group", group), ("booked", booked), ("available", available_from))
    roles = {"start": start, "end": end} | {role: column for role, column in given if column}
    data = resolve_columns(table, list(roles), roles, datetimes=["start", "end"] + [role for role in ("clock", "booked", "available") if role in roles])
    notes = list(data.attrs.get("notes", []))
    if data.empty:
        raise ColumnError("the table has no rows")
    if data["start"].isna().any():
        raise ColumnError(f"{start!r} is missing on {int(data['start'].isna().sum())} rows. Every pathway needs the date it joined the list")
    if (data["end"] < data["start"]).any():
        raise ColumnError(f"{end!r} is before {start!r} on {int((data['end'] < data['start']).sum())} rows")
    if clock_start:
        data["clock"] = data["clock"].fillna(data["start"])
        if (data["clock"] > data["start"]).any():
            raise ColumnError(
                f"{clock_start!r} is after {start!r} on {int((data['clock'] > data['start']).sum())} rows. The wait begins on or before "
                "the day the pathway joins the list"
            )
    else:
        data["clock"] = data["start"]
    for role, column in (("priority", priority), ("group", group)):
        if column:
            data[role], _ = label_groups(data[role])
        else:
            data[role] = "all"
    if group:
        refuse_group_called_all(data["group"].unique(), group)
    latest = max(data["start"].max(), data["end"].max()) if data["end"].notna().any() else data["start"].max()
    now = as_moment(period_end, "period_end").normalize() if period_end is not None else latest.normalize() + pd.Timedelta(days=1)
    after_extract = int((data["start"] >= now).sum())
    data = data[data["start"] < now].copy()
    if data.empty:
        raise ColumnError(f"no pathway joined before period_end ({now:%Y-%m-%d})")
    later = data["end"] >= now  # what happened after the extract was taken is not known to it: neither that it ended nor how
    data.loc[later, "end"] = pd.NaT
    if outcome:
        data.loc[later, "outcome"] = None
    if not data["end"].isna().any():
        raise ColumnError(f"nobody is waiting on {now:%Y-%m-%d}: every pathway has an end. There is no list to forecast")
    labelled = treated is not None
    if outcome:
        wanted = [treated] if pd.api.types.is_scalar(treated) else list(treated)
        seen_values = set(data.loc[data["end"].notna(), "outcome"].dropna().unique())
        unknown_end = data["end"].notna() & data["outcome"].isna()
        if unknown_end.any():
            raise ColumnError(f"{int(unknown_end.sum())} pathways have ended with nothing in {outcome!r} to say how. Fill them in, or leave outcome out")
        absent = [v for v in wanted if v not in seen_values]
        if absent and seen_values:
            raise ColumnError(f"treated={treated!r} names values that are not in {outcome!r}: {absent}. It holds: {sorted(map(str, seen_values))}")
        data["treated"] = data["outcome"].isin(wanted)
    else:
        data["treated"] = True

    reaches_back = int((now - min(data["start"].min(), data["end"].min())) // WEEK)
    if reaches_back < _MIN_HISTORY:
        raise ColumnError(f"the table reaches back {reaches_back} weeks from {now:%Y-%m-%d}; at least {_MIN_HISTORY} are needed to learn rates from")
    used = min(history, reaches_back)

    by_week = None
    if by is not None:
        deadline = as_moment(by, "by")
        by_week = int(-((now - deadline) // WEEK))  # the first week's end on or after the date
        if by_week < 1:
            raise ColumnError(f"by={deadline:%Y-%m-%d} is not after the extract ({now:%Y-%m-%d}): there is nothing to forecast")
        weeks = max(weeks, by_week)

    past = _lay_out(data, now, used, thresholds, weeks, labelled, bool(booked_in_activity))
    return _answer(past, table=table, roles=roles, start=start, end=end, clock_start=clock_start, outcome=outcome, treated=treated, priority=priority, urgent_first=urgent_first, group=group, thresholds=thresholds, weeks=weeks, used=used, order=order, target=target, over=over, within=within, by=by, by_week=by_week, confidence=confidence, scenarios=scenarios, level=level, runs=runs, seed=seed, now=now, labelled=labelled, notes=notes, after_extract=after_extract, booked=booked, available_from=available_from, booked_in_activity=booked_in_activity)


def _whole_counts(values: pd.Series, name: str) -> np.ndarray:
    """A column of counts as whole numbers, or a refusal that says what is wrong with it."""
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.isna().any():
        raise ColumnError(f"{name!r} must be a count on every row; {int(numbers.isna().sum())} rows have none, or something that is not a number")
    if (numbers < 0).any() or (numbers != numbers.round()).any() or not np.isfinite(numbers).all():
        raise ColumnError(f"{name!r} must hold whole numbers of 0 or more: it counts people")
    return numbers.to_numpy(dtype=np.int64)


def waiting_list_counts(
    table: pd.DataFrame,
    when: str,
    additions: str,
    treatments: str,
    snapshot: pd.DataFrame,
    weeks_waited: str,
    waiting: str,
    removals: str | None = None,
    thresholds: Iterable[int] = (18, 52),
    weeks: int = 52,
    target: float | None = None,
    over: int | None = None,
    within: int | None = None,
    by: str | pd.Timestamp | None = None,
    confidence: float = 0.8,
    scenarios: Iterable[Scenario] = (),
    level: float = 0.9,
    runs: int = 200,
    seed: int = 0,
    period_end: str | pd.Timestamp | None = None,
) -> Result:
    """Forecast a waiting list from weekly counts and one snapshot of the list, where there is no row per pathway.

    Counts say how many joined and how many were treated. They cannot say
    who was treated, so treatment is taken to be longest first, which leaves
    the fewest long waits any order could: read the forecast of long waits
    as a floor. With one row per pathway, use ``waiting_list``, which learns
    the order really used.

    Parameters
    ----------
    table
        One row per week of the history, at least eight, with no week
        missing.
    when
        Name of the column holding the first day of each week.
    additions
        Name of the column holding how many joined the list in the week.
    treatments
        Name of the column holding how many were treated in the week.
    snapshot
        A second table: the list as it stands at the end of the last week,
        one row for each length of wait.
    weeks_waited
        Name of the column in ``snapshot`` holding whole weeks waited.
    waiting
        Name of the column in ``snapshot`` holding how many have waited
        that long.
    removals
        Name of the column in ``table`` holding how many left untreated in
        the week. Left out, nobody does.
    thresholds, weeks, target, over, within, by, confidence, level, runs, seed
        As in ``waiting_list``.
    scenarios
        As in ``waiting_list``, except that ``order`` cannot be changed and
        there are no groups: run one list at a time.
    period_end
        The date of the snapshot. Defaults to seven days after the last
        ``when``.

    Returns
    -------
    Result
        As ``waiting_list`` gives, without the details that need pathways.
        The long waits of past weeks are not known and are left empty.

    Examples
    --------
    >>> import pandas as pd
    >>> import hospitools as ht
    >>> weekly = pd.DataFrame({"week": pd.date_range("2026-01-05", periods=12, freq="7D"), "joined": 40, "treated": 38})
    >>> now = pd.DataFrame({"weeks": range(30), "people": [40] * 10 + [20] * 20})
    >>> result = ht.waiting_list_counts(weekly, when="week", additions="joined", treatments="treated",
    ...                                 snapshot=now, weeks_waited="weeks", waiting="people", weeks=12, runs=50)
    >>> result.headline["waiting now"]
    800
    """
    weeks, _, runs, seed, thresholds = _arguments(weeks, _MIN_HISTORY, runs, seed, level, confidence, "longest first", thresholds, target, over, within, by)
    roles = {"when": when, "additions": additions, "treatments": treatments} | ({"removals": removals} if removals else {})
    data = resolve_columns(table, list(roles), roles, datetimes=["when"])
    if not isinstance(snapshot, pd.DataFrame):
        raise ColumnError("snapshot must be a table: one row for each length of wait, with how many have waited that long")
    listed = resolve_columns(snapshot, ["weeks_waited", "waiting"], {"weeks_waited": weeks_waited, "waiting": waiting})
    if data.empty or listed.empty:
        raise ColumnError("the table has no rows" if data.empty else "the snapshot has no rows")
    if data["when"].isna().any():
        raise ColumnError(f"{when!r} is missing on {int(data['when'].isna().sum())} rows. Every row needs the first day of its week")
    data = data.sort_values("when", kind="stable").reset_index(drop=True)
    gaps = data["when"].diff().dropna()
    if (gaps != WEEK).any():
        odd = data["when"][1:][(gaps != WEEK).to_numpy()].iloc[0]
        raise ColumnError(
            f"the rows of the table must be one week apart, with none missing and none twice: the row for {odd:%Y-%m-%d} is "
            f"{gaps[gaps != WEEK].iloc[0].days} days after the one before"
        )
    used = len(data)
    if used < _MIN_HISTORY:
        raise ColumnError(f"the table has {used} weeks; at least {_MIN_HISTORY} are needed to learn rates from")
    joined, done = _whole_counts(data["additions"], additions), _whole_counts(data["treatments"], treatments)
    left = _whole_counts(data["removals"], removals) if removals else np.zeros(used, dtype=np.int64)
    ages_given, people = _whole_counts(listed["weeks_waited"], weeks_waited), _whole_counts(listed["waiting"], waiting)
    if people.sum() == 0:
        raise ColumnError("nobody is waiting in the snapshot. There is no list to forecast")

    last_week = data["when"].iloc[-1].normalize()
    now = as_moment(period_end, "period_end").normalize() if period_end is not None else last_week + WEEK
    if not last_week < now <= last_week + WEEK:
        raise ColumnError(
            f"period_end ({now:%Y-%m-%d}) must be the end of the last week in the table, which starts on {last_week:%Y-%m-%d}: "
            "the snapshot has to be of the list as those counts left it"
        )
    by_week = None
    if by is not None:
        deadline = as_moment(by, "by")
        by_week = int(-((now - deadline) // WEEK))
        if by_week < 1:
            raise ColumnError(f"by={deadline:%Y-%m-%d} is not after the snapshot ({now:%Y-%m-%d}): there is nothing to forecast")
        weeks = max(weeks, by_week)

    ages = int(ages_given.max()) + weeks + 2
    current = np.zeros((1, ages), dtype=np.int64)
    np.add.at(current[0], ages_given, people)
    sizes = np.zeros(used + 1, dtype=np.int64)
    sizes[-1] = current.sum()
    for week in range(used - 1, -1, -1):  # worked back from the snapshot
        sizes[week] = sizes[week + 1] - joined[week] + done[week] + left[week]
    if (sizes < 0).any():
        first_bad = int(np.flatnonzero(sizes < 0)[-1])
        raise ColumnError(
            f"the counts do not fit the snapshot: working back from {int(sizes[-1]):,} waiting now, the list would have held fewer "
            f"than nobody at the start of the week of {data['when'].iloc[min(first_bad, used - 1)]:%Y-%m-%d}. Check that the snapshot is "
            "of the same list, at the end of the last week"
        )
    shape = (used, 1, ages)
    exposure, treated, removed, added = (np.zeros(shape, dtype=np.int64) for _ in range(4))
    exposure[:, 0, 0] = sizes[:-1] + joined  # everyone on the list at some point in the week
    treated[:, 0, 0], removed[:, 0, 0], added[:, 0, 0] = done, left, joined
    long_waits = np.full((used + 1, len(thresholds)), np.nan)
    long_waits[-1] = [current[0, n:].sum() for n in thresholds]
    classes = pd.DataFrame({"group": ["all"], "priority": ["all"]})
    past = _Past(now, classes, np.array([0]), ["all"], current, exposure, treated, removed, added, sizes[:, None], long_waits, True)
    # Whoever has waited less than k weeks joined in the last k, so there cannot be more of them than joined then.
    recent, joined_lately = np.cumsum(current[0, :used]), np.cumsum(joined[::-1])
    recent = np.r_[recent, np.full(used - len(recent), recent[-1])] if len(recent) < used else recent
    too_many = np.flatnonzero(recent > joined_lately)
    extra = [
        Check(
            "recent waits fit within recent additions", len(too_many) == 0,
            "at every length of wait, no more people have waited less than that than joined in that time" if len(too_many) == 0 else
            f"{int(recent[too_many[0]])} people in the snapshot have waited less than {int(too_many[0]) + 1} week" + ("s" if too_many[0] else "")
            + f", and only {int(joined_lately[too_many[0]])} joined in that time. The snapshot and the counts are not of the same list, "
            "or the weeks waited are not counted from joining it. The forecast uses both as given",
        ),
        Check(
            "the snapshot is at the end of a complete final week", now == last_week + WEEK,
            f"the last week starts on {last_week:%Y-%m-%d} and the snapshot is seven days later" if now == last_week + WEEK else
            f"the last week starts on {last_week:%Y-%m-%d} and the snapshot is on {now:%Y-%m-%d}, {(now - last_week).days} days later. Its "
            "counts are taken as a whole week ending at the snapshot, so every week of the history is read as ending on that day "
            "of the week. Give the counts up to the snapshot, or the snapshot at the week's end",
        ),
    ]
    names = dict(when=when, additions=additions, treatments=treatments, removals=removals, weeks_waited=weeks_waited, waiting=waiting, snapshot_rows=len(snapshot), checks=extra)
    return _answer(
        past, table=table, roles=roles, start=when, end=None, clock_start=None, outcome=None, treated=True, priority=None, urgent_first=None,
        group=None, thresholds=thresholds, weeks=weeks, used=used, order="longest first", target=target, over=over, within=within, by=by,
        by_week=by_week, confidence=confidence, scenarios=scenarios, level=level, runs=runs, seed=seed, now=now, labelled=True,
        notes=list(data.attrs.get("notes", [])) + list(listed.attrs.get("notes", [])), after_extract=0, booked=None, available_from=None,
        booked_in_activity=True, counts=names,
    )
