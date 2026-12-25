"""What does time in the emergency department look like under this demand and this staffing?"""

from __future__ import annotations

import heapq
import math
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hospitools._core import read_intervals, record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import MISSING_GROUP, ColumnError, _to_datetimes, copied_rows_check, refuse_group_called_all, whole_number
from hospitools.queueing import _row as _erlang
from hospitools.results import Check, Result
from hospitools.scenarios import BASELINE, Scenario, _ends, check_scenarios, describe

ALL = "all"
_SUPPORTS = {"demand", "capacity"}
_MIN_DAYS = 14
_MIN_REFITS = 2
_SETTLE = 0.25  # hours
_MIN_SEEN_IN_STREAM = 30  # rows with a first-seen time a stream needs before its own times after being seen are used
_MIN_QUEUED_HOURS, _MIN_PICKED_UP = 3.0, 20  # how much queueing an hour of the day needs before its capacity can be read off
_normal_to_share = np.frompyfunc(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))), 1, 1)
_HOUR = pd.Timedelta(hours=1)
# what each stream of random numbers is for; a number, so that nothing a user can name is ever part of a seed
_PATIENTS, _EXTRA, _DAYS, _SELF_TEST = 1, 2, 3, 4


# ---- the queue ----------------------------------------------------------------------------------


def _serve(arrived: np.ndarray, takes: np.ndarray, staff_by_hour: np.ndarray, pace: np.ndarray | None = None, took: np.ndarray | None = None) -> np.ndarray:
    """When each patient is first seen, for patients in order of arrival and a rota that repeats.

    ``arrived`` and ``takes`` are in hours; ``staff_by_hour`` is how many are on
    duty in each hour of the repeating rota (a day or a week). Patients are
    seen in the order they arrive. A patient is taken as soon as fewer are
    being seen than there are on duty; a clinician whose shift has ended
    finishes the patient they are with, and nobody new is started until the
    number being seen is back below the number on duty.

    ``pace``, where given, multiplies a patient's time by the value for the
    hour they are first seen in (clinicians who are quicker at some hours);
    ``took`` is then filled with the time each patient actually took.
    """
    rota = [int(n) for n in staff_by_hour]
    span = len(rota)
    pace = None if pace is None else [float(v) for v in pace]
    ends: list[float] = []  # when each patient now being seen will finish
    seen = np.empty(len(arrived))
    now = 0.0
    for i in range(len(arrived)):
        now = max(now, float(arrived[i]))  # nobody is started before the patient ahead of them
        while True:
            while ends and ends[0] <= now:
                heapq.heappop(ends)
            hour = int(now)
            if len(ends) < rota[hour % span]:
                break
            # nothing can start until someone finishes or the hour strikes and the rota is looked at again
            strikes = hour + 1.0
            now = ends[0] if ends and ends[0] < strikes else strikes
        seen[i] = now
        time = float(takes[i]) if pace is None else float(takes[i]) * pace[int(now) % span]
        if took is not None:
            took[i] = time
        heapq.heappush(ends, now + time)
    return seen


# ---- learning the department from the table -------------------------------------------------------


@dataclass
class _Model:
    """What the simulator needs to know, learned from the table and from what the user said."""

    rate: np.ndarray  # arrivals per hour, for each of the 168 hours of the week from Monday midnight
    day_spread: float  # how much one day's demand differs from another's, beyond chance
    pool_stream: list[np.ndarray]  # for each hour of the day, the stream of every attendance that arrived in it
    streams: list[str]
    minutes: np.ndarray  # clinician minutes per patient, by stream
    staff: np.ndarray  # on duty, for each of the 168 hours of the week
    seen_hours: dict  # stream (and ALL) -> the times in department in the table, in hours
    days: int
    code: int  # identifies the data, so that the random numbers depend on nothing else
    # only where the time each patient was first seen is known:
    pace: np.ndarray | None = None  # hours one clinician takes over an average patient, for each of the 168 hours
    delay: float = 0.0  # hours before anyone can be seen (registration, triage)
    after: list | None = None  # for each stream, the sorted hours from first seen to leaving
    capacity: pd.DataFrame | None = None  # what was learned about each hour of the day
    level: float = 1.0  # what the capacity read off the pick-ups was multiplied by so that the simulated wait matches the recorded one
    waited: dict | None = None  # the recorded waits to be seen: overall mean and by hour of arrival
    borrowed: tuple = ()  # streams with too few first-seen times, given everyone's times after being seen


def _read_staff(staff) -> np.ndarray:
    """Clinicians on duty for each of the 168 hours of a week, from a number, 24 numbers, 168 numbers or a table."""
    def whole(values, what):
        values = [whole_number(v, what, minimum=0) for v in values]
        if not any(values):
            raise ValueError("staff is zero at every hour, so nobody would ever be seen")
        return np.array(values, dtype=int)

    if staff is None:
        raise ValueError(
            "ed needs staff=: how many clinicians are on duty. A number, 24 numbers (one for each hour of the day from "
            "midnight), or a table with columns 'hour' and 'staff' and optionally 'weekday'. It is not in the "
            "attendance table, so it cannot be worked out for you"
        )
    if isinstance(staff, pd.DataFrame):
        unknown = sorted(set(staff.columns) - {"hour", "staff", "weekday"})
        if unknown or not {"hour", "staff"} <= set(staff.columns):
            raise ValueError(f"a staff table has columns 'hour' and 'staff', and may have 'weekday'; found {sorted(staff.columns)}")
        hours = [whole_number(h, "hour", minimum=0) for h in staff["hour"]]
        if max(hours) > 23:
            raise ValueError("hour in a staff table runs from 0 (midnight) to 23")
        if "weekday" in staff.columns:
            names = {name: i for i, name in enumerate(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])}
            days = []
            for value in staff["weekday"]:
                key = str(value).strip().lower()[:3]
                if key not in names and not (str(value).isdigit() and int(value) < 7):
                    raise ValueError(f"weekday in a staff table must be a day's name or 0 (Monday) to 6 (Sunday), got {value!r}")
                days.append(names[key] if key in names else int(value))
            slots = [24 * d + h for d, h in zip(days, hours)]
            if sorted(slots) != list(range(168)):
                raise ValueError("a staff table by weekday needs one row for every hour of every day: 168 rows")
            return whole(np.asarray(staff["staff"])[np.argsort(slots)], "staff")
        if sorted(hours) != list(range(24)):
            raise ValueError("a staff table needs one row for every hour of the day, 0 to 23")
        return np.tile(whole(np.asarray(staff["staff"])[np.argsort(hours)], "staff"), 7)
    if isinstance(staff, (list, tuple, np.ndarray, pd.Series)):
        if len(staff) not in (24, 168):
            raise ValueError(f"staff by hour must be 24 numbers (a day, from midnight) or 168 (a week, from Monday midnight); got {len(staff)}")
        return np.tile(whole(staff, "staff"), 7) if len(staff) == 24 else whole(staff, "staff")
    return np.full(168, whole([staff], "staff")[0], dtype=int)


def _read_minutes(minutes, streams, grouped: bool) -> np.ndarray:
    def positive(value, what):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"minutes must be a positive number of minutes, got {value!r} for {what}")
        return float(value)

    if minutes is None:
        raise ValueError(
            "ed needs minutes=: how long a clinician spends on one patient, on average, in minutes (all their contacts "
            "added up). A number, or a number for each group such as {'majors': 50, 'minors': 25}. It is not in the "
            "attendance table, so it cannot be worked out for you"
        )
    if isinstance(minutes, dict):
        if not grouped:
            raise ValueError("minutes was given by group, so ed needs group= as well")
        given = {str(k): positive(v, k) for k, v in minutes.items()}
        missing, extra = sorted(set(streams) - set(given)), sorted(set(given) - set(streams))
        if missing or extra:
            raise ValueError(
                "minutes by group must name the groups in the data"
                + (f"; no minutes for {missing}" if missing else "")
                + (f"; not in the data: {extra}" if extra else "")
            )
        return np.array([given[s] for s in streams])
    return np.full(len(streams), positive(minutes, "minutes"))


def _capacity(arrived: np.ndarray, seen: np.ndarray, left: np.ndarray) -> tuple[pd.DataFrame, float]:
    """How many patients an hour are picked up while others are waiting, for each hour of the day.

    While anyone is waiting every clinician on duty is busy, so patients are being picked up as fast as the
    department can manage: that rate is its capacity. In a quiet hour the rate only shows how many arrived.
    Times are hours from the start of the period; ``seen`` is NaN for a patient who was never seen.
    """
    was_seen = np.isfinite(seen)
    if int(was_seen.sum()) < 50:
        raise ColumnError(f"only {int(was_seen.sum())} rows say when the patient was first seen: too few to learn a department's capacity from")
    # even the luckiest wait a little (registration, triage). That part is not a queue for a clinician.
    delay = float(np.quantile((seen - arrived)[was_seen], 0.10))
    joined = np.where(was_seen, np.minimum(arrived + delay, seen), arrived + delay)
    gone = np.where(was_seen, seen, left)  # someone never seen stops waiting when they leave
    counted = np.isfinite(gone) & (gone >= joined)
    joined, gone, picked = joined[counted], gone[counted], was_seen[counted] & (gone[counted] - joined[counted] > 1e-9)
    last = int(np.ceil(gone.max())) + 1
    # the first quarter of every hour is left out: when a shift starts, a queue is picked up all at once, and when one
    # ends nobody is picked up until those staying have caught up. Neither is the rate the hour settles to.
    strikes = np.concatenate([np.arange(0, last + 1, dtype=float), np.arange(0, last + 1, dtype=float) + _SETTLE])
    time = np.concatenate([joined, gone, strikes])
    change = np.concatenate([np.ones(len(joined)), -np.ones(len(gone)), np.zeros(len(strikes))])
    from_queue = np.concatenate([np.zeros(len(joined), bool), picked, np.zeros(len(strikes), bool)])
    order = np.lexsort((-change, time))  # at the same instant, an arrival is counted before a pick-up
    time, change, from_queue = time[order], change[order], from_queue[order]
    waiting = np.cumsum(change).astype(int)  # how many are waiting just after each event
    before = waiting - change.astype(int)
    top = int(waiting.max()) + 1
    hour = (np.floor(time).astype(int) % 24 + 24) % 24
    settled = time - np.floor(time) >= _SETTLE - 1e-12
    span = np.diff(time, append=time[-1]) * settled
    from_queue = from_queue & settled
    queued = np.zeros((24, top + 1))
    np.add.at(queued, (hour, np.clip(waiting, 0, top)), span)
    picked_up = np.zeros((24, top + 1))
    np.add.at(picked_up, (hour[from_queue], np.clip(before[from_queue], 0, top)), 1)
    by_hour = np.bincount(np.floor(seen[was_seen]).astype(int).clip(0, last), minlength=last + 1)[: (last // 24) * 24].reshape(-1, 24)
    rows = []
    for h in range(24):
        hours_at, picks_at = queued[h, 1:], picked_up[h, 1:]
        rate, basis, level = np.nan, 0.0, 0
        if hours_at.sum() > 0:
            # the fuller the queue the surer it is that everyone was busy, so start from the fullest quarter of the
            # queued time and widen only as far as is needed to have enough to count
            share = np.cumsum(hours_at) / hours_at.sum()
            level = int(np.searchsorted(share, 0.75)) + 1
            while level > 1 and (hours_at[level - 1 :].sum() < _MIN_QUEUED_HOURS or picks_at[level - 1 :].sum() < _MIN_PICKED_UP):
                level -= 1
            basis = float(hours_at[level - 1 :].sum())
            if basis >= _MIN_QUEUED_HOURS and picks_at[level - 1 :].sum() >= _MIN_PICKED_UP:
                rate = float(picks_at[level - 1 :].sum() / basis)
        rows.append({"hour": h, "patients an hour when busy": rate, "measured": bool(np.isfinite(rate)), "hours of queue it rests on": basis,
                     "with at least this many waiting": level if np.isfinite(rate) else 0,
                     "most seen in that hour": float(np.quantile(by_hour[:, h], 0.95)) if len(by_hour) else 0.0})
    return pd.DataFrame(rows), delay


def _fit(data: pd.DataFrame, begin: pd.Timestamp, days: int, streams: list[str], minutes, staff, code: int, headcount: float = 1.0, level: float = 1.0) -> _Model:
    """Learn arrivals, the mix of streams and the times in department from attendances inside the period.

    With a ``seen`` column in ``data``, capacity is learned too, and ``minutes`` or ``staff`` may be None.
    """
    since = (data["start"] - begin) / _HOUR
    hour = np.floor(since.to_numpy()).astype(int)
    slot = (hour + 24 * begin.day_of_week) % 168
    day = hour // 24
    weekday_of_day = (np.arange(days) + begin.day_of_week) % 7
    times_each_hour_came = np.bincount(weekday_of_day, minlength=7)[np.arange(168) // 24]
    rate = np.bincount(slot, minlength=168) / np.maximum(times_each_hour_came, 1)
    # days differ from each other by more than chance: how much more, as a spread around each weekday's own average
    daily = np.bincount(day, minlength=days).astype(float)
    expected = rate.reshape(7, 24).sum(axis=1)[weekday_of_day]
    usable = expected > 0
    extra = float(((daily[usable] - expected[usable]) ** 2 - expected[usable]).mean() / (expected[usable] ** 2).mean()) if usable.any() else 0.0
    number = pd.Categorical(data["group"], categories=streams).codes
    hour_of_day = (hour % 24 + 24) % 24
    pool = [np.sort(number[hour_of_day == h]) for h in range(24)]
    finished = data["end"].notna().to_numpy()
    spent = ((data["end"] - data["start"]) / _HOUR).to_numpy(dtype=float)
    seen_hours = {s: spent[finished & (number == k)] for k, s in enumerate(streams)} | {ALL: spent[finished]}
    if "seen" not in data.columns:
        return _Model(rate, max(extra, 0.0), pool, streams, minutes, staff, seen_hours, days, code)

    seen = ((data["seen"] - begin) / _HOUR).to_numpy(dtype=float)
    left = ((data["end"] - begin) / _HOUR).to_numpy(dtype=float)
    learned, delay = _capacity(since.to_numpy(dtype=float), seen, left)
    if not learned["measured"].any():
        raise ColumnError(
            "at no hour of the day was there enough of a queue to read the department's capacity from. Leave seen= out and "
            "give staff= and minutes= instead"
        )
    mix = np.bincount(number, minlength=len(streams)) / len(data)
    weight = np.ones(len(streams)) if minutes is None else minutes / float(mix @ minutes)  # how streams differ, not how long any takes
    can_see = learned["patients an hour when busy"].to_numpy()
    measured = learned["measured"].to_numpy()
    if staff is not None:
        on_duty = staff.reshape(7, 24).mean(axis=0)
        use = measured & (on_duty > 0)
        if not use.any():
            raise ColumnError("no hour with clinicians on the rota had enough of a queue to read its capacity from")
        # with a rota there is one unknown, not 24: how many patients an hour one clinician sees. It is every pick-up
        # from a queue over every clinician-hour of queueing, so that no single hour's count decides it.
        basis = learned["hours of queue it rests on"].to_numpy()
        one = float((can_see[use] * basis[use]).sum() / (on_duty[use] * basis[use]).sum())
        each = np.full(24, one)
        can_see = on_duty * one
        rota = staff
    else:
        # no rota: at an hour that could not be measured, the department is taken to manage what it has been seen to manage
        can_see = np.where(measured, can_see, np.maximum(learned["most seen in that hour"].to_numpy(), 1e-6))
        on_duty = np.maximum(np.round(can_see * float(mix @ minutes) / 60.0), 1.0)
        each = can_see / on_duty
        rota = np.tile(on_duty.astype(int), 7)
    if headcount != 1.0:  # the same capacity shared among more or fewer clinicians, to see how far that matters
        changed = np.where(rota > 0, np.maximum(np.round(rota * headcount), 1), 0).astype(int)
        each = each * np.where(changed.reshape(7, 24).mean(axis=0) > 0, rota.reshape(7, 24).mean(axis=0) / np.maximum(changed.reshape(7, 24).mean(axis=0), 1e-9), 1.0)
        rota = changed
    each, can_see = each * level, can_see * level
    learned = learned.assign(**{
        "patients an hour": can_see,
        "clinicians": rota.reshape(7, 24).mean(axis=0),
        "patients an hour for each clinician": each,
        "clinician minutes for each patient": np.where(each > 0, 60.0 / np.where(each > 0, each, 1.0), np.nan),
    })
    pace = np.tile(np.where(each > 0, 1.0 / np.where(each > 0, each, 1.0), 1.0), 7)
    both = finished & np.isfinite(seen) & (left >= seen)
    after = [np.sort((left - seen)[both & (number == k)]) for k in range(len(streams))]
    # a stream whose patients have no first-seen time has nothing to draw from. It borrows everyone else's, and a check says so.
    thin = [k for k in range(len(streams)) if len(after[k]) < _MIN_SEEN_IN_STREAM]
    if thin:
        pooled = np.sort((left - seen)[both])
        if len(pooled) < _MIN_SEEN_IN_STREAM:
            raise ColumnError("too few rows have both a first-seen time and a leaving time to learn the time after being seen from")
        after = [pooled if k in thin else a for k, a in enumerate(after)]
    was_seen = np.isfinite(seen) & (seen >= since.to_numpy(dtype=float))
    wait = (seen - since.to_numpy(dtype=float))[was_seen]
    by_arrival = pd.Series(wait).groupby(hour_of_day[was_seen]).mean().reindex(range(24))
    waited = {"mean": float(wait.mean()), "by hour": by_arrival.to_numpy(dtype=float), "rows": int(was_seen.sum())}
    return _Model(rate, max(extra, 0.0), pool, streams, weight * 60.0, rota, seen_hours, days, code, pace, delay, after, learned, level, waited, tuple(streams[k] for k in thin))


# ---- the simulated patients ------------------------------------------------------------------------


@dataclass
class _Patients:
    arrived: np.ndarray  # hours from the start of the simulated path, which begins on a Sunday that is thrown away
    stream: np.ndarray
    unit: np.ndarray  # how long with the clinician, as a multiple of the stream's average
    rest: np.ndarray  # a standard normal draw, turned into the time needing no clinician once that is calibrated
    chance: np.ndarray  # decides who is left out when a scenario has fewer arrivals


def _draw(model: _Model, weeks: int, seed: int, which: int) -> _Patients:
    """Draw patients for ``weeks`` weeks and a day. Nothing about a scenario, a name or the order of rows enters."""
    rng = np.random.default_rng([seed, which, model.code])
    days = 7 * weeks + 1
    spread = model.day_spread
    factor = rng.gamma(1 / spread, spread, days) if spread > 1e-9 else np.ones(days)
    slots = (np.arange(days * 24) + 144) % 168  # the path starts on a Sunday
    count = rng.poisson(model.rate[slots] * np.repeat(factor, 24))
    n = int(count.sum())
    hour = np.repeat(np.arange(days * 24), count)
    arrived = hour + rng.random(n)
    pick, unit, rest, chance = rng.random(n), rng.exponential(1.0, n), rng.standard_normal(n), rng.random(n)
    stream = np.zeros(n, dtype=int)
    hour_of_day = hour % 24
    for h in range(24):
        here = hour_of_day == h
        if here.any():
            pool = model.pool_stream[h] if len(model.pool_stream[h]) else np.concatenate(model.pool_stream)
            stream[here] = pool[np.minimum((pick[here] * len(pool)).astype(int), len(pool) - 1)]
    order = np.argsort(arrived, kind="stable")
    return _Patients(arrived[order], stream[order], unit[order], rest[order], chance[order])


def _multipliers(scenario: Scenario, streams: list[str]) -> np.ndarray:
    """What a scenario multiplies each stream's arrivals by."""
    by = np.ones(len(streams))
    for part in scenario.parts:
        size = _ends(part.admissions)[0]
        on = np.array([part.groups is None or s in part.groups for s in streams])
        by = np.where(on, by * size, by)
    return by


@dataclass
class _Run:
    """One simulated path under one scenario: the patients who came, and what happened to each."""

    arrived: np.ndarray
    stream: np.ndarray
    wait: np.ndarray  # hours waiting for a clinician
    takes: np.ndarray  # hours with the clinician
    rest: np.ndarray  # the standard normal draw for the rest of the time
    original: np.ndarray  # position among the baseline's patients, or -1 for a patient the scenario added


def _simulate(model: _Model, base: _Patients, extra: _Patients, scenario: Scenario) -> _Run:
    by = _multipliers(scenario, model.streams)
    keep = base.chance < by[base.stream]  # fewer arrivals: the same patients with some left out
    add = extra.chance < (by[extra.stream] - 1)  # more: the same patients and some more, from numbers of their own
    arrived = np.concatenate([base.arrived[keep], extra.arrived[add]])
    order = np.argsort(arrived, kind="stable")
    arrived = arrived[order]
    stream = np.concatenate([base.stream[keep], extra.stream[add]])[order]
    unit = np.concatenate([base.unit[keep], extra.unit[add]])[order]
    rest = np.concatenate([base.rest[keep], extra.rest[add]])[order]
    original = np.concatenate([np.flatnonzero(keep), np.full(int(add.sum()), -1)])[order]
    takes = unit * model.minutes[stream] / 60.0
    staff = np.maximum(model.staff + np.tile(scenario.staff_by_hour(), 7), 0)
    rota = np.roll(staff, 24)  # the path starts on a Sunday, the rota on a Monday
    quicker = np.tile(scenario.capacity_by_hour(), 7)
    pace = None if model.pace is None and (quicker == 1).all() else np.roll((model.pace if model.pace is not None else np.ones(168)) / quicker, 24)
    took = takes.copy()
    seen = _serve(arrived + model.delay, takes, rota, pace, took)
    return _Run(arrived, stream, seen - arrived, took, rest, original)


@dataclass
class _Rest:
    """The time in the department that needs no clinician and no waiting for one, by stream: a log-normal."""

    mu: np.ndarray
    sigma: np.ndarray
    none_left: list[str]  # streams where waiting and the clinician already take longer than people were there for
    after: list | None = None  # where first-seen times are known: each stream's recorded hours from first seen to leaving
    borrowed: tuple = ()  # streams with too few finished attendances of their own, given the whole department's times

    def hours(self, run: _Run) -> np.ndarray:
        return np.where(np.isfinite(self.mu[run.stream]), np.exp(self.mu[run.stream] + self.sigma[run.stream] * run.rest), 0.0)

    def spent(self, run: _Run) -> np.ndarray:
        """Each patient's whole time in the department."""
        if self.after is None:
            return run.wait + run.takes + self.hours(run)
        # the wait is simulated; everything after first being seen is one of the recorded times, drawn by the patient's own number
        share = _normal_to_share(run.rest).astype(float)
        later = np.zeros(len(run.wait))
        for k, recorded in enumerate(self.after):
            here = run.stream == k
            if here.any() and len(recorded):
                later[here] = recorded[np.minimum((share[here] * len(recorded)).astype(int), len(recorded) - 1)]
        return run.wait + later


def _calibrate(model: _Model, baseline: _Run) -> _Rest:
    """Whatever time in department is left once waiting and the clinician are accounted for, so the baseline matches the table."""
    inside = baseline.arrived >= 24
    mu, sigma, none_left = np.full(len(model.streams), -np.inf), np.zeros(len(model.streams)), []
    if model.after is not None:
        return _Rest(mu, sigma, none_left, model.after)
    borrowed = []
    for k, name in enumerate(model.streams):
        there = model.seen_hours[name]
        queue = (baseline.wait + baseline.takes)[inside & (baseline.stream == k)]
        if len(queue) < 2:
            continue
        if len(there) < _MIN_SEEN_IN_STREAM:
            # too few of this stream's patients have a leaving time to say how long they stay. It is given the whole
            # department's times, and a check says so: without this its patients would leave the moment the clinician was done.
            there = model.seen_hours[ALL]
            borrowed.append(name)
        mean = float(there.mean() - queue.mean())
        if mean <= 0:
            none_left.append(name)
            continue
        variance = max(float(there.var() - queue.var()), (0.1 * mean) ** 2)
        sigma[k] = np.sqrt(np.log1p(variance / mean**2))
        mu[k] = np.log(mean) - sigma[k] ** 2 / 2
    return _Rest(mu, sigma, none_left, borrowed=tuple(borrowed))


def _measure(model: _Model, run: _Run, rest: _Rest, target: float, weeks: int) -> dict:
    """Everything reported about one path, leaving out the first day (it starts empty)."""
    inside = run.arrived >= 24
    spent = rest.spent(run)
    whole_path_left = np.sort(run.arrived + spent)
    arrived, left = run.arrived[inside], (run.arrived + spent)[inside]
    spent, wait, stream = spent[inside], run.wait[inside], run.stream[inside]
    days = 7 * weeks
    figures = {
        "attendances per day": len(arrived) / days,
        "share within target": float((spent <= target).mean()),
        "median hours": float(np.median(spent)),
        "95th percentile hours": float(np.quantile(spent, 0.95)),
        "mean wait (minutes)": float(60 * wait.mean()),
    }
    hour_of_day = arrived.astype(int) % 24
    # how many are in the department as each hour strikes: everyone who has arrived less everyone who has left
    strikes = np.arange(24, 24 + days * 24)
    there = (np.searchsorted(np.sort(run.arrived), strikes, side="right") - np.searchsorted(whole_path_left, strikes, side="right")).reshape(days, 24)
    by_hour = pd.DataFrame(
        {
            "hour": np.arange(24),
            "arrivals per hour": np.bincount(hour_of_day, minlength=24) / days,
            "mean wait for a clinician (minutes)": [60 * wait[hour_of_day == h].mean() if (hour_of_day == h).any() else 0.0 for h in range(24)],
            "share leaving within target": [float((spent[hour_of_day == h] <= target).mean()) if (hour_of_day == h).any() else np.nan for h in range(24)],
            "in department, typical day": np.median(there, axis=0),
            "in department, quiet day": np.quantile(there, 0.05, axis=0),
            "in department, busy day": np.quantile(there, 0.95, axis=0),
        }
    )
    figures["most in department (busy day)"] = float(by_hour["in department, busy day"].max())
    by_stream = pd.DataFrame(
        [
            {
                "group": name,
                "attendances per day": float((stream == k).sum() / days),
                "share within target": float((spent[stream == k] <= target).mean()) if (stream == k).any() else np.nan,
                "median hours": float(np.median(spent[stream == k])) if (stream == k).any() else np.nan,
                "mean wait (minutes)": float(60 * wait[stream == k].mean()) if (stream == k).any() else np.nan,
            }
            for k, name in enumerate(model.streams)
        ]
    )
    return {"figures": figures, "by hour": by_hour, "by stream": by_stream, "spent": spent, "wait": wait, "stream": stream,
            "hour": hour_of_day, "left": left}


def _busy_share(model: _Model, run: _Run, scenario: Scenario, weeks: int) -> float:
    inside = run.arrived >= 24
    staff = np.maximum(model.staff + np.tile(scenario.staff_by_hour(), 7), 0)
    return float(run.takes[inside].sum() / (staff.sum() * weeks))


def _can_see(model: _Model, scenario: Scenario, minutes_each: float) -> float:
    """Patients an hour the clinicians on duty can see, averaged over the week, under a scenario."""
    staff = np.maximum(model.staff + np.tile(scenario.staff_by_hour(), 7), 0)
    quicker = np.tile(scenario.capacity_by_hour(), 7)
    if model.pace is None:
        return float((staff * quicker).mean() * 60.0 / minutes_each)
    return float((staff * quicker / model.pace).mean())


_FIGURES = ["share within target", "mean wait (minutes)", "median hours", "95th percentile hours", "most in department (busy day)"]


def _all(model: _Model, scenarios: list[Scenario], target: float, weeks: int, seed: int):
    """The baseline and every scenario on the same simulated patients."""
    base, extra = _draw(model, weeks, seed, _PATIENTS), _draw(model, weeks, seed, _EXTRA)
    baseline = _simulate(model, base, extra, BASELINE)
    rest = _calibrate(model, baseline)
    runs = {"baseline": baseline} | {s.name: _simulate(model, base, extra, s) for s in scenarios}
    measured = {name: _measure(model, run, rest, target, weeks) for name, run in runs.items()}
    return runs, measured, rest


def _fit_to_waits(fit, weeks: int, seed: int, steps: int = 7) -> _Model:
    """Settle the level of the learned capacity so that the simulated wait to be seen equals the recorded one.

    The pick-ups give capacity to within a few per cent, and near full a few per cent of capacity is a large part of
    the wait. So the shape through the day comes from the pick-ups, and one multiplier for the whole day is found by
    trying values until the simulated mean wait meets the recorded one. ``fit(level)`` makes the model.
    """
    def wait(level: float) -> tuple[float, _Model]:
        model = fit(level)
        base, extra = _draw(model, weeks, seed, _PATIENTS), _draw(model, weeks, seed, _EXTRA)
        run = _simulate(model, base, extra, BASELINE)
        return float(run.wait[run.arrived >= 24].mean()), model

    first, model = wait(1.0)
    target = model.waited["mean"]
    if abs(first - target) <= 0.02 * target:
        return model
    low, high = (1.0, 1.5) if first > target else (1 / 1.5, 1.0)  # more capacity, shorter wait
    for _ in range(steps):
        middle = float(np.sqrt(low * high))
        low, high = (middle, high) if wait(middle)[0] > target else (low, middle)
    return fit(float(np.sqrt(low * high)))


def _self_test(seed: int) -> tuple[bool, str]:
    """Run the queue on a case with a known answer (Erlang's formula) and see that it gets it."""
    rng = np.random.default_rng([seed, _SELF_TEST])
    arrivals, service, servers, n = 6.0, 1 / 3, 3, 150_000
    arrived = np.cumsum(rng.exponential(1 / arrivals, n))
    wait = _serve(arrived, rng.exponential(service, n), np.array([servers]))[n // 20 :] - arrived[n // 20 :]
    known = _erlang(arrivals, service, servers, 0.0)
    got, expected = float(wait.mean()), float(known["mean wait"])
    waited, should = float((wait > 0).mean()), float(known["chance of waiting"])
    passed = abs(got - expected) <= 0.1 * expected and abs(waited - should) <= 0.03
    return passed, (
        f"for 6 arrivals an hour, 20 minutes each and 3 clinicians, the simulated mean wait is {60 * got:.1f} minutes and "
        f"{waited:.0%} wait; the formula gives {60 * expected:.1f} minutes and {should:.0%}"
    )


def _plot(result: Result) -> Chart:
    table = result.table
    base = table[table["scenario"] == "baseline"]
    chart = Chart(title="Patients in the department through the day: simulated", xlabel="hour of the day", ylabel="in the department", whole_x=True)
    chart.layers = [
        Layer("band", "9 days in 10", base["hour"], lower=base["in department, quiet day"], upper=base["in department, busy day"], colour=0),
        Layer("line", "typical day", base["hour"], base["in department, typical day"], colour=0),
    ]
    for position, name in enumerate(n for n in dict.fromkeys(table["scenario"]) if n != "baseline"):
        part = table[table["scenario"] == name]
        chart.layers.append(Layer("line", f"{name}: typical day", part["hour"], part["in department, typical day"], colour=1 + position, dashed=True))
    return chart


def ed(
    table: pd.DataFrame,
    start: str = "arrived",
    end: str = "departed",
    group: str | None = None,
    seen: str | None = None,
    staff=None,
    minutes=None,
    target: float = 4.0,
    scenarios=(),
    weeks: int = 26,
    refits: int = 20,
    seed: int = 0,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
) -> Result:
    """Simulate an emergency department: time in the department under this demand and this staffing.

    Patients arrive as they did in your table, hour by hour through the week.
    Each waits, in order of arrival, for one of the clinicians on duty, is
    with the clinician for a while, and then spends more time in the
    department that needs no clinician (tests, results, a bed, transport).
    That last part is whatever your table says is left over, so the
    simulated department matches the one you have. Scenarios then change the
    staffing or the demand and show what the queue does.

    If the table says when each patient was first seen (``seen``), the
    department's capacity is learned from it: the rate at which patients are
    picked up while others are waiting, hour by hour through the day. You
    then need only one of ``staff`` (the rota) and ``minutes`` (roughly will
    do). Without ``seen`` you must give both, and the answer leans on them.

    Parameters
    ----------
    table
        One row per attendance.
    start, end
        Names of the columns holding when the patient arrived and when they
        left the department. An empty ``end`` means still there.
    group
        Optional column that splits the patients into streams that take
        different amounts of clinician time: majors and minors, or acuity.
    seen
        Optional column holding when the patient was first seen by a
        clinician. Empty for a patient who left without being seen.
    staff
        Clinicians on duty. A number; 24 numbers, one for each hour of the
        day from midnight; 168 for each hour of the week from Monday
        midnight; or a table with columns ``hour`` and ``staff`` and
        optionally ``weekday``.
    minutes
        How long a clinician spends on one patient, on average, with all
        their contacts added up. A number, or one for each group:
        ``{"majors": 50, "minors": 25}``.
    target
        Hours within which patients should leave: 4 for the four-hour standard.
    scenarios
        ``hospitools.Scenario`` objects. ``staff`` adds or removes clinicians,
        at every hour or hour by hour; ``capacity`` multiplies how many
        patients an hour the clinicians can see; ``admissions`` multiplies
        arrivals, for every group or for those named in ``groups``.
    weeks
        How many weeks to simulate. More weeks, steadier numbers.
    refits
        How many times to repeat the whole thing on reshuffled copies of your
        data, to see how far the answer rests on the particular weeks you
        happened to have. 0 turns the ranges off.
    seed
        The same seed and the same data give the same answer.
    period_start, period_end
        The span the table covers. ``period_end`` is exclusive. Default to
        the first and last whole days in the table.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per scenario and hour of the day.
        ``.details["compared"]`` sets each scenario beside the baseline,
        ``.details["fit"]`` the simulated times beside the ones in your table,
        and with ``seen``, ``.details["capacity"]`` what was learned about
        each hour of the day.

    Examples
    --------
    >>> import hospitools as ht
    >>> department = ht.synthetic.make_ed(seed=1, days=28, scale=0.5)
    >>> result = ht.ed(department.attendances, seen="seen", staff=department.staff,
    ...                scenarios=[ht.Scenario("one more clinician", staff=1)], weeks=8, refits=0)
    >>> compared = result.details["compared"]
    >>> capacity = result.details["capacity"]
    """
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not np.isfinite(target) or target <= 0:
        raise ValueError(f"target must be a positive number of hours, got {target!r}")
    weeks = whole_number(weeks, "weeks", minimum=4)
    refits = whole_number(refits, "refits", minimum=0)
    seed = whole_number(seed, "seed", minimum=0)
    scenarios = check_scenarios(scenarios, "ed", _SUPPORTS)
    asked = {s.name: s for s in scenarios}
    scenarios = [s.settled() for s in scenarios]
    if seen and staff is None and minutes is None:
        raise ValueError(
            "with seen=, ed learns how many patients an hour the department can see, but the same capacity could be 5 "
            "clinicians taking 30 minutes each or 10 taking an hour, and those queue differently. Give staff= (the rota hour "
            "by hour) or, if you do not have one, minutes= (roughly will do)"
        )
    rota = _read_staff(staff) if staff is not None or not seen else None
    for scenario in scenarios:
        for part in scenario.parts:
            if (part.staff is not None or part.capacity is not None) and part.groups is not None:
                raise ValueError(
                    f"scenario {scenario.name!r} changes the staff for {list(part.groups)} only. Clinicians here are shared by "
                    "every group, so a change in staff cannot belong to one: leave groups out"
                )

    read = read_intervals(table, start, end, streams={"group": group}, values={"seen": seen}, period_start=period_start, period_end=period_end)
    data = read.data
    out_of_order = 0
    if seen:
        data["seen"] = _to_datetimes(data["seen"], seen, "seen")[0]
        wrong = (data["seen"] < data["start"]) | (data["seen"] > data["end"])
        out_of_order = int(wrong.sum())
        data.loc[wrong, "seen"] = pd.NaT  # a time first seen outside the visit cannot be used, and is counted below
    if group:
        refuse_group_called_all(data["group"], group)
    else:
        data = data.assign(group=ALL)
    begin = (read.period_start if read.period_start is not None else data["start"].min()).normalize()
    finish = read.period_end if read.period_end is not None else data["start"].max().normalize() + pd.Timedelta(days=1)
    finish = finish.normalize()
    data = data.sort_values(["start", "end"], kind="stable")  # so the order of the rows cannot matter
    outside = int(((data["start"] < begin) | (data["start"] >= finish)).sum())
    data = data[(data["start"] >= begin) & (data["start"] < finish)]
    days = int((finish - begin) / pd.Timedelta(days=1))
    if days < _MIN_DAYS or data.empty:
        raise ColumnError(f"need at least {_MIN_DAYS} whole days of attendances to learn the pattern of a week from, found {max(days, 0)}")
    still_there = int(data["end"].isna().sum())
    if still_there == len(data):
        raise ColumnError(f"no row has a value in {end!r}, so there is no time in the department to learn from")
    # streams are held in an order that comes from the data (who arrived first, then how many), never from their names
    first_seen = data.groupby("group")["start"].agg(["min", "size"]).reset_index().sort_values(["min", "size", "group"])
    streams = [str(s) for s in first_seen["group"]]
    if len(streams) > 12:
        raise ColumnError(f"{group!r} has {len(streams)} different values: too many streams to simulate one by one. Use a broader grouping")
    if not group:
        named = sorted({g for scenario in scenarios for part in scenario.parts for g in (part.groups or ())})
        if named:
            raise ValueError(
                f"a scenario names the groups {named}, but ed was given no group= column to find them in. Without it the "
                "change would apply to nobody: say which column holds the streams"
            )
    check_scenarios(scenarios, "ed", _SUPPORTS, streams)
    # 4 and 5. what a scenario does to arrivals once all its parts are multiplied together, at the top of any range
    for scenario in asked.values():
        most = np.ones(len(streams))
        for part in scenario.parts:
            on = np.array([part.groups is None or name in part.groups for name in streams])
            most = np.where(on, most * _ends(part.admissions)[1], most)
        if most.max() > 2 + 1e-9:
            raise ValueError(
                f"scenario {scenario.name!r} multiplies arrivals by {most.max():g} once its parts are put together, which more "
                "than doubles them. That is further from the data than this can speak to"
            )
    per_patient = _read_minutes(minutes, streams, bool(group)) if minutes is not None or not seen else None
    # the data's own fingerprint: the same attendances give the same random numbers, whatever order or names they come in
    stamps = np.sort(data["start"].to_numpy(dtype="datetime64[ns]").astype("int64"))
    code = zlib.crc32(stamps.tobytes()) ^ len(stamps)

    short = max(weeks // 3, 4)

    def learn(table_, days_, headcount=1.0, steps=7, over=None) -> _Model:
        """Fit a model to a table: straight from it, or with first-seen times, with its capacity settled against the recorded waits."""
        if not seen:
            return _fit(table_, begin, days_, streams, per_patient, staff_given, code)
        return _fit_to_waits(lambda level: _fit(table_, begin, days_, streams, per_patient, staff_given, code, headcount, level), over or short, seed, steps)

    staff_given = rota
    model = learn(data, days, over=weeks)  # settled over the same weeks as the answer is simulated for
    learned = model.pace is not None
    given_rota, rota = staff_given is not None, model.staff
    for scenario in scenarios:
        short_of = np.flatnonzero(rota + np.tile(scenario.staff_by_hour(), 7) < 0)
        if len(short_of):
            raise ValueError(
                f"scenario {scenario.name!r} takes away more clinicians than are on duty at hour {int(short_of[0]) % 24} "
                f"({int(rota[short_of[0]])} on duty)"
            )
    mix = np.bincount(np.concatenate(model.pool_stream), minlength=len(streams)) / len(data)
    each = float(mix @ model.minutes)  # clinician minutes an average patient takes (with seen: 60, and the pace carries the rest)

    def keeps_up(scenario: Scenario, factor: float = 1.0, other: _Model | None = None) -> bool:
        """Whether, on average, fewer patients arrive than the clinicians on duty can see. Without that the queue never settles.

        Everything comes from the model being asked about: its arrivals, its mix of streams and its minutes. A
        reshuffled copy with more of a slow stream than the original has more work to do from the same number of
        patients, and may not keep up where the original does.
        """
        asked_of = other or model
        mix_there = np.bincount(np.concatenate(asked_of.pool_stream), minlength=len(streams)) / sum(len(pool) for pool in asked_of.pool_stream)
        each_there = float(mix_there @ asked_of.minutes)
        arriving = asked_of.rate.mean() * float((mix_there * _multipliers(scenario, streams)) @ asked_of.minutes) / each_there
        return bool(arriving < 0.97 * _can_see(asked_of, scenario, each_there * factor))

    if not keeps_up(BASELINE):
        raise ColumnError(
            f"on average {model.rate.mean():.1f} patients arrive every hour and the clinicians on duty can see "
            f"{_can_see(model, BASELINE, each):.1f}: the queue would grow without end, or all but. "
            + ("The capacity learned from the first-seen times does not cover the arrivals: check that column"
               if learned else "Either the staff given is too low or the minutes too high for this department")
        )
    for scenario in scenarios:
        expected = model.rate.sum() * weeks * float(mix @ _multipliers(scenario, streams))
        if expected < 200:
            raise ValueError(
                f"scenario {scenario.name!r} leaves about {expected:.0f} arrivals in the {weeks} weeks simulated"
                + (": no patients at all" if expected == 0 else "")
                + ". That is too few to measure a wait from. A department with no arrivals has no queue, and needs no simulation"
            )
        if not keeps_up(scenario):
            raise ValueError(
                f"under scenario {scenario.name!r} as much work arrives as the clinicians on duty can do, or more, so the queue "
                "would grow without end and there is no steady answer to give"
            )

    runs, measured, rest = _all(model, scenarios, target, weeks, seed)
    base = measured["baseline"]
    figures = base["figures"]
    seen_all = model.seen_hours[ALL]
    seen_share = float((seen_all <= target).mean())

    # ---- ranges: the whole thing again on reshuffled copies of the data ------------------------------
    usable, refit_figures, refit_changes = 0, [], {s.name: [] for s in scenarios}
    never_settles, too_few = {s.name: 0 for s in scenarios}, {s.name: 0 for s in scenarios}
    blocks = days // 7
    if refits and blocks >= 4:
        # whole weeks only: days left over at the end belong to no week and are not reshuffled
        week_of = ((data["start"] - begin) / pd.Timedelta(days=7)).to_numpy().astype(int)
        rows_in = [np.flatnonzero(week_of == w) for w in range(blocks)]
        for b in range(refits):
            rng = np.random.default_rng([seed, _DAYS, b, code])
            chosen = rng.integers(0, blocks, blocks)
            # each chosen week is laid down in turn, so the copy is a table of the same length made of whole weeks of the original
            pieces = []
            for position, w in enumerate(chosen):
                piece = data.iloc[rows_in[w]]
                shift = pd.Timedelta(days=7 * (position - int(w)))
                moved = piece.assign(start=piece["start"] + shift, end=piece["end"] + shift)
                pieces.append(moved.assign(seen=moved["seen"] + shift) if seen else moved)
            copy = pd.concat(pieces)
            if copy.empty or copy["end"].isna().all():
                continue
            drawn = [asked[s.name].settled([seed, 37, b]) for s in scenarios]
            try:
                again = learn(copy, 7 * blocks, steps=5)
                if not keeps_up(BASELINE, other=again):
                    continue  # this copy's department cannot keep up as it is, so it has no steady answer to add
                # Each scenario stands or falls on its own in each copy. A copy in which one scenario swamps the
                # department still counts for the baseline and for every other scenario: dropping it for all of them
                # would quietly remove the busiest copies and make everything look steadier than it is.
                mix_here = np.bincount(np.concatenate(again.pool_stream), minlength=len(streams)) / max(len(copy), 1)
                able = []
                for s in drawn:
                    if again.rate.sum() * short * float(mix_here @ _multipliers(s, streams)) < 50:
                        too_few[s.name] += 1  # the patients this scenario leaves are not in this copy
                    elif not keeps_up(s, other=again):
                        never_settles[s.name] += 1
                    else:
                        able.append(s)
                _, m, r = _all(again, able, target, short, seed)
            except ColumnError:
                continue
            usable += 1
            refit_figures.append(m["baseline"]["figures"])
            for s in able:
                refit_changes[s.name].append({f: m[s.name]["figures"][f] - m["baseline"]["figures"][f] for f in _FIGURES})
    have_ranges = usable >= max(_MIN_REFITS, (refits + 1) // 2) and refits > 0

    def span(values) -> tuple[float, float]:
        return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))

    # ---- tables ------------------------------------------------------------------------------------
    hours = []
    for name, m in measured.items():
        part = m["by hour"].copy()
        part.insert(0, "scenario", name)
        scenario = BASELINE if name == "baseline" else next(s for s in scenarios if s.name == name)
        on = np.maximum(rota + np.tile(scenario.staff_by_hour(), 7), 0).reshape(7, 24).mean(axis=0)
        part.insert(3, "staff on duty", on)
        hours.append(part)
    out = pd.concat(hours, ignore_index=True).rename(columns={"share leaving within target": f"share leaving within {target:g} hours"})

    within = f"share leaving within {target:g} hours"
    headline = {
        "attendances per day": round(figures["attendances per day"], 1),
        within: round(figures["share within target"], 3),
        f"{within}, in your table": round(seen_share, 3),
        "median hours in the department": round(figures["median hours"], 2),
        "95th percentile hours in the department": round(figures["95th percentile hours"], 2),
        "mean wait for a clinician (minutes)": round(figures["mean wait (minutes)"], 1),
        "share of clinician time in use": round(_busy_share(model, runs["baseline"], BASELINE, weeks), 3),
        "most in the department at once (busy day)": int(round(figures["most in department (busy day)"])),
    }
    if learned:
        headline["mean wait for a clinician (minutes), in your table"] = round(60 * model.waited["mean"], 1)
        headline["patients an hour the clinicians can see"] = round(_can_see(model, BASELINE, each), 1)
        if given_rota:
            headline["clinician minutes for each patient, from the rota"] = round(60 * rota.mean() / _can_see(model, BASELINE, each), 1)
    if have_ranges:
        low, high = span([f["share within target"] for f in refit_figures])
        headline[f"{within}, range"] = f"{low:.3f} to {high:.3f}"
        low, high = span([f["mean wait (minutes)"] for f in refit_figures])
        headline["mean wait for a clinician, range"] = f"{low:.1f} to {high:.1f}"

    details = {}
    rows = []
    for name, m in measured.items():
        row = {"scenario": name} | {f: m["figures"][f] for f in ["attendances per day"] + _FIGURES}
        row["share of clinician time in use"] = _busy_share(model, runs[name], BASELINE if name == "baseline" else next(s for s in scenarios if s.name == name), weeks)
        if name != "baseline":
            for f in _FIGURES:
                row[f"change in {f}"] = m["figures"][f] - figures[f]
                if have_ranges:
                    enough = len(refit_changes[name]) >= _MIN_REFITS
                    low, high = span([c[f] for c in refit_changes[name]]) if enough else (np.nan, np.nan)
                    row[f"change in {f} low"], row[f"change in {f} high"] = low, high
            if have_ranges:
                row["refits its range comes from"] = len(refit_changes[name])
                row["refits where the queue never settles"] = never_settles[name]
                row["refits with too few arrivals to measure"] = too_few[name]
        rows.append(row)
    compared = pd.DataFrame(rows).rename(columns=lambda c: c.replace("share within target", within).replace("most in department", "most in the department at once"))
    details["compared"] = compared
    by_stream = base["by stream"].rename(columns={"share within target": within})
    if per_patient is not None:
        by_stream.insert(1, "clinician minutes each" if not learned else "clinician minutes each, as given", per_patient)
    by_stream[f"{within}, in your table"] = [float((model.seen_hours[s] <= target).mean()) if len(model.seen_hours[s]) else np.nan for s in streams]
    if learned:
        by_stream["hours from first seen to leaving (mean)"] = [float(a.mean()) if len(a) else np.nan for a in model.after]
    else:
        by_stream["hours needing no clinician (mean)"] = [float(np.exp(rest.mu[k] + rest.sigma[k] ** 2 / 2)) if np.isfinite(rest.mu[k]) else 0.0 for k in range(len(streams))]
    if learned:
        details["capacity"] = model.capacity
    if group:
        details["by group"] = by_stream.sort_values("group", ignore_index=True)
    quantiles = [0.25, 0.5, 0.75, 0.9, 0.95]
    fit_rows = []
    for name in sorted(streams) + ([ALL] if len(streams) > 1 else []):
        k = streams.index(name) if name != ALL else -1
        simulated = base["spent"] if name == ALL else base["spent"][base["stream"] == k]
        there = model.seen_hours[name]
        if not len(there) or not len(simulated):
            continue
        fit_rows.append({"group": name, "measure": f"share within {target:g} hours", "in your table": float((there <= target).mean()), "simulated": float((simulated <= target).mean())})
        fit_rows += [{"group": name, "measure": f"{q:.0%} leave within (hours)", "in your table": float(np.quantile(there, q)), "simulated": float(np.quantile(simulated, q))} for q in quantiles]
    details["fit"] = pd.DataFrame(fit_rows)
    if scenarios:
        details["scenarios"] = describe([asked[s.name] for s in scenarios])
        # how far the answer leans on what nobody measured: the same scenarios with a fifth more and a fifth less of it.
        # Without first-seen times that is the minutes. With them the capacity is known, and what is not is how many
        # clinicians it is shared among.
        lean = []
        for factor in (0.8, 1.0, 1.2):
            other = None
            if learned:
                other = learn(data, days, headcount=factor, steps=5, over=weeks) if factor != 1.0 else model
                able = [s for s in scenarios if keeps_up(s, other=other)] if keeps_up(BASELINE, other=other) else []
            else:
                # with a fifth more minutes the clinicians may not keep up at all, and then there is no steady answer to give
                able = [s for s in scenarios if keeps_up(s, factor)] if keeps_up(BASELINE, factor) else []
            m = None
            if factor == 1.0:
                m = measured  # the middle row is the main answer itself, not a second, shorter run of the same thing
            elif able:
                other = other or _fit(data, begin, days, streams, per_patient * factor, rota, code)
                _, m, _ = _all(other, able, target, weeks, seed)  # as long as the main run, so the rows can be set side by side
            for s in scenarios:
                row = {"clinicians multiplied by" if learned else "minutes multiplied by": factor, "scenario": s.name}
                if s in able:
                    row |= {
                        f"change in {within}": m[s.name]["figures"]["share within target"] - m["baseline"]["figures"]["share within target"],
                        "change in mean wait (minutes)": m[s.name]["figures"]["mean wait (minutes)"] - m["baseline"]["figures"]["mean wait (minutes)"],
                        "note": "",
                    }
                else:
                    row |= {f"change in {within}": np.nan, "change in mean wait (minutes)": np.nan,
                            "note": "more work arrives than the clinicians on duty can do"}
                lean.append(row)
        details["if the headcount were different" if learned else "if the minutes were different"] = pd.DataFrame(lean)

    # ---- what was assumed -----------------------------------------------------------------------------
    assumptions = [
        f"Arrivals follow the {len(data):,} attendances from {begin:%Y-%m-%d} to {finish:%Y-%m-%d} ({days} days): each hour of the "
        "week has its own rate, and patients arrive at random within the hour. One day's demand differs from another's by "
        + (f"about {np.sqrt(model.day_spread):.0%} beyond chance, as it did in the table." if model.day_spread > 1e-9 else "no more than chance, as in the table.")
        + " No growth, no season and no bank holidays are added: this is the department as it was over those days.",
        "Patients are seen in the order they arrive, whatever group they are in. A department that sees its sickest first "
        "has shorter waits for them and longer waits for the rest than this shows; the total is much the same.",
        "At most as many patients are being seen as there are clinicians on duty. A clinician whose shift ends finishes "
        "the patient they are with.",
    ]
    if learned:
        table_of = model.capacity
        unmeasured = table_of.loc[~table_of["measured"], "hour"].tolist()
        assumptions += [
            f"How many patients an hour the clinicians can see is learned from {seen!r}, for each hour of the day and the same on "
            "every day of the week. While patients are waiting every clinician is busy, so the rate at which they are picked "
            "up then is the department's capacity; in a quiet hour that rate only shows how many arrived. Each hour's figure "
            "comes from its fullest queues, widened until there are at least "
            f"{_MIN_QUEUED_HOURS:g} hours and {_MIN_PICKED_UP} pick-ups to count, leaving out the first quarter of each hour, when a change "
            "of shift picks up a queue all at once or nobody at all (.details['capacity'])."
            + (" With your rota there is then one unknown: how many patients an hour one clinician sees, taken over every measured hour together." if given_rota else "")
            + f" Near full, a few per cent of capacity is a large part of the wait, so the level is settled last: capacity at every "
            f"hour was multiplied by {model.level:.2f}, the value at which the simulated mean wait to be seen equals the recorded one."
            + (
                f" At hour{'s' if len(unmeasured) > 1 else ''} {', '.join(map(str, unmeasured))} there was too little queueing to measure. "
                + ("Clinicians there are taken to work at the typical rate of the measured hours." if given_rota
                   else "The department is taken to manage there what it was seen to manage on its busiest days, which may be too low.")
                if unmeasured else ""
            ),
            f"The first {60 * model.delay:.0f} minutes of every wait are taken to be something other than a queue for a clinician "
            "(registration, triage): it is what the quickest tenth of patients waited, and no scenario shortens it.",
            (
                "The rota you gave says how many clinicians that capacity is shared among, which sets what one more clinician "
                f"adds: the capacity at that hour, divided by the number on duty. It implies about {60 * rota.mean() / _can_see(model, BASELINE, each):.0f} "
                "clinician minutes for each patient. A new clinician is taken to work at the same rate as those already there."
                if given_rota
                else "You gave no rota, so the number of clinicians at each hour is worked out from the capacity and the minutes "
                f"you gave ({', '.join(f'{s}: {m:g}' for s, m in sorted(zip(streams, per_patient))) if group else f'{per_patient[0]:g}'}), "
                "to the nearest whole clinician. One more clinician adds that capacity divided by that number."
            )
            + " The time a clinician takes varies from patient to patient as widely as its average."
            + (" .details['if the headcount were different'] shows each scenario again with the same capacity shared among a fifth more and a fifth fewer clinicians." if scenarios else ""),
            "Everything after a patient is first seen (the clinician, tests, results, waiting for a bed or transport) is "
            f"drawn from the times in your table, from {seen!r} to {end!r}, by group. It stays the same in every scenario: more "
            "clinicians shorten the wait to be seen, and do not make a scan or a bed come sooner.",
        ]
    else:
        assumptions += [
            "You said a clinician spends "
            + (", ".join(f"{m:g} minutes on a patient in {s!r}" for s, m in sorted(zip(streams, per_patient))) if group else f"{per_patient[0]:g} minutes on a patient")
            + " on average. The time varies from patient to patient as widely as its average (a few very long, many short). "
            "This number is not in the table and the answer leans on it: more minutes means busier clinicians, longer waits, "
            "and a bigger effect from changing the staff."
            + (" .details['if the minutes were different'] shows each scenario again with a fifth more and a fifth less." if scenarios else ""),
            "The rest of a patient's time in the department (tests, results, waiting for a bed or transport) needs no "
            "clinician. It is whatever is left of the times in your table once waiting and the clinician are taken off, by "
            "group, and it stays the same in every scenario: more clinicians do not make a scan or a bed come sooner.",
        ]
    assumptions += [
        f"{weeks} weeks are simulated, after a first day that is thrown away because it starts with an empty department.",
    ]
    if scenarios:
        assumptions.append(
            "Every scenario is run on the same simulated patients as the baseline. More arrivals are the same patients "
            "and some more; fewer are the same patients with some left out. The difference from the baseline is "
            "therefore the scenario's doing and not chance."
        )
    if have_ranges:
        assumptions.append(
            f"The ranges come from repeating everything on {usable} copies of your table made by drawing whole weeks from it "
            f"with replacement, each simulated for {short} weeks. They are the middle 95% of what those copies gave, exactly "
            "as they came out. They show how far the answer rests on the particular weeks you had. They do not include "
            + ("the rota or the minutes you gave being wrong." if learned else "not knowing the minutes, or the staff being different from the rota given.")
            + (" Where a scenario's size was given as a range, each copy drew its own size from it." if any(s.uncertain for s in asked.values()) else "")
        )
    elif refits:
        assumptions.append(f"No ranges are given: they need at least four whole weeks of data to reshuffle, and {usable} of {refits} copies could be used.")
    else:
        assumptions.append("No ranges are given, because refits=0.")
    if still_there:
        assumptions.append(f"{still_there} rows have no {end!r}. They count as arrivals, and are left out of the times in the department.")
    if outside:
        assumptions.append(f"{outside} rows arrive outside the period and are left out.")
    if learned:
        never = int(data["seen"].isna().sum()) - out_of_order
        if never:
            assumptions.append(f"{never} rows have no {seen!r}: patients who left without being seen. They wait in the queue until they leave, and are picked up by nobody.")
    assumptions += read.notes

    # ---- what was checked ----------------------------------------------------------------------------------
    simulated_share = figures["share within target"]
    median_seen = float(np.median(seen_all))
    close = abs(simulated_share - seen_share) <= 0.03 and abs(figures["median hours"] - median_seen) <= 0.1 * median_seen
    checks = [
        Check(
            "the simulated department matches the one in your table",
            bool(close) and not rest.none_left,
            f"{simulated_share:.1%} leave within {target:g} hours in the simulation and {seen_share:.1%} in your table; the median "
            f"is {figures['median hours']:.2f} hours against {median_seen:.2f}"
            + ("" if close else ". They should agree before any scenario is believed: see .details['fit']"),
        ),
    ]
    if group and len(streams) > 1:
        # the whole can match while one group is badly out, so each group is set beside its own figures too
        apart = []
        for k, name in enumerate(streams):
            there, simulated = model.seen_hours[name], base["spent"][base["stream"] == k]
            if len(there) >= 100 and len(simulated) >= 100:
                gap = float((simulated <= target).mean() - (there <= target).mean())
                if abs(gap) > 0.08:
                    apart.append(f"{name!r} ({(simulated <= target).mean():.1%} simulated, {(there <= target).mean():.1%} in your table)")
        checks.append(
            Check(
                "each group's simulated times match its own in your table",
                not apart,
                f"every group with at least 100 attendances is within 8 points on the share leaving within {target:g} hours"
                if not apart
                else "not for " + "; ".join(sorted(apart)) + ". What a scenario does to that group, and to the whole, should not be relied on: see .details['fit']",
            )
        )
    classic = [
        Check(
            "there is time left once waiting and the clinician are taken off",
            not rest.none_left,
            "in every group"
            if not rest.none_left
            else "not in " + ", ".join(map(repr, rest.none_left)) + ": with this staff and these minutes, the simulated wait and "
            "clinician time already come to more than people were in the department for. The staff given is too low or the "
            "minutes too high",
        ),
    ]
    # the queue the model has should be visible in the table: people arriving at its busy hours should have been there longer
    wait_by_hour = base["by hour"]["mean wait for a clinician (minutes)"].to_numpy() / 60
    finished = data[data["end"].notna()]
    seen_by_hour = ((finished["end"] - finished["start"]) / _HOUR).groupby(finished["start"].dt.hour).mean().reindex(range(24))
    swing_model, swing_seen = float(np.ptp(wait_by_hour)), float(seen_by_hour.max() - seen_by_hour.min())
    together = float(np.corrcoef(wait_by_hour, seen_by_hour.fillna(seen_by_hour.mean()))[0, 1]) if swing_model > 0 and swing_seen > 0 else 0.0
    visible = swing_model <= 0.25 or (swing_model <= 1.5 * swing_seen + 0.25 and together >= 0.3)
    if rest.borrowed:
        classic.append(
            Check(
                "every group has finished attendances of its own",
                False,
                f"fewer than {_MIN_SEEN_IN_STREAM} rows in " + ", ".join(map(repr, sorted(rest.borrowed))) + f" have a value in {end!r}, so nothing says how "
                "long those patients stay. They are given the whole department's times, which may not be like theirs, and their "
                "simulated figures cannot be set beside any of their own. Simulate them separately once they have leaving times, or leave them out",
            )
        )
    classic.append(
        Check(
            "the waits the model has can be seen in your table",
            bool(visible),
            f"the simulated wait for a clinician differs by {60 * swing_model:.0f} minutes between the best and worst hour to arrive; in your "
            f"table, time in the department differs by {60 * swing_seen:.0f} minutes between hours"
            + (
                (f", and the two rise and fall together (correlation {together:.2f})" if swing_model > 0.25 else "")
                if visible
                else f" (correlation between the two {together:.2f}). The model has queues at times of day when your patients were not "
                "slower, so the staff or the minutes given do not describe this department, and what the scenarios say "
                "about waits should not be relied on"
            ),
        )
    )
    if learned:
        # the wait to be seen is in the table, so the simulated one can be set straight beside it
        recorded, simulated_wait = 60 * model.waited["mean"], figures["mean wait (minutes)"]
        recorded_by_hour = 60 * model.waited["by hour"]
        simulated_by_hour = 60 * wait_by_hour
        known = np.isfinite(recorded_by_hour)
        swing = float(np.ptp(recorded_by_hour[known])) if known.any() else 0.0
        in_step = float(np.corrcoef(recorded_by_hour[known], simulated_by_hour[known])[0, 1]) if swing > 0 and np.ptp(simulated_by_hour[known]) > 0 else 0.0
        agree = abs(simulated_wait - recorded) <= max(0.25 * recorded, 5.0) and (swing <= 15 or in_step >= 0.6)
        checks.append(
            Check(
                "the simulated wait to be seen matches the recorded one",
                bool(agree),
                f"{simulated_wait:.0f} minutes on average in the simulation and {recorded:.0f} in your table"
                + (f"; by hour of arrival the two rise and fall together (correlation {in_step:.2f})" if swing > 15 else "")
                + ("" if agree else ". The queue for a clinician, as modelled here, does not account for the waits in your table, "
                   "so what the scenarios say should not be relied on. Common reasons: the wait is for a cubicle and not a "
                   "clinician; the sickest are seen first; or the rota differs a lot between weekdays"),
            )
        )
        covered = float(model.rate.reshape(7, 24).sum(axis=0)[model.capacity["measured"].to_numpy()].sum() / model.rate.sum())
        checks.append(
            Check(
                "capacity could be measured where it matters",
                covered >= 0.67,
                f"{int(model.capacity['measured'].sum())} of 24 hours of the day had enough queueing to measure, and {covered:.0%} of patients arrive in them"
                + ("" if covered >= 0.67 else ". Most patients arrive at hours whose capacity is a guess: a scenario that pushes those hours "
                   "into queueing has little behind it"),
            )
        )
        checks.append(
            Check(
                "the pick-up rate and the recorded waits give the same capacity",
                bool(0.85 <= model.level <= 1.18),
                f"the capacity read off the pick-ups was multiplied by {model.level:.2f} for the simulated wait to match the recorded one"
                + ("" if 0.85 <= model.level <= 1.18 else ". That is a large correction: the two disagree about how much this department can "
                   "do, so a queue for a clinician is not a good account of its waits"),
            )
        )
        if given_rota:
            hours_ok = model.capacity["measured"].to_numpy() & (model.capacity["clinicians"].to_numpy() > 0)
            read_off, on = model.capacity["patients an hour when busy"].to_numpy()[hours_ok], model.capacity["clinicians"].to_numpy()[hours_ok]
            if len(set(on)) > 1 and len(on) >= 6:
                together_ = float(np.corrcoef(read_off, on)[0, 1])
                steady, said_ = together_ >= 0.6, f"hour by hour, the capacity read off the pick-ups rises and falls with the rota (correlation {together_:.2f})"
            else:
                steady = bool(read_off.max() <= 2.5 * read_off.min())
                said_ = f"the rota is the same at every measured hour, and the capacity read off the pick-ups runs from {read_off.min():.1f} to {read_off.max():.1f} patients an hour"
            checks.append(
                Check(
                    "the rota fits the capacity measured",
                    bool(steady),
                    said_ + ("" if steady else ". The department's capacity does not follow the rota given, so it is probably not the one "
                             "worked, and the simulation is following the rota. Give the rota hour by hour, or leave staff= out and "
                             "give minutes=, and the capacity read off each hour is used as it is"),
                )
            )
            if per_patient is not None:
                said, found = float(mix @ per_patient), 60 * rota.mean() / _can_see(model, BASELINE, each)
                close_enough = abs(found - said) <= 0.3 * said
                checks.append(
                    Check(
                        "the minutes you gave agree with the rota and the capacity measured",
                        bool(close_enough),
                        f"you gave {said:.0f} minutes for an average patient; the rota and the measured capacity imply {found:.0f}"
                        + ("" if close_enough else ". The simulation uses the measured capacity and the rota. One of the three is wrong"),
                    )
                )
        if model.borrowed:
            checks.append(
                Check(
                    "every group has first-seen times of its own",
                    False,
                    f"fewer than {_MIN_SEEN_IN_STREAM} rows in " + ", ".join(map(repr, sorted(model.borrowed))) + f" have a usable {seen!r}. "
                    "Their time from first being seen to leaving is drawn from every group's together, which may not be like theirs. "
                    "If these patients are seen somewhere this column does not record, simulate them separately or leave them out",
                )
            )
        if out_of_order:
            checks.append(Check(f"every {seen!r} lies within the visit", False, f"{out_of_order} rows have {seen!r} before {start!r} or after {end!r}. They are treated as never seen"))
    else:
        checks += classic
    passed, detail = _self_test(seed)
    checks.append(Check("the queue agrees with the queueing formula on a case with a known answer", passed, detail))
    for scenario in scenarios:
        added = scenario.staff_by_hour()
        # with a pace that differs by hour, a patient seen sooner may be seen at a slower hour, so this is certain only without one
        if learned or "demand" in scenario.kinds() or (scenario.capacity_by_hour() != 1).any() or not ((added >= 0).all() or (added <= 0).all()) or not added.any():
            continue
        run, baseline = runs[scenario.name], runs["baseline"]
        moved = run.wait - baseline.wait  # the same patients in the same order, so they can be set side by side
        right_way = bool((moved <= 1e-9).all()) if (added >= 0).all() else bool((moved >= -1e-9).all())
        checks.append(
            Check(
                f"no patient waits {'longer' if (added >= 0).all() else 'less'} under {scenario.name!r}",
                right_way,
                f"with {'more' if (added >= 0).all() else 'fewer'} clinicians and the same patients, every wait must be "
                f"{'no longer' if (added >= 0).all() else 'no shorter'}" + ("; it is" if right_way else "; it is not, which is a fault in the simulation"),
            )
        )
    checks.append(
        Check(
            "enough weeks of data",
            days >= 28,
            f"{days} days" + ("" if days >= 28 else ": with under four weeks, one unusual day shapes its whole weekday, and no ranges can be given"),
        )
    )
    if refits:
        checks.append(
            Check(
                "the ranges could be worked out",
                bool(have_ranges),
                f"{usable} of {refits} reshuffled copies of the data could be used" + ("" if have_ranges else ": no ranges are given"),
            )
        )
        for scenario in scenarios if have_ranges else []:
            lost, swamped = never_settles[scenario.name] + too_few[scenario.name], never_settles[scenario.name]
            if lost:
                checks.append(
                    Check(
                        f"the range for {scenario.name!r} covers every reshuffled copy",
                        lost <= 0.05 * usable,
                        (f"in {swamped} of {usable} copies ({swamped / usable:.0%}) more work arrives under this scenario than the clinicians can do, and the queue never settles. "
                         "Its range comes from the other copies only, so it shows what happens when the department copes, and "
                         "the chance that it does not cope is that share. The baseline's range uses every copy. " if swamped else "")
                        + (f"In {too_few[scenario.name]} of {usable} copies the patients this scenario leaves are too few to measure a wait from, "
                           "because they come from weeks that copy does not contain." if too_few[scenario.name] else ""),
                    )
                )
        if have_ranges:
            low, high = span([f["share within target"] for f in refit_figures])
            inside_range = low - 0.02 <= simulated_share <= high + 0.02
            checks.append(
                Check(
                    "the main estimate agrees with its own range",
                    bool(inside_range),
                    f"{simulated_share:.3f} against a range of {low:.3f} to {high:.3f}"
                    + ("" if inside_range else ". They are worked out from simulations of different lengths and should still agree: use more weeks"),
                )
            )
    if group:
        ungrouped = read.missing_streams.get("group", 0)
        checks.append(Check("every row has a group", ungrouped == 0, f"{ungrouped} rows have no {group!r}. They are simulated under {MISSING_GROUP!r}" if ungrouped else ""))
    copied = copied_rows_check(table, read.columns_used)
    if copied:
        checks.append(copied)

    settings = record_settings(
        "ed", table, {"start": start, "end": end, "group": group, "seen": seen},
        staff=", ".join(str(int(n)) for n in (rota[:24] if (rota.reshape(7, 24) == rota[:24]).all() else rota)) + ("" if given_rota else " (worked out from the capacity and the minutes)"),
        minutes=None if per_patient is None else ", ".join(f"{s}: {m:g}" for s, m in sorted(zip(streams, per_patient))) if group else float(per_patient[0]),
        target=target, scenarios=", ".join(asked) or None, weeks=weeks, refits=refits, refits_usable=usable, weeks_in_each_refit=short if refits else None,
        seed=seed, period_start=begin, period_end=finish,
        **{f"scenario size drawn from a range: {name}": True for name, s in asked.items() if s.uncertain},
    )
    return Result("ed", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
