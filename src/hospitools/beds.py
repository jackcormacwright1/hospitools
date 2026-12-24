"""How many beds are needed: simulate admissions and lengths of stay, and read beds off the result.

The method, in four steps:

1. **Admissions.** For each stream of patients (each group, split by anything
   that makes patients behave differently, such as emergency or elective):
   admissions a day and a day-of-week pattern. Streams of the same kind share
   a seasonal wave and, where the data show them, surges: busy and quiet
   spells beyond what chance explains.
2. **Lengths of stay.** Every stay in the data is resampled for simulated
   patients, including patients still in hospital when the extract was taken
   (through Kaplan-Meier weights, so that long stays are not lost).
3. **Simulation.** Occupancy each midnight is admissions so far minus
   discharges so far, for hundreds of simulated futures at once.
4. **Beds.** The smallest whole number of beds that is enough on 85% of nights
   (core) and on 95% (escalation), with the share of nights each really covers.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hospitools.charts import Chart, Layer
from hospitools._core import flag_column, read_intervals, record_settings
from hospitools.columns import MISSING_GROUP, ColumnError, copied_rows_check, refuse_group_called_all, whole_number
from hospitools.scenarios import BASELINE, Scenario, _ends, check_scenarios, describe
from hospitools.results import Check, Result

_WARMUP = 365  # nights simulated before the period, so that long-stay patients are in place
_MIN_STAYS = 30
_MIN_EVIDENCE = 5  # finished stays at least as long as a patient's stay so far, below which their discharge is unknown
_MIN_REFITS = 2  # fewer usable refits than this (or than half of those asked for) and no range is reported
_SUPPORTS = {"demand", "duration", "routing", "timing"}  # the kinds of scenario change this simulator can make
ALL = "all"


# ---- lengths of stay -------------------------------------------------------------------------


def kaplan_meier_weights(nights: np.ndarray, finished: np.ndarray) -> np.ndarray:
    """Weights on finished stays that estimate the distribution of all stays.

    Work through the stays from shortest to longest, each starting with weight
    1/n. A stay still in progress has lasted at least this long, but nobody
    knows how much longer, so its weight is shared among all the longer stays.
    The weights end up on finished stays and add up to 1. If the longest stays
    are all still in progress, their weight stays on them, valued at the stay
    so far: a lower bound.
    """
    nights = np.asarray(nights, dtype=float)
    finished = np.asarray(finished, dtype=bool)
    n = len(nights)
    order = np.lexsort((~finished, nights))  # by stay; finished first within a tie
    passed_on = 0.0  # weight handed down so far, per stay still to come
    out = np.zeros(n)
    for position, i in enumerate(order):
        remaining = n - position - 1
        weight = 1.0 / n + passed_on
        if finished[i] or remaining == 0:
            out[i] = weight
        else:
            passed_on += weight / remaining
    return out


@dataclass
class _Pool:
    """Stays to resample for one stream, with their weights and any flag columns."""

    nights: np.ndarray
    weights: np.ndarray
    flags: dict[str, np.ndarray]
    finished: np.ndarray  # true where the stay was seen to end; false where it is only a stay-so-far
    _tables: tuple | None = None

    @property
    def mean(self) -> float:
        return float(np.sum(self.weights * self.nights))

    def pick(self, count: int, rng) -> np.ndarray:
        """Positions of ``count`` stays drawn in proportion to their weights (Walker's alias method).

        ``rng(label)`` gives a separate run of random numbers for each label.

        Drawing millions of weighted samples by searching a cumulative list is
        slow. Here each draw picks a stay at random and then either keeps it or
        swaps to that stay's "alias", with tables built once so that the
        chances come out exactly right.
        """
        if self._tables is None:
            self._tables = _alias_tables(self.weights)
        keep, alias = self._tables
        # two separate runs of random numbers, so that asking for more draws extends both without shifting either
        first = rng("which stay").integers(0, len(keep), size=count)
        return np.where(rng("keep it or swap").random(count) < keep[first], first, alias[first])

    def stretch_for(self, factor: float) -> float:
        """The multiplier for stays that makes the average whole-night stay ``factor`` times what it is."""
        overnight = self.nights >= 1
        if factor == 1.0 or not overnight.any():
            return 1.0
        u = (np.arange(64) + 0.5) / 64
        continuous = self.nights[overnight, None] - u[None, :]  # a stay of L nights lasted somewhere in (L-1, L]
        weights = self.weights[overnight]
        target = factor * float(np.sum(weights * self.nights[overnight]))
        low, high = 0.0, max(2.0, 2 * factor)
        for _ in range(40):
            middle = (low + high) / 2
            mean = float(np.sum(weights * np.maximum(np.ceil(continuous * middle), 1).mean(axis=1)))
            low, high = (middle, high) if mean < target else (low, middle)
        return (low + high) / 2


def _sample(pool: _Pool, index: np.ndarray, day: np.ndarray, changes, streams) -> np.ndarray:
    """Nights for each resampled stay, with each change applied patient by patient. 0 means no night in a bed.

    ``changes`` is a list of (change, days it holds on) that apply to this
    stream, and ``streams(label)`` gives a separate run of random numbers for
    each purpose. Three rules keep the answer from depending on anything it
    should not:

    - Each change draws from its own random numbers, so a change that affects
      nobody alters nothing, and renaming a change alters nothing.
    - Changes of the same kind are judged on the patient as they would be
      without each other. Two long-stay caps both look at the stay before any
      cap, and the shorter target wins.
    - The kinds are applied in a fixed order: how long, then long-stay caps,
      then who is not admitted at all.
    """
    stays = pool.nights[index].astype(float)
    if not changes:
        return stays.astype(np.int64)
    factor = np.ones(len(stays))
    for change, on in changes:
        if change.stay != 1.0:
            factor = np.where(on[day], factor * change.stay, factor)
    if (factor != 1.0).any():
        within_night = streams("stay").random(len(stays))  # where in its last night each stay really ended
        for value in np.unique(factor):
            if value != 1.0:
                chosen = (factor == value) & (stays >= 1)
                stretch = pool.stretch_for(float(value))
                stays[chosen] = np.maximum(np.ceil((stays[chosen] - within_night[chosen]) * stretch), 1)
    before_caps, capped = stays, stays
    for change, on in changes:
        if change.long_stay is not None:
            threshold, target, share = change.long_stay
            eligible = on[day] & (before_caps >= threshold) & (streams(change.key(groups=False)).random(len(stays)) < share)
            capped = np.where(eligible, np.minimum(capped, target), capped)
    stays = capped
    diverted = np.zeros(len(stays), dtype=bool)
    for change, on in changes:
        for column, share in sorted(change.divert.items()):
            chance = streams((change.key(groups=False), column)).random(len(stays))
            diverted |= on[day] & pool.flags[column][index] & (chance < share)
    return np.where(diverted, 0.0, stays).astype(np.int64)


# ---- admissions ------------------------------------------------------------------------------


def _alias_tables(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each item, the chance of keeping it once picked, and which item to swap to otherwise."""
    n = len(weights)
    scaled = np.asarray(weights, dtype=float) * n / np.sum(weights)
    keep, alias = np.ones(n), np.arange(n)
    if np.allclose(scaled, 1.0):
        return keep, alias  # every stay equally likely: nothing to swap
    small = [i for i in range(n) if scaled[i] < 1.0]
    large = [i for i in range(n) if scaled[i] >= 1.0]
    scaled = scaled.tolist()
    while small and large:
        low, high = small.pop(), large.pop()
        keep[low], alias[low] = scaled[low], high
        scaled[high] -= 1.0 - scaled[low]
        (small if scaled[high] < 1.0 else large).append(high)
    return keep, alias


def _block_factor(persistence: float, k: int = 7) -> float:
    """Variance of the average of k days in a row of a wandering series, as a share of one day's variance."""
    lags = np.arange(1, k)
    return float((k + 2 * np.sum((k - lags) * persistence**lags)) / k**2)


def _fit_wave(observed, expected, dates):
    """One smooth yearly wave: admissions are expected x (1 + a cos + b sin)."""
    angle = 2 * np.pi * np.asarray(dates.day_of_year) / 365.25
    ok = expected > 0
    design = np.column_stack([np.cos(angle), np.sin(angle)])[ok]
    (a, b), *_ = np.linalg.lstsq(design, observed[ok] / expected[ok] - 1, rcond=None)
    return float(a), float(b)


def _wave(dates, coefficients):
    a, b = coefficients
    angle = 2 * np.pi * np.asarray(dates.day_of_year) / 365.25
    return 1 + a * np.cos(angle) + b * np.sin(angle)


def _fit_surges(observed, expected):
    """Size and persistence of busy and quiet spells beyond chance, by the method of moments.

    The relative excess (observed - expected) / expected has variance
    1/expected from chance alone, so anything above that is surge. How long
    surges last comes from comparing whole weeks with single days.
    """
    # days more than four standard deviations out are one-offs (a bank holiday with no elective lists), not surges
    ok = (expected > 0) & (np.abs(observed - expected) <= 4 * np.sqrt(np.maximum(expected, 1e-9)))
    if ok.sum() < 182:
        return 0.0, 0.0
    excess = (observed[ok] - expected[ok]) / expected[ok]
    variance = float(np.mean(excess**2 - 1 / expected[ok]))
    noise = 2 * np.sqrt(2 / ok.sum()) * float(np.mean(1 / expected[ok]))  # what chance alone could show
    if variance <= noise:
        return 0.0, 0.0
    observed, expected = np.where(ok, observed, expected), expected
    weeks = len(observed) // 7
    by_week = observed[: 7 * weeks].reshape(weeks, 7).sum(axis=1)
    expected_week = expected[: 7 * weeks].reshape(weeks, 7).sum(axis=1)
    keep = expected_week > 0
    weekly = float(np.mean(((by_week[keep] - expected_week[keep]) / expected_week[keep]) ** 2 - 1 / expected_week[keep]))
    ratio = float(np.clip(weekly / variance, 1 / 7, _block_factor(0.98)))
    low, high = 0.0, 0.98
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if _block_factor(middle) < ratio else (low, middle)
    return float((low + high) / 2), float(np.sqrt(np.log1p(variance)))


def _surge_paths(runs, days, persistence, sd, rng):
    """Multipliers that wander around 1: exp(x - sd^2/2) with x drifting back towards zero."""
    if sd <= 0:
        return None
    # Drawn from the last day backwards (a drifting series of this kind looks the same in either direction),
    # so that simulating more nights beforehand adds to the start without altering the days already drawn.
    x = np.empty((runs, days))
    x[:, days - 1] = rng.normal(0, sd, runs)
    for t in range(days - 2, -1, -1):
        x[:, t] = persistence * x[:, t + 1] + rng.normal(0, sd * np.sqrt(1 - persistence**2), runs)
    return np.exp(x - sd**2 / 2)


# ---- the fitted model ------------------------------------------------------------------------


@dataclass
class _Stream:
    group: str
    kind: str
    per_day: float
    weekday: np.ndarray  # Monday first, averages 1
    pool: _Pool
    in_hospital: np.ndarray  # nights so far of each patient in a bed when the data end
    stays: int
    history: str = "admissions"  # what its lengths of stay were learned from: "admissions", "earlier stays" or "none"
    code: int = 0  # which random numbers it draws: set from its data, never from what it is called


@dataclass
class _Model:
    streams: list[_Stream]
    waves: dict[str, tuple[float, float]]
    surges: dict[str, tuple[float, float]]
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def order(self) -> dict[tuple[str, str], int]:
        """A fixed number for each stream, so that its random numbers do not depend on which others exist.

        The number comes from the stream's own data. It used to come from the
        names of its group and split, so calling a ward "Surgery" instead of
        "Surgical" moved a bed number by simulation noise.
        """
        return {(s.group, s.kind): s.code for s in self.streams}

    def code_of(self, kind: str | None = None, group: str | None = None) -> int:
        """A number for one admission type, or one group, made from the numbers of the streams it holds.

        Random numbers that belong to a whole admission type (its busy and
        quiet spells) or a whole group are chosen by this, so that neither
        its name nor where that name falls in the alphabet can matter.
        """
        held = sorted(s.code for s in self.streams if (kind is None or s.kind == kind) and (group is None or s.group == group))
        return zlib.crc32(np.array(held, dtype="int64").tobytes())


def _fingerprint(stays: pd.DataFrame) -> int:
    """A number that depends on which stays a stream holds, and on nothing they are called or the order they come in."""
    # Every stay's exact start and end, in sorted order. Days and nights alone are not enough: two wards admitting
    # the same number of patients each day for the same number of nights are different wards, and gave the same
    # number here, so were handed the same random numbers and filled and emptied in step.
    def moments(column):
        return stays[column].to_numpy().astype("datetime64[ns]").astype("int64")  # an empty end is the lowest number

    began, ended = moments("start"), moments("end")
    order = np.lexsort((ended, began))
    return zlib.crc32(np.stack([began[order], ended[order], stays["nights"].to_numpy().astype("int64")[order]]).tobytes())


def _prepare(table, start, end, group, split, flags, period_start, period_end):
    read = read_intervals(
        table, start, end, streams={"group": group, "split": split}, flags=flags,
        period_start=period_start, period_end=period_end,
    )
    data = read.data.rename(columns={"split": "kind"})
    notes = {
        "ungrouped": read.missing_streams.get("group", 0),
        "unsplit": read.missing_streams.get("split", 0),
        "unflagged": read.empty_flags,
        "columns": read.notes,
    }
    first = data["start"].min().normalize()
    last = max(data["start"].max(), data["end"].max()).normalize() + pd.Timedelta(days=1)
    begin = read.period_start.normalize() if read.period_start is not None else first
    finish = read.period_end.normalize() if read.period_end is not None else last
    if finish <= begin:
        raise ColumnError("period_end must be after period_start")
    notes["after_end"] = int((data["start"] >= finish).sum())
    data = data[data["start"] < finish].copy()
    for column in ("group", "kind"):
        if column not in data.columns:
            data[column] = ALL
    data["day"] = data["start"].dt.normalize()
    data["finished"] = data["end"].notna() & (data["end"] < finish)
    # A discharge on or after the end of the period had not happened when the period ended. It is forgotten here, so
    # that an extract taken then and one taken later give the same answer, down to the random numbers drawn.
    notes["discharged_later"] = int((data["end"].notna() & ~data["finished"]).sum())
    data.loc[~data["finished"], "end"] = pd.NaT
    out_day = data["end"].dt.normalize().where(data["finished"], finish)
    data["nights"] = (out_day - data["day"]).dt.days
    # the same stays in a different row order must give the same simulation for the same seed
    held = [flag_column(f) for f in flags]
    data = data.sort_values(["day", "nights", "finished", "group", "kind", *held], kind="stable", ignore_index=True)
    return data, begin, finish, notes, read.columns_used


def _fit(data, begin, finish, flags) -> _Model:
    days = (finish - begin).days
    dates = pd.date_range(begin, periods=days, freq="D")
    weekday_days = np.bincount(dates.day_of_week, minlength=7).astype(float)
    inside = data[data["day"] >= begin]
    streams, expected, observed = [], {}, {}
    for (group, kind), part in inside.groupby(["group", "kind"], sort=True):
        counts = np.bincount(part["day"].dt.day_of_week, minlength=7) / np.maximum(weekday_days, 1)
        weekday = counts / counts.mean() if counts.sum() > 0 else np.ones(7)
        nights, finished = part["nights"].to_numpy(), part["finished"].to_numpy()
        weights = kaplan_meier_weights(nights, finished)
        use = weights > 0
        pool = _Pool(
            nights[use], weights[use] / weights[use].sum(), {f: part[flag_column(f)].to_numpy()[use] for f in flags}, finished[use]
        )
        still = data[(data["group"] == group) & (data["kind"] == kind) & ~data["finished"]]
        streams.append(_Stream(group, kind, len(part) / days, weekday, pool, still["nights"].to_numpy(), len(part), code=_fingerprint(part)))
        rate = streams[-1].per_day * weekday[dates.day_of_week]
        expected[kind] = expected.get(kind, 0) + rate
        seen = part["day"].value_counts().reindex(dates, fill_value=0).to_numpy(float)
        observed[kind] = observed.get(kind, 0) + seen
    if not streams:
        raise ColumnError("no stays start inside the period")
    waves, surges = {}, {}
    for kind in expected:
        waves[kind] = _fit_wave(observed[kind], expected[kind], dates) if days >= 365 else (0.0, 0.0)
        surges[kind] = _fit_surges(observed[kind], expected[kind] * _wave(dates, waves[kind]))

    # Patients still in hospital whose stream admitted nobody during the period (a long-stay ward, a ward that
    # has closed to admissions). They are in a bed today and must not vanish. There is nothing to learn their
    # arrivals from, so the stream gets none; their lengths of stay come from earlier stays of the same
    # stream if the table holds any that finished, and otherwise are unknown.
    known = {(s.group, s.kind) for s in streams}
    still_in = data[~data["finished"]]
    for (group, kind), still in still_in.groupby(["group", "kind"], sort=True):
        if (group, kind) in known:
            continue
        earlier = data[(data["group"] == group) & (data["kind"] == kind)]
        nights, finished = earlier["nights"].to_numpy(), earlier["finished"].to_numpy()
        if finished.any():
            weights = kaplan_meier_weights(nights, finished)
            use = weights > 0
            flags_held = {f: earlier[flag_column(f)].to_numpy()[use] for f in flags}
            pool, history = _Pool(nights[use], weights[use] / weights[use].sum(), flags_held, finished[use]), "earlier stays"
        else:
            pool, history = _Pool(np.array([1]), np.array([1.0]), {f: np.array([False]) for f in flags}, np.array([False])), "none"
        streams.append(_Stream(group, kind, 0.0, np.ones(7), pool, still["nights"].to_numpy(), 0, history, code=_fingerprint(still)))
        waves.setdefault(kind, (0.0, 0.0))
        surges.setdefault(kind, (0.0, 0.0))
    # Streams whose stays are the same to the minute cannot be told apart by their data. They still must not share
    # random numbers, so each gets its own, in name order: the one case where a name decides anything, and it
    # decides only which of two indistinguishable streams gets which draws.
    seen: dict[int, int] = {}
    for stream in sorted(streams, key=lambda s: (s.group, s.kind)):
        seen[stream.code] = seen.get(stream.code, 0) + 1
        if seen[stream.code] > 1:
            stream.code = zlib.crc32(repr((stream.code, seen[stream.code])).encode())
    return _Model(streams, waves, surges, begin, finish)


def _census(run, day, stays, runs, days):
    """Occupancy each midnight, shape (runs, days), from each admission's run, day and nights."""
    keep = stays > 0
    run, day, stays = run[keep], day[keep], stays[keep]
    out_day = np.minimum(day + stays, days)
    width = days + 1
    arrived = np.bincount(run * width + day, minlength=runs * width).reshape(runs, width)
    left = np.bincount(run * width + out_day, minlength=runs * width).reshape(runs, width)
    return np.cumsum(arrived - left, axis=1)[:, :days].astype(np.int32)


def _no_evidence(stream: _Stream) -> np.ndarray:
    """For each patient in hospital: true if too few finished stays were at least as long as theirs so far.

    A patient's remaining stay is drawn from stays that lasted at least as
    long as theirs has. When fewer than ``_MIN_EVIDENCE`` finished stays did,
    whatever is drawn says more about those few than about this patient.
    """
    seen_to_end = np.sort(stream.pool.nights[stream.pool.finished])
    at_least_as_long = len(seen_to_end) - np.searchsorted(seen_to_end, stream.in_hospital, side="left")
    return at_least_as_long < _MIN_EVIDENCE


def _warm_up(model: _Model, scenarios, start_from: str, horizon: int) -> int:
    """Nights to simulate before the period so that it starts with every long-stay patient in place.

    Nobody admitted more nights ago than the longest stay can still be in a
    bed, so simulating that many nights first is exact, not an approximation.
    Capped at a year. Random numbers are drawn from the last night backwards
    (see ``_simulate``), so a longer warm-up adds earlier nights without
    changing any night already simulated: its length cannot alter the answer.
    """
    if start_from != "steady":
        return 0
    last_night = model.end + pd.Timedelta(days=horizon)
    earliest = model.end - pd.Timedelta(days=_WARMUP)

    def reaches(part) -> bool:  # a change that starts after the period, or ended long before it, cannot matter
        return (part.starts is None or part.starts < last_night) and (part.ends is None or part.ends > earliest)

    stretch = max([1.0] + [float(np.prod([max(part.stay, 1.0) for part in s.parts if reaches(part)])) for s in scenarios])
    longest = max(int(stream.pool.nights.max()) for stream in model.streams)
    return int(min(_WARMUP, np.ceil(longest * stretch) + 1))


def _simulate(model: _Model, scenario: Scenario, horizon, runs, seed, warm, level=None, unchanged=None):
    """Simulated midnight occupancy for each group: {group: array of shape (runs, horizon)}.

    ``warm`` nights are simulated first and thrown away. With ``warm`` of 0 the
    simulation starts from the patients in hospital when the data end.

    ``unchanged`` is a dictionary that remembers each stream's occupancy with
    no scenario applied. Pass the same one to every call that shares a model,
    runs, seed, warm-up and level: a stream that a scenario does not touch is
    then taken from it instead of being simulated again, which is exact,
    because a scenario cannot alter the random numbers of a stream it leaves
    alone.
    """
    from_now = warm == 0
    days = warm + horizon
    dates = pd.date_range(model.end - pd.Timedelta(days=warm), periods=days, freq="D")
    held = [(part, part.active(dates)) for part in scenario.parts]
    paths = {}
    for kind, (persistence, sd) in model.surges.items():
        # by what the admission type is, not by where its name falls in the alphabet: "acute" in place of
        # "emergency" once moved it ahead of "elective", swapped the two types' spells, and moved 188 beds to 181
        paths[kind] = _surge_paths(runs, days, persistence, sd, np.random.default_rng([seed, 999, model.code_of(kind=kind)]))
    out: dict[str, np.ndarray] = {}
    for i, stream in enumerate(model.streams):
        # Separate random numbers for arrivals, for which stay each patient gets, for the patients already in
        # hospital, and for each change. Nothing a scenario does can then disturb the draws of anything else,
        # which is what lets every scenario be compared on the same arrivals and the same patients.
        # A run of random numbers is only ever asked for the same things in the same order, whatever the scenario.
        position = model.order[(stream.group, stream.kind)]

        def streams(label, position=position):
            code = zlib.crc32(repr(label).encode())
            return np.random.default_rng([seed, position, code])

        changes = [(part, on) for part, on in held if on.any() and (part.groups is None or stream.group in part.groups)]
        changes = [(part, on) for part, on in changes if part.kinds() - {"timing"}]  # a change that changes nothing
        key = (stream.group, stream.kind)
        if unchanged is not None and not changes and key in unchanged:
            out[stream.group] = out.get(stream.group, 0) + unchanged[key]
            continue
        rate = stream.per_day * stream.weekday[dates.day_of_week] * _wave(dates, model.waves[stream.kind])
        rate = rate * (1.0 if level is None else level.get(stream.kind, 1.0))
        admitted = np.ones(days)  # what the changes multiply admissions by, night by night
        for part, on in changes:
            admitted = np.where(on, admitted * part.admissions, admitted)
        mean = np.broadcast_to(np.clip(rate, 0, None), (runs, days))
        if paths[stream.kind] is not None:
            mean = mean * paths[stream.kind]
        # Arrivals are drawn night by night from the last night backwards, and every later draw follows that
        # order. A run with a longer warm-up therefore makes exactly the same draws for the nights it shares
        # with a shorter one, and only then goes on to the extra, earlier nights.
        #
        # The arrivals are always the baseline's, whatever a scenario does to admissions. Drawing them at a
        # changed rate would use the random numbers up differently and so hand every night, earlier ones
        # included, different patients: the comparison would then be between two unrelated hospitals.
        backwards = np.ascontiguousarray(mean[:, ::-1].T)  # one row per night, last night first
        run, day, stays = _arrive(stream.pool, backwards, changes, streams, runs, days)
        if (admitted < 1).any():
            # fewer admissions: the same patients, with some of them not admitted. Each patient has one number
            # of their own for this, so a deeper cut leaves out everyone a shallower one does, and more.
            kept = streams("still admitted").random(len(run)) < admitted[day]
            run, day, stays = run[kept], day[kept], stays[kept]
        if (admitted > 1).any():
            # more admissions: the same patients, plus extra ones from random numbers of their own
            more = backwards * np.clip(admitted - 1, 0, None)[::-1, None]

            def extra(label, streams=streams):
                return streams(("extra admissions", label))

            added = _arrive(stream.pool, more, changes, extra, runs, days)
            run, day, stays = (np.concatenate(pair) for pair in zip((run, day, stays), added))
        if from_now and len(stream.in_hospital):
            # patients already in a bed: draw a whole stay at least as long as theirs so far, and keep what is left
            so_far = np.tile(stream.in_hospital, runs)
            order = np.argsort(stream.pool.nights, kind="stable")
            sorted_nights = stream.pool.nights[order]
            cumulative = np.concatenate([[0.0], np.cumsum(stream.pool.weights[order])])
            below = cumulative[np.searchsorted(sorted_nights, so_far, side="left")]
            draw = below + streams("already in hospital").random(len(so_far)) * (1 - below)
            pick = np.minimum(np.searchsorted(cumulative, draw, side="right") - 1, len(order) - 1)
            whole = np.where(below >= 1 - 1e-12, so_far + 1, sorted_nights[np.maximum(pick, 0)])
            left = np.maximum(whole - so_far, 0)
            shorter = float(np.prod([part.stay for part, on in changes if on[0]]))  # changes already holding today
            if shorter != 1.0:
                left = np.where(left > 0, np.maximum(np.round(left * shorter), 1), 0)
            # A patient who has already stayed longer than all but a handful of finished stays: nothing reliable
            # says when they will leave. They are kept in a bed throughout, and no change to lengths of stay is
            # applied to them, because shortening a stay of unknown length would invent a saving.
            left = np.where(np.tile(_no_evidence(stream), runs), days, left)
            run = np.concatenate([run, np.repeat(np.arange(runs), len(stream.in_hospital))])
            day = np.concatenate([day, np.zeros(len(so_far), dtype=np.int64)])
            stays = np.concatenate([stays, left.astype(np.int64)])
        occupied = _census(run, day, stays, runs, days)[:, warm:]
        if unchanged is not None and not changes:
            unchanged[key] = occupied
        out[stream.group] = out.get(stream.group, 0) + occupied
    return out


def _arrive(pool: _Pool, backwards: np.ndarray, changes, streams, runs: int, days: int):
    """Patients arriving at the mean rates in ``backwards`` (one row per night, last night first).

    Returns, for each patient, the run they are in, the day they arrive and the nights they stay.
    """
    counts = streams("arrivals").poisson(backwards)
    night, run = np.divmod(np.repeat(np.arange(days * runs), counts.ravel()), runs)
    day = days - 1 - night
    index = pool.pick(len(run), streams)
    return run, day, _sample(pool, index, day, changes, streams)


def _direction(scenario: Scenario) -> str | None:
    """Which way a scenario can move beds, when that is certain whatever the data: "frees beds", "costs beds" or None.

    Every scenario keeps the baseline's patients. One that only leaves patients out or shortens stays therefore
    has no more patients in a bed than the baseline on any night of any run, so it cannot need more beds; one
    that only adds patients or lengthens stays cannot need fewer. A scenario that does some of each could go
    either way. This is what lets a result be checked against something known for certain.
    """
    parts = scenario.parts
    lowest = [min(_ends(p.admissions)[0], _ends(p.stay)[0]) for p in parts]
    highest = [max(_ends(p.admissions)[1], _ends(p.stay)[1]) for p in parts]
    takes_away = any(low < 1 or p.divert or p.long_stay is not None for low, p in zip(lowest, parts))
    adds = any(high > 1 for high in highest)
    if takes_away and adds:
        return None
    return "costs beds" if adds else "frees beds"


def _daytime_rise(data, begin, finish, groups):
    """How far each day's busiest hour rose above that day's midnight count, in the data, by weekday.

    Returns the rises for each group and for the whole, as seven lists
    (Monday first), and what the times of day look like. Counted on the hour
    from the stays themselves, so a patient admitted and discharged within a
    day is in the peak although no midnight count ever sees them.
    """
    starts, ends = data["start"], data["end"].where(data["finished"])
    at_midnight = [float((s == s.dt.normalize()).mean()) for s in (starts, ends.dropna())]
    if max(at_midnight) > 0.9:
        raise ColumnError(
            f"{max(at_midnight):.0%} of the " + ("admissions" if at_midnight[0] >= at_midnight[1] else "discharges")
            + " are at exactly midnight: these are dates without times, so the daytime peak cannot be learned from them. "
            "Use daytime=False, or give columns that hold the time of day"
        )
    clock = {
        "busiest discharge hour": int(ends.dropna().dt.hour.mode().iloc[0]),
        "share of discharges in it": float(ends.dropna().dt.hour.value_counts(normalize=True).iloc[0]),
    }
    hours = pd.date_range(begin, finish, freq="h", inclusive="left").to_numpy()
    days = len(hours) // 24
    weekday = np.asarray(pd.date_range(begin, periods=days, freq="D").day_of_week)
    rises = {}
    for name in [*groups, ALL]:
        rows = np.ones(len(data), dtype=bool) if name == ALL else (data["group"] == name).to_numpy()
        came = np.sort(starts[rows].to_numpy())
        went = np.sort(ends[rows].dropna().to_numpy())
        occupied = (np.searchsorted(came, hours, side="right") - np.searchsorted(went, hours, side="right")).reshape(days, 24)
        rise = occupied.max(axis=1) - occupied[:, 0]
        rises[name] = [rise[weekday == d] for d in range(7)]
    return rises, clock


def _beds_for(occupied: np.ndarray, share: float) -> int:
    """Smallest whole number of beds that is enough on at least ``share`` of nights."""
    return int(np.quantile(occupied.ravel(), share, method="inverted_cdf"))


def _row(name, occupied, cover):
    row = {"group": name}
    for label, share in zip(("core", "escalation"), cover):
        beds = _beds_for(occupied, share)
        row[f"{label} beds"] = beds
        row[f"nights {label} beds are enough"] = round(float(np.mean(occupied <= beds)), 3)
    row["mean occupied"] = round(float(occupied.mean()), 1)
    return row


def _bed_table(by_group, cover):
    total = sum(by_group.values())
    rows = [_row(name, occupied, cover) for name, occupied in by_group.items()] if len(by_group) > 1 else []
    return pd.DataFrame(rows + [_row(ALL, total, cover)]), total


def _resample(data, begin, finish, rng, reach=4):
    """A bootstrap copy of the data: each week replaced by a whole week drawn from within ``reach`` weeks of it."""
    inside = data[data["day"] >= begin]
    week = ((inside["day"] - begin).dt.days // 7).to_numpy()
    weeks = int(np.ceil((finish - begin).days / 7))
    whole = max((finish - begin).days // 7, 1)
    source = np.clip(np.arange(weeks) + rng.integers(-reach, reach + 1, size=weeks), 0, whole - 1)
    order = np.argsort(week, kind="stable")
    edges = np.searchsorted(week[order], np.arange(weeks + 1))
    rows = np.concatenate([order[edges[k] : edges[k + 1]] for k in source])
    moved = np.repeat(7 * (np.arange(weeks) - source), edges[source + 1] - edges[source])
    copy = inside.iloc[rows].copy()
    copy["day"] = copy["day"] + pd.to_timedelta(moved, unit="D")
    # a stay moved later can no longer be seen finishing after the data end
    over = (copy["day"] + pd.to_timedelta(copy["nights"], unit="D") > finish).to_numpy()
    copy["nights"] = np.where(over, (finish - copy["day"]).dt.days, copy["nights"])
    copy["finished"] = copy["finished"].to_numpy() & ~over
    copy = copy[(copy["day"] >= begin) & (copy["day"] < finish)]
    return pd.concat([data[data["day"] < begin], copy], ignore_index=True)


def _keep_what_is_known(copy: _Model, model: _Model) -> None:
    """Make a refitted model agree with the original about everything that is observed and not estimated.

    Who is in hospital today, and how long each has been in, is a fact. A
    refit is a different guess at how patients arrive and how long they stay;
    it must not also be a different guess at today. A stream that the
    reshuffled data happen to lack entirely keeps the original's estimates.
    """
    fitted = {(s.group, s.kind): s for s in copy.streams}
    streams = []
    for original in model.streams:
        stream = fitted.get((original.group, original.kind))
        if stream is None:
            stream = original
        else:
            stream.in_hospital = original.in_hospital
            stream.code = original.code  # the same random numbers as the original, so that the two can be compared
        streams.append(stream)
    copy.streams = streams
    for kind in model.waves:
        copy.waves.setdefault(kind, model.waves[kind])
        copy.surges.setdefault(kind, model.surges[kind])


def _plot(result: Result) -> Chart:
    table = result.table
    total = table[table["group"] == ALL]
    cover = result.headline
    chart = Chart(title="Beds occupied at midnight: simulated", ylabel="beds occupied")
    chart.layers = [
        Layer("band", "9 nights in 10", total["time"], lower=total["low"], upper=total["high"], colour=0),
        Layer("line", "typical night", total["time"], total["median"], colour=0),
    ]
    for position, key in enumerate(k for k in cover if k.startswith(("core beds (", "escalation beds ("))):
        chart.layers.append(Layer("line", key, total["time"], np.full(len(total), cover[key]), colour=1 + position, dashed=True))
    return chart


def beds(
    table: pd.DataFrame,
    start: str = "admitted",
    end: str = "discharged",
    group: str | None = None,
    split: str | None = None,
    horizon: int = 365,
    start_from: str = "steady",
    cover: tuple[float, float] = (0.85, 0.95),
    scenarios: Iterable[Scenario] = (),
    refits: int = 20,
    runs: int = 300,
    seed: int = 0,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
    target_saving: int = 1,
    daytime: bool = False,
) -> Result:
    """Work out how many beds are needed, by simulating admissions and lengths of stay.

    Parameters
    ----------
    table
        One row per inpatient stay. Patients still in hospital have an empty
        ``end``; keep them, because they are disproportionately the long stays.
    start, end
        Names of the admission and discharge columns.
    group
        Column to size beds for separately: a ward type or a specialty.
    split
        Column that separates patients who arrive differently, usually
        emergency against elective. Each value gets its own weekly pattern,
        seasonal wave and surges.
    horizon
        How many nights ahead to simulate.
    start_from
        ``"steady"`` answers a planning question: beds needed over the period
        ahead in a hospital that is already running normally. ``"current"``
        starts from the patients in hospital when the data end, for the next
        few weeks.
    cover
        The share of nights the core and the escalation beds should be enough for.
    scenarios
        ``hospitools.Scenario`` objects to compare with the baseline. Every
        scenario keeps the baseline's simulated patients, adding or leaving
        out only the ones it changes, so differences are the scenario and
        not chance.
    refits
        How many times to refit the model to reshuffled copies of the data,
        to show how far the bed numbers could move because the data are one
        sample of what the hospital can do. On by default, because that
        usually matters more than simulation noise. As a guide: 0 while
        developing (fastest, no range); 20, the default, for a first look;
        100 before relying on a range; 500 or more for a formal report.
    runs
        How many futures to simulate.
    seed
        The same seed gives the same answer.
    period_start, period_end
        The span the table covers. ``period_end`` is exclusive and is when
        the extract was taken: anyone not discharged by then is still in.
    target_saving
        A number of beds worth acting on. For each scenario the result says
        in what share of the refits it saved at least this many.
    daytime
        Also give the beds needed at the busiest hour of the day. Beds are
        simulated at midnight, when a hospital is emptiest; with ``daytime``
        the tool learns from the admission and discharge times in the data
        how far each day's peak rises above its midnight count, and adds
        that. It needs real times of day, and refuses dates on their own.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=200, scale=0.3)
    >>> result = ht.beds(hospital.spells, group="ward_group", split="admission_method",
    ...                  period_start=hospital.start, period_end=hospital.end, runs=50,
    ...                  scenarios=[ht.Scenario("stays 10% shorter", stay=0.9)])
    >>> beds_by_group = result.details["beds"]
    >>> beds_saved = result.details["scenarios"]

    For the next four weeks, starting from the patients in hospital now:

    >>> result = ht.beds(hospital.spells, split="admission_method", start_from="current", horizon=28,
    ...                  period_start=hospital.start, period_end=hospital.end, runs=50)
    """
    if start_from not in ("steady", "current"):
        raise ValueError("start_from must be 'steady' or 'current'")
    horizon = whole_number(horizon, "horizon", minimum=1)
    runs = whole_number(runs, "runs", minimum=10)
    refits = whole_number(refits, "refits", minimum=0)
    target_saving = whole_number(target_saving, "target_saving", minimum=1)
    seed = whole_number(seed, "seed", minimum=0)
    cover = tuple(cover) if isinstance(cover, (list, tuple)) else ()
    if len(cover) != 2 or not 0 < cover[0] < cover[1] < 1:
        raise ValueError("cover must be two shares between 0 and 1, the smaller first, such as (0.85, 0.95)")
    scenarios = check_scenarios(scenarios, "beds", _SUPPORTS)
    asked = {s.name: s for s in scenarios}  # as given: a size may be a range
    scenarios = [s.settled() for s in scenarios]  # the middle of each range, for the main estimate
    flags = sorted({column for s in scenarios for column in s.columns()})

    data, begin, finish, notes, columns_used = _prepare(table, start, end, group, split, flags, period_start, period_end)
    if group:
        refuse_group_called_all(data["group"], group)
    model = _fit(data, begin, finish, flags)
    groups = sorted({s.group for s in model.streams})
    check_scenarios(scenarios, "beds", _SUPPORTS, groups)
    warm = _warm_up(model, scenarios, start_from, horizon)

    remembered: dict = {}
    by_group = _simulate(model, BASELINE, horizon, runs, seed, warm, unchanged=remembered)
    bed_table, total = _bed_table(by_group, cover)
    overall = bed_table.iloc[-1]
    # each count is labelled with the midnight it is taken at, as `occupancy` does: the first simulated
    # day is the day the data end, and its count is taken at the midnight that closes it
    nights = pd.date_range(finish + pd.Timedelta(days=1), periods=horizon, freq="D")
    parts = []
    for name, occupied in ({**by_group, ALL: total} if len(by_group) > 1 else {ALL: total}).items():
        low, median, high = np.quantile(occupied, [0.05, 0.5, 0.95], axis=0)
        parts.append(pd.DataFrame({"group": name, "time": nights, "mean": occupied.mean(axis=0), "low": low, "median": median, "high": high}))
    out = pd.concat(parts, ignore_index=True)

    core_key = f"core beds (enough on {cover[0]:.0%} of nights)"
    escalation_key = f"escalation beds (enough on {cover[1]:.0%} of nights)"
    headline = {
        core_key: int(overall["core beds"]),
        escalation_key: int(overall["escalation beds"]),
        "mean occupied": float(overall["mean occupied"]),
    }
    if len(by_group) > 1:
        headline["core beds if groups cannot share"] = int(bed_table["core beds"].iloc[:-1].sum())
    details = {"beds": bed_table}
    rises = None
    if daytime:
        rises, clock = _daytime_rise(data, begin, finish, list(by_group) if len(by_group) > 1 else [])
        weekday = np.asarray(nights.day_of_week)
        for row, (name, occupied) in enumerate(({**by_group, ALL: total} if len(by_group) > 1 else {ALL: total}).items()):
            # each simulated day gets the rise of a real day of the same weekday, drawn with its own random numbers
            pools = rises[name]
            # drawn by what the group is, not by what it is called; two groups never share a draw
            rng = np.random.default_rng([seed, 41, 0 if name == ALL else model.code_of(group=name)])
            rise = np.stack([rng.choice(pools[d], size=runs) if len(pools[d]) else np.zeros(runs) for d in weekday], axis=1)
            at_peak = occupied + rise
            for label, share in zip(("core", "escalation"), cover):
                bed_table.loc[row, f"{label} beds at the daytime peak"] = _beds_for(at_peak, share)
            bed_table.loc[row, "mean rise from midnight to the peak"] = round(float(np.mean(np.concatenate(pools))), 1)
        for label in ("core", "escalation"):
            bed_table[f"{label} beds at the daytime peak"] = bed_table[f"{label} beds at the daytime peak"].astype(int)
        peak = bed_table.iloc[-1]
        headline["core beds at the daytime peak"] = int(peak["core beds at the daytime peak"])
        headline["escalation beds at the daytime peak"] = int(peak["escalation beds at the daytime peak"])

    stream_rows = []
    for s in model.streams:
        stream_rows.append(
            {
                "group": s.group,
                "split": s.kind,
                "stays": s.stays,
                "admissions per day": round(s.per_day, 2),
                # a group with nothing to learn from has no estimate: leave it empty, never a stand-in number
                "mean nights": round(s.pool.mean, 2) if s.pool.finished.any() or s.history == "admissions" else np.nan,
                "still in hospital": len(s.in_hospital),
                "lengths of stay learned from": {
                    "admissions": "stays that began in the period",
                    "earlier stays": "earlier stays only",
                    "none": "nothing: no stay was seen to end",
                }[s.history],
                "finished stays": int(s.pool.finished.sum()),
                "kept in a bed throughout": int(_no_evidence(s).sum()) if start_from == "current" else 0,
            }
        )
    details["streams"] = pd.DataFrame(stream_rows)

    if scenarios:
        rows = []
        for scenario in [BASELINE, *scenarios]:
            table_s, _ = _bed_table(_simulate(model, scenario, horizon, runs, seed, warm, unchanged=remembered), cover)
            table_s.insert(0, "scenario", scenario.name)
            rows.append(table_s)
        compared = pd.concat(rows, ignore_index=True)
        base = compared[compared["scenario"] == "baseline"].set_index("group")
        compared["core beds saved"] = compared["group"].map(base["core beds"]).to_numpy() - compared["core beds"]
        compared["escalation beds saved"] = compared["group"].map(base["escalation beds"]).to_numpy() - compared["escalation beds"]
        details["scenarios"] = compared
        details["scenario definitions"] = describe(list(asked.values()))

    usable, one_sided, settled = 0, [], None
    apart: list[float] = []  # how far each saving lies outside its own range, in beds
    wrong_way: set[str] = set()  # scenarios whose saving has a sign it cannot have
    if scenarios:
        compared = details["scenarios"]
        for s in scenarios:
            rows = compared[compared["scenario"] == s.name]
            base = compared[compared["scenario"] == "baseline"].set_index("group").loc[rows["group"]]
            gained = np.concatenate(
                [rows[f"{f} saved"].to_numpy(dtype=float) for f in ("core beds", "escalation beds")]
                + [base["mean occupied"].to_numpy() - rows["mean occupied"].to_numpy()]
            )
            if (_direction(asked[s.name]) == "frees beds" and (gained < 0).any()) or (_direction(asked[s.name]) == "costs beds" and (gained > 0).any()):
                wrong_way.add(s.name)
    if refits:
        # Each refit is compared with the original data simulated in exactly the same way: the same random
        # numbers and the same number of runs. What is left when one is taken from the other is the effect of
        # the data being different, with most of the simulation noise cancelled. The range is the bed number
        # plus the spread of those differences.
        figures = ["core beds", "escalation beds"]
        refit_runs = max(runs // 6, 30)

        def refit_beds(fitted, level, scenario, seen):
            warm_here = _warm_up(fitted, scenarios, start_from, horizon)
            simulated = _simulate(fitted, scenario, horizon, refit_runs, seed + 1000, warm_here, level, unchanged=seen)
            return _bed_table(simulated, cover)[0].set_index("group")[figures]

        def refit_all(fitted, level, sized):
            # the bed numbers for this model, and the beds each scenario saves on it: the same model and the same
            # random numbers, with and without the scenario
            seen: dict = {}
            without = refit_beds(fitted, level, BASELINE, seen)
            return without, {s.name: without - refit_beds(fitted, level, s, seen) for s in sized}

        like_for_like = refit_beds(model, None, BASELINE, {})
        moved, savings_as_found = [], {s.name: [] for s in scenarios}
        for b in range(refits):
            rng = np.random.default_rng([seed, 31, b])
            try:
                copy = _fit(_resample(data, begin, finish, rng), begin, finish, flags)
            except ColumnError:
                continue  # a reshuffled copy with no admissions at all: nothing can be fitted to it
            _keep_what_is_known(copy, model)
            # reshuffling nearby weeks cannot show that the whole period ran busy or quiet, so add that
            level = {}
            for kind, (persistence, sd) in model.surges.items():
                lags = np.arange(1, (finish - begin).days)
                spread = sd * np.sqrt((1 + 2 * np.sum((1 - lags / len(lags)) * persistence**lags)) / (len(lags) + 1))
                drawn = np.random.default_rng([seed, 43, b, model.code_of(kind=kind)])  # its own, whatever the others are called
                level[kind] = float(np.exp(drawn.normal(0, spread) - spread**2 / 2)) if sd > 0 else 1.0
            # a scenario whose size was given as a range has its size drawn afresh for this refit
            without, saved_here = refit_all(copy, level, [s.settled([seed, 37, b]) for s in asked.values()])
            moved.append(without - like_for_like)
            for name, saved in saved_here.items():
                savings_as_found[name].append(saved)
        usable = len(moved)
        if usable >= max(_MIN_REFITS, (refits + 1) // 2):
            order = bed_table["group"].to_numpy()
            point = bed_table.set_index("group")

            def ends(differences, which=slice(None)):
                """Middle 95% of how far the refits moved, for each group and figure."""
                stacked = pd.concat(differences[which], keys=range(len(differences[which])), names=["copy"]).reset_index()
                return stacked.groupby("group", sort=False)[figures].quantile([0.025, 0.975]).unstack().reindex(order)

            spread = ends(moved)
            ranges = pd.DataFrame({"group": order})
            for figure in figures:
                low, high = spread[(figure, 0.025)].to_numpy(), spread[(figure, 0.975)].to_numpy()
                ranges[f"{figure} low"] = np.round(point[figure].to_numpy() + low).astype(int)
                ranges[f"{figure} high"] = np.round(point[figure].to_numpy() + high).astype(int)
                if usable >= 10 and (low[-1] > 0 or high[-1] < 0):  # nearly every refit moved the same way
                    one_sided.append(figure)
            if usable >= 8:
                # How settled are the ranges? Work them out again from each half of the refits and see how far
                # the ends move. If the halves disagree, more refits are needed before the ranges mean much.
                first, second = ends(moved, slice(0, None, 2)), ends(moved, slice(1, None, 2))
                settled = int(np.ceil(np.abs(first.iloc[-1].to_numpy() - second.iloc[-1].to_numpy()).max()))
                ranges["ends move between halves of the refits"] = np.ceil(
                    np.abs(first.to_numpy() - second.to_numpy()).max(axis=1)
                ).astype(int)
            details["ranges"] = ranges
            whole = ranges.iloc[-1]
            headline["core beds range from refitting"] = f"{whole['core beds low']} to {whole['core beds high']}"
            headline["escalation beds range from refitting"] = f"{whole['escalation beds low']} to {whole['escalation beds high']}"

            if scenarios:
                # What each scenario saves has a range too, and it is simply the middle 95% of what the scenario
                # saved in each refit. A refit's saving is already a like-for-like difference (the same model and
                # the same patients, with and without the change), so nothing is taken from it or added to it.
                # Moving the refits to centre on the main estimate, as is done for the bed numbers above, was
                # tried and is wrong here: the two estimates it compares differ by whole beds through chance
                # alone, and the shift can report a saving that no refit, and no hospital, could show.
                compared = details["scenarios"]
                must = {name: _direction(s) for name, s in asked.items()}
                for figure in figures:
                    saved = figure + " saved"
                    low, high, counted = [], [], []
                    for name, group_name, value in zip(compared["scenario"], compared["group"], compared[saved]):
                        if name == "baseline":
                            low.append(np.nan), high.append(np.nan), counted.append(np.nan)
                            continue
                        found = np.array([d.loc[group_name, figure] for d in savings_as_found[name]], dtype=float)
                        bottom, top = np.quantile(found, [0.025, 0.975])
                        low.append(np.round(bottom)), high.append(np.round(top))
                        counted.append(float(np.mean(found >= target_saving)))
                        apart.append(max(low[-1] - value, value - high[-1], 0))
                        if (must[name] == "frees beds" and (found < 0).any()) or (must[name] == "costs beds" and (found > 0).any()):
                            wrong_way.add(name)
                    compared[f"{saved} low"], compared[f"{saved} high"] = low, high
                    compared[f"refits saving at least {target_saving} {figure}"] = np.round(counted, 2)

    unit_days = (finish - begin).days
    assumptions = [
        f"Fitted to stays starting from {begin:%Y-%m-%d} up to {finish:%Y-%m-%d} ({unit_days} days), "
        f"and simulated for the {horizon} nights from {finish:%Y-%m-%d}, {runs} times.",
        "Beds are counted at midnight, and each row's time is that midnight: a patient admitted on Monday and "
        "discharged on Tuesday is counted at 00:00 on Tuesday. A patient admitted and discharged on the same day "
        "never appears, and daytime peaks will be higher than these numbers"
        + (" (see the beds at the daytime peak)." if daytime else ": pass daytime=True for the beds needed at the busiest hour."),
        "The future is assumed to look like the data: the same admission rates, weekly pattern and mix of stays. "
        "Add a Scenario for growth or shorter stays.",
        "Lengths of stay are resampled from the data, not fitted to a curve, so long stays count in full. "
        "Patients still in hospital are used too, as stays known only to be at least as long as they are so far.",
        "Beds are assumed always available: nobody is turned away or waits for one, so this is demand for beds, "
        "not what a full hospital would record.",
    ]
    if daytime:
        assumptions += [
            "The beds at the daytime peak are the simulated midnight count plus the rise to that day's busiest hour. The "
            "rise is taken from the data: for every day in the period, the highest count on the hour less the count at "
            "the midnight that began the day, using the admission and discharge times as recorded. Each simulated day is "
            "given the rise of a real day of the same weekday. Patients in and out within a day are in it.",
            f"Each daytime figure belongs to the day that its midnight begins. The first count is at 00:00 on {nights[0]:%Y-%m-%d}, "
            f"which closes the day the data end, so the first daytime peak is for {nights[0]:%A} {nights[0]:%Y-%m-%d} and uses "
            f"the rise seen on {nights[0]:%A}s. The day the data end has no daytime figure.",
            "The rise is only as good as the times. A discharge time entered when the paperwork was done, hours after the "
            "bed emptied, makes the peak look higher than it was. The rise is also taken to be the same whatever a "
            "scenario does and however full the hospital is, so scenario savings are counted at midnight only, and the "
            "daytime figures have no range from refitting.",
        ]
    if start_from == "steady":
        assumptions.append(
            f"The simulation runs for {warm} nights first, so the hospital starts full, long stays included"
            + (" (the longest stay in the data, so nobody is missed)." if warm < _WARMUP else ".")
        )
    else:
        assumptions.append(
            f"The simulation starts from the {sum(len(s.in_hospital) for s in model.streams)} patients in hospital when "
            "the data end. Each is given a whole stay at least as long as theirs so far."
        )
        unknown = int(sum(_no_evidence(s).sum() for s in model.streams))
        if unknown:
            assumptions.append(
                f"{unknown} of them have already stayed longer than all but a handful of finished stays (fewer than "
                f"{_MIN_EVIDENCE} were as long), so nothing reliable says when they will leave. They are kept in a bed for "
                "the whole period, which errs towards needing more beds, and no scenario shortens their stays: "
                "the saving from shortening a stay of unknown length cannot be estimated."
            )
    if unit_days < 365:
        assumptions.append("Less than a year of data, so no seasonal wave could be estimated.")
    else:
        peaks = []
        for kind, (a, b) in model.waves.items():
            peak = pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=int(round((np.arctan2(b, a) / (2 * np.pi) * 365.25) % 365.25)) - 1)
            peaks.append(f"{kind + ': ' if split else ''}{np.hypot(a, b):.0%} above average around {peak.day} {peak:%B}")
        assumptions.append("Seasonal wave in admissions: " + "; ".join(peaks) + ".")
    surging = {kind: sd for kind, (_, sd) in model.surges.items() if sd > 0}
    if surging:
        assumptions.append(
            "Admissions run busy and quiet in spells beyond what chance explains ("
            + "; ".join(f"{kind + ': ' if split else ''}typically {sd:.0%} either way" for kind, sd in surging.items())
            + "), and the simulation includes that."
        )
    if "ranges" in details:
        assumptions.append(
            f"The ranges come from refitting the whole model {usable} times to copies of the data with nearby weeks "
            "swapped around, and show how far the bed numbers could move because the data are one sample of what the "
            "hospital can do. Each refit is compared with the original data simulated on the same random numbers, "
            "and a range is the bed number plus the middle 95% of those differences. Comparing like with like "
            "cancels most of the simulation noise, though not all of it. The ranges do not cover the method being "
            "wrong for this hospital: only checking against real occupancy can show that."
        )
        if usable < 100:
            assumptions.append(
                f"With {usable} refits, each end of a range rests on the one or two most extreme refits, so it is a "
                "rough guide. Use refits=100 before relying on a range, and 500 or more for a formal report."
            )
        if settled is not None:
            assumptions.append(
                f"Worked out again from each half of the refits, the ends of the whole-hospital ranges differ by up to "
                f"{settled} bed{'s' if settled != 1 else ''}. That is how settled the ranges are."
            )
        if scenarios:
            assumptions.append(
                "Each scenario's saving has a range of its own. On every refit the hospital is simulated with and "
                "without the scenario on the same patients, so the range is for the saving itself and is not "
                "the gap between two separate ranges, which would be far wider. The range is the middle 95% of what "
                "the scenario saved in each refit, exactly as the refits came out, and the share of refits saving at "
                f"least {target_saving} bed{'s' if target_saving != 1 else ''} is a plain count of them. The refits use "
                "fewer runs than the main estimate, so a saving can sit a bed outside its own range by chance. "
                + (
                    "Where a scenario's size was given as a range, the main estimate uses the middle of it and each refit "
                    "draws its own value, every value in the range equally likely: the saving's range then includes not "
                    "knowing how big the change will be, as far as the range you gave is right. A size given as one "
                    "number is taken as exactly that."
                    if any(s.uncertain for s in asked.values())
                    else "All of it takes as given that the scenario does exactly what it says: whether stays really can "
                    "be made 10% shorter is not something the data can answer. Give the size as a range, such as "
                    "stay=(0.85, 0.95), to include not knowing it."
                )
            )
        if start_from == "current":
            assumptions.append(
                "The patients in hospital today, and how long each has been in, are known and are the same in every "
                "refit. What is refitted is how patients arrive and how long stays last."
            )
    elif refits:
        assumptions.append(
            f"No range is given for the bed numbers: only {usable} of {refits} reshuffled copies of the data could be "
            "fitted, which is too few. This happens when admissions are concentrated in a few weeks."
        )
    else:
        assumptions.append(
            "No range is given for the bed numbers, because refits=0. The data are one sample of what the hospital "
            "can do, which usually matters more than simulation noise: leave refits on to measure it."
        )

    assumptions += notes["columns"]
    if notes["after_end"]:
        assumptions.append(f"{notes['after_end']} stays start on or after {finish:%Y-%m-%d}, the end of the period, and were left out.")
    if notes["discharged_later"]:
        assumptions.append(
            f"{notes['discharged_later']} stays have a discharge on or after {finish:%Y-%m-%d}, the end of the period. They are treated as "
            "still in hospital then, as they were: nothing after the end of the period is used."
        )
    for flag, empty in notes["unflagged"].items():
        assumptions.append(f"{empty} rows have no value in {flag!r} and are treated as not flagged.")

    thin = [f"{s.group}/{s.kind}" if split else s.group for s in model.streams if 0 < s.stays < _MIN_STAYS]
    checks = [
        Check(
            "every stream has enough stays",
            not thin,
            f"smallest stream has {min(s.stays for s in model.streams if s.stays)} stays"
            + (f"; fewer than {_MIN_STAYS} in: {', '.join(thin)}. Combine small groups" if thin else ""),
        )
    ]
    if daytime:
        checks.append(
            Check(
                "discharge times are spread through the day",
                clock["share of discharges in it"] <= 0.4,
                f"the busiest hour for discharges is {clock['busiest discharge hour']:02d}:00, with {clock['share of discharges in it']:.0%} of them"
                + (
                    ""
                    if clock["share of discharges in it"] <= 0.4
                    else ". So many in one hour suggests times entered in batches and not when beds emptied: the daytime "
                    "peak built on them is not to be trusted"
                ),
            )
        )
    if "ranges" in details:
        checks.append(
            Check(
                "the bed numbers sit inside their own ranges",
                not one_sided,
                "the refits moved both ways from the answer"
                if not one_sided
                else f"nearly every refit gave {' and '.join(one_sided)} on the same side of the answer, so the range "
                "does not contain it. Reshuffling the data is shifting the answer as well as spreading it: "
                "treat both the number and the range with care, and try more runs and more refits",
            )
        )
    if any(_direction(s) for s in asked.values()):
        checks.append(
            Check(
                "every saving goes the way it must",
                not wrong_way,
                "a change that only takes patients or nights away never cost a bed, and one that only adds them never "
                "saved one, in the main estimate or in any refit"
                if not wrong_way
                else f"{', '.join(sorted(wrong_way))}: a saving has a sign that the change cannot produce. This is a fault "
                "in hospitools and not in your data: do not use these savings, and please report it",
            )
        )
    if apart:
        checks.append(
            Check(
                "each saving agrees with its own range",
                bool(max(apart) <= 1),
                "every saving lies inside its range"
                if max(apart) == 0
                else f"{sum(a > 0 for a in apart)} of {len(apart)} savings lie outside their ranges, by up to {max(apart):.0f} "
                f"bed{'s' if max(apart) != 1 else ''}"
                + (
                    ": the refits use fewer runs than the main estimate, and one bed is within what chance does"
                    if max(apart) <= 1
                    else ". The main estimate and the refits disagree by more than chance should allow: use more runs"
                ),
            )
        )
    if settled is not None and usable >= 50:
        allowed = max(2, int(round(0.01 * float(overall["core beds"]))))
        checks.append(
            Check(
                "the ranges are settled",
                settled <= allowed,
                f"the ends of the ranges move by up to {settled} bed{'s' if settled != 1 else ''} between two halves of the refits"
                + ("" if settled <= allowed else f", more than the {allowed} allowed for. Use more refits"),
            )
        )
    lone = [s for s in model.streams if s.history != "admissions"]
    if lone:
        described = []
        for s in lone:
            where = f"{s.group}/{s.kind}" if split and group else (s.kind if split else s.group)
            kept = int(_no_evidence(s).sum())
            if kept == len(s.in_hospital):
                learned = "nothing reliable is known about how long they will stay, so they are kept in a bed throughout"
            else:
                learned = (
                    "lengths of stay are taken from earlier stays there, which are few and run long; "
                    f"{kept} have already stayed longer than those can speak for and are kept in a bed throughout"
                )
            described.append(f"{len(s.in_hospital)} in {where!r} ({learned})")
        checks.append(
            Check(
                "every group with patients in hospital admitted someone during the period",
                False,
                "patients in hospital whose group admitted nobody during the period: " + "; ".join(described)
                + (". They are counted when starting from today. " if start_from == "current" else ". ")
                + "No new admissions are simulated for these groups, so a planning-year answer leaves them out",
            )
        )
    if refits:
        checks.append(
            Check(
                "a range could be given for the bed numbers",
                "ranges" in details,
                f"{usable} of {refits} reshuffled copies of the data could be fitted"
                + ("" if "ranges" in details else ", which is too few to give a range. The bed numbers stand without one"),
            )
        )
    for label, column, missing in (("group", group, notes["ungrouped"]), ("split", split, notes["unsplit"])):
        if column:
            checks.append(
                Check(
                    f"every stay has a {label}",
                    missing == 0,
                    f"{missing} stays have no {column!r}. They are kept under {MISSING_GROUP!r} so that the total stays right"
                    if missing
                    else "",
                )
            )
    copied = copied_rows_check(table, columns_used)
    if copied:
        checks.append(copied)
    inside = data[data["day"] >= begin]
    days_all = (inside["day"] - begin).dt.days.to_numpy()
    early = np.mean(days_all < unit_days * 0.1) / 0.1 if len(days_all) else 1.0
    if period_start is None:
        checks.append(
            Check(
                "admissions are spread evenly from the first row",
                early >= 0.6,
                f"the first tenth of the period has {early:.0%} of its share of admissions"
                + (". The table may hold stays from before the period: pass period_start" if early < 0.6 else ""),
            )
        )
    if start_from == "steady" and unit_days >= 120:
        # compare with what the data themselves show, once stays from before the period have mostly gone
        skip = 60
        check_days = pd.date_range(begin + pd.Timedelta(days=skip), finish - pd.Timedelta(days=1), freq="D")
        admitted = np.sort(data["day"].to_numpy())
        left = np.sort((data["day"] + pd.to_timedelta(data["nights"], unit="D")).where(data["finished"]).dropna().to_numpy())
        seen = np.searchsorted(admitted, check_days.to_numpy(), side="right") - np.searchsorted(left, check_days.to_numpy(), side="right")
        ratio = float(overall["mean occupied"]) / max(float(seen.mean()), 1e-9)
        checks.append(
            Check(
                "simulation matches occupancy in the data",
                abs(ratio - 1) <= 0.07,
                f"simulated mean {overall['mean occupied']:.0f} against {seen.mean():.0f} seen in the data "
                f"(from day {skip}; a season the forecast period does not share can explain a small gap)",
            )
        )
    if start_from == "current":
        checks.append(
            Check(
                "there are patients in hospital to start from",
                any(len(s.in_hospital) for s in model.streams),
                "no row has an empty end, so the simulation would start from an empty hospital" if not any(len(s.in_hospital) for s in model.streams) else f"{sum(len(s.in_hospital) for s in model.streams)} patients in hospital",
            )
        )
    settings = record_settings(
        "beds", table, {"start": start, "end": end, "group": group, "split": split},
        horizon=horizon, start_from=start_from, cover=cover, scenarios=[s.name for s in scenarios],
        **{f"scenario size drawn from a range: {name}": True for name, s in asked.items() if s.uncertain},
        refits=refits, refits_usable=usable, target_saving=target_saving, daytime=daytime, runs=runs, runs_in_each_refit=max(runs // 6, 30) if refits else None,
        seed=seed, period_start=begin, period_end=finish, nights_simulated_first=warm,
    )
    return Result("beds", headline, out, assumptions, checks, details=details, settings=settings, _plotter=_plot)
