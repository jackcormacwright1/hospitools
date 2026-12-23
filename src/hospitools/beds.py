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

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hospitools.charts import Chart, Layer
from hospitools.columns import (
    MISSING_GROUP,
    ColumnError,
    as_flags,
    as_moment,
    copied_rows_check,
    label_groups,
    resolve_columns,
    whole_number,
)
from hospitools.results import Check, Result

_WARMUP = 365  # nights simulated before the period, so that long-stay patients are in place
_MIN_STAYS = 30
ALL = "all"


@dataclass(frozen=True)
class Scenario:
    """A change to demand, applied to individual simulated patients.

    Parameters
    ----------
    name
        What to call it in the output.
    admissions
        Multiplies admissions: 1.03 is 3% more.
    stay
        Multiplies the average stay: 0.9 is stays 10% shorter. A stay cannot
        fall below one night, so longer stays shorten a little more to make
        the average come out right.
    divert
        Patients who would no longer be admitted: ``{"sdec_eligible": 0.5}``
        removes half the admissions where the column ``sdec_eligible`` is true.
    long_stay
        ``(threshold, target, share)``: of stays of ``threshold`` nights or
        more, ``share`` are cut to ``target`` nights.
    groups
        Apply the change to these groups only. Leave out for all of them.
    """

    name: str
    admissions: float = 1.0
    stay: float = 1.0
    divert: Mapping[str, float] = field(default_factory=dict)
    long_stay: tuple[int, int, float] | None = None
    groups: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.admissions < 0 or self.stay <= 0:
            raise ValueError("admissions cannot be negative and stay must be positive")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a scenario needs a name")
        if self.name.strip().lower() == "baseline":
            raise ValueError("'baseline' is the name of the unchanged case every scenario is compared with: choose another")
        if any(not 0 <= share <= 1 for share in self.divert.values()):
            raise ValueError("each divert share must be between 0 and 1")
        if self.long_stay is not None:
            if len(self.long_stay) != 3:
                raise ValueError("long_stay must be (threshold, target, share), such as (21, 14, 0.5)")
            threshold, target, share = self.long_stay
            if not 1 <= target <= threshold:
                raise ValueError("long_stay needs a target of at least 1 night and no more than the threshold")
            if not 0 <= share <= 1:
                raise ValueError("the long_stay share must be between 0 and 1")
        if self.groups is not None and isinstance(self.groups, str):
            object.__setattr__(self, "groups", (self.groups,))


_BASELINE = Scenario("unchanged")
object.__setattr__(_BASELINE, "name", "baseline")  # the one scenario allowed this name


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

    @property
    def mean(self) -> float:
        return float(np.sum(self.weights * self.nights))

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


def _sample(pool: _Pool, index: np.ndarray, scenario: Scenario, applies: bool, rng) -> np.ndarray:
    """Nights for each resampled stay, with the scenario applied patient by patient. 0 means no night in a bed."""
    stays = pool.nights[index].astype(float)
    if not applies:
        return stays.astype(np.int64)
    if scenario.stay != 1.0:
        stretch = pool.stretch_for(scenario.stay)
        overnight = stays >= 1
        stays = np.where(overnight, np.maximum(np.ceil((stays - rng.random(len(stays))) * stretch), 1), 0.0)
    if scenario.long_stay is not None:
        threshold, target, share = scenario.long_stay
        cut = (stays >= threshold) & (rng.random(len(stays)) < share)
        stays = np.where(cut, np.minimum(stays, target), stays)
    for column, share in scenario.divert.items():
        stays = np.where(pool.flags[column][index] & (rng.random(len(stays)) < share), 0.0, stays)
    return stays.astype(np.int64)


# ---- admissions ------------------------------------------------------------------------------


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
    x = np.empty((runs, days))
    x[:, 0] = rng.normal(0, sd, runs)
    steps = rng.normal(0, sd * np.sqrt(1 - persistence**2), (runs, days))
    for t in range(1, days):
        x[:, t] = persistence * x[:, t - 1] + steps[:, t]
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


@dataclass
class _Model:
    streams: list[_Stream]
    waves: dict[str, tuple[float, float]]
    surges: dict[str, tuple[float, float]]
    start: pd.Timestamp
    end: pd.Timestamp


def _prepare(table, start, end, group, split, flags, period_start, period_end):
    roles = ["start", "end"] + (["group"] if group else []) + (["split"] if split else []) + list(flags)
    mapping = {"start": start, "end": end} | ({"group": group} if group else {}) | ({"split": split} if split else {})
    data = resolve_columns(table, roles, mapping | {f: f for f in flags}, datetimes=["start", "end"])
    if data.empty:
        raise ColumnError("the table has no rows")
    if data["start"].isna().any():
        raise ColumnError(f"{int(data['start'].isna().sum())} rows have no {start!r}. Remove them or fill them in")
    notes = {"ungrouped": 0, "unsplit": 0, "unflagged": {}, "columns": data.attrs.get("notes", [])}
    for flag in flags:
        data[flag], empty = as_flags(data[flag], flag)
        if empty:
            notes["unflagged"][flag] = empty
    if (data["end"] < data["start"]).any():
        raise ColumnError(f"{int((data['end'] < data['start']).sum())} rows end before they start")
    first = data["start"].min().normalize()
    last = max(data["start"].max(), data["end"].max()).normalize() + pd.Timedelta(days=1)
    begin = as_moment(period_start, "period_start").normalize() if period_start is not None else first
    finish = as_moment(period_end, "period_end").normalize() if period_end is not None else last
    if finish <= begin:
        raise ColumnError("period_end must be after period_start")
    notes["after_end"] = int((data["start"] >= finish).sum())
    data = data[data["start"] < finish].copy()
    if group:
        data["group"], notes["ungrouped"] = label_groups(data["group"])
    else:
        data["group"] = ALL
    if split:
        data["kind"], notes["unsplit"] = label_groups(data["split"])
    else:
        data["kind"] = ALL
    data["day"] = data["start"].dt.normalize()
    data["finished"] = data["end"].notna() & (data["end"] < finish)
    out_day = data["end"].dt.normalize().where(data["finished"], finish)
    data["nights"] = (out_day - data["day"]).dt.days
    # the same stays in a different row order must give the same simulation for the same seed
    data = data.sort_values(["day", "nights", "finished", "group", "kind", *flags], kind="stable", ignore_index=True)
    return data, begin, finish, notes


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
        pool = _Pool(nights[use], weights[use] / weights[use].sum(), {f: part[f].to_numpy()[use] for f in flags})
        still = data[(data["group"] == group) & (data["kind"] == kind) & ~data["finished"]]
        streams.append(_Stream(group, kind, len(part) / days, weekday, pool, still["nights"].to_numpy(), len(part)))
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


def _simulate(model: _Model, scenario: Scenario, horizon, runs, seed, start_from, level=None):
    """Simulated midnight occupancy for each group: {group: array of shape (runs, horizon)}."""
    warm = _WARMUP if start_from == "steady" else 0
    days = warm + horizon
    dates = pd.date_range(model.end - pd.Timedelta(days=warm), periods=days, freq="D")
    paths = {}
    for k, (kind, (persistence, sd)) in enumerate(sorted(model.surges.items())):
        paths[kind] = _surge_paths(runs, days, persistence, sd, np.random.default_rng([seed, 999, k]))
    out: dict[str, np.ndarray] = {}
    for i, stream in enumerate(model.streams):
        rng = np.random.default_rng([seed, i])
        applies = scenario.groups is None or stream.group in scenario.groups
        rate = stream.per_day * stream.weekday[dates.day_of_week] * _wave(dates, model.waves[stream.kind])
        rate = rate * (scenario.admissions if applies else 1.0) * (1.0 if level is None else level.get(stream.kind, 1.0))
        mean = np.broadcast_to(np.clip(rate, 0, None), (runs, days))
        if paths[stream.kind] is not None:
            mean = mean * paths[stream.kind]
        counts = rng.poisson(mean)
        run, day = np.divmod(np.repeat(np.arange(runs * days), counts.ravel()), days)
        # pick a stay for each admission in proportion to its weight (quicker than numpy's weighted choice)
        ladder = np.cumsum(stream.pool.weights)
        index = np.minimum(np.searchsorted(ladder, rng.random(len(run), dtype=np.float32) * ladder[-1], side="right"), len(ladder) - 1)
        stays = _sample(stream.pool, index, scenario, applies, rng)
        if start_from == "current" and len(stream.in_hospital):
            # patients already in a bed: draw a whole stay at least as long as theirs so far, and keep what is left
            so_far = np.tile(stream.in_hospital, runs)
            order = np.argsort(stream.pool.nights, kind="stable")
            sorted_nights = stream.pool.nights[order]
            cumulative = np.concatenate([[0.0], np.cumsum(stream.pool.weights[order])])
            below = cumulative[np.searchsorted(sorted_nights, so_far, side="left")]
            draw = below + rng.random(len(so_far)) * (1 - below)
            pick = np.minimum(np.searchsorted(cumulative, draw, side="right") - 1, len(order) - 1)
            whole = np.where(below >= 1 - 1e-12, so_far + 1, sorted_nights[np.maximum(pick, 0)])
            left = np.maximum(whole - so_far, 0)
            if applies and scenario.stay != 1.0:
                left = np.where(left > 0, np.maximum(np.round(left * scenario.stay), 1), 0)
            run = np.concatenate([run, np.repeat(np.arange(runs), len(stream.in_hospital))])
            day = np.concatenate([day, np.zeros(len(so_far), dtype=np.int64)])
            stays = np.concatenate([stays, left.astype(np.int64)])
        occupied = _census(run, day, stays, runs, days)[:, warm:]
        out[stream.group] = out.get(stream.group, 0) + occupied
    return out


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
    refits: int = 0,
    runs: int = 300,
    seed: int = 0,
    period_start: str | pd.Timestamp | None = None,
    period_end: str | pd.Timestamp | None = None,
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
        scenario sees the same simulated arrivals, so differences are the
        scenario and not chance.
    refits
        How many times to refit the model to reshuffled copies of the data,
        to show how far the bed numbers could move because the data are one
        sample of what the hospital can do. 30 is a reasonable number; 0
        (the default) skips it.
    runs
        How many futures to simulate.
    seed
        The same seed gives the same answer.
    period_start, period_end
        The span the table covers. ``period_end`` is exclusive and is when
        the extract was taken: anyone not discharged by then is still in.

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
    seed = whole_number(seed, "seed", minimum=0)
    cover = tuple(cover) if isinstance(cover, (list, tuple)) else ()
    if len(cover) != 2 or not 0 < cover[0] < cover[1] < 1:
        raise ValueError("cover must be two shares between 0 and 1, the smaller first, such as (0.85, 0.95)")
    scenarios = list(scenarios)
    if any(not isinstance(s, Scenario) for s in scenarios):
        raise ValueError("scenarios must be hospitools.Scenario objects")
    names = [s.name for s in scenarios]
    if len(set(names)) < len(names):
        raise ValueError(f"two scenarios share a name: {sorted({n for n in names if names.count(n) > 1})}")
    flags = sorted({column for s in scenarios for column in s.divert})

    data, begin, finish, notes = _prepare(table, start, end, group, split, flags, period_start, period_end)
    model = _fit(data, begin, finish, flags)
    groups = sorted({s.group for s in model.streams})
    for s in scenarios:
        unknown = sorted(set(s.groups or ()) - set(groups))
        if unknown:
            raise ValueError(f"scenario {s.name!r} names groups that are not in the data: {unknown}")

    by_group = _simulate(model, _BASELINE, horizon, runs, seed, start_from)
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

    stream_rows = []
    for s in model.streams:
        stream_rows.append(
            {
                "group": s.group,
                "split": s.kind,
                "stays": s.stays,
                "admissions per day": round(s.per_day, 2),
                "mean nights": round(s.pool.mean, 2),
                "still in hospital": len(s.in_hospital),
            }
        )
    details["streams"] = pd.DataFrame(stream_rows)

    if scenarios:
        rows = []
        for scenario in [_BASELINE, *scenarios]:
            table_s, _ = _bed_table(_simulate(model, scenario, horizon, runs, seed, start_from), cover)
            table_s.insert(0, "scenario", scenario.name)
            rows.append(table_s)
        compared = pd.concat(rows, ignore_index=True)
        base = compared[compared["scenario"] == "baseline"].set_index("group")
        compared["core beds saved"] = compared["group"].map(base["core beds"]).to_numpy() - compared["core beds"]
        compared["escalation beds saved"] = compared["group"].map(base["escalation beds"]).to_numpy() - compared["escalation beds"]
        details["scenarios"] = compared

    if refits:
        draws = []
        for b in range(refits):
            rng = np.random.default_rng([seed, 31, b])
            copy = _fit(_resample(data, begin, finish, rng), begin, finish, flags)
            # reshuffling nearby weeks cannot show that the whole period ran busy or quiet, so add that
            level = {}
            for kind, (persistence, sd) in model.surges.items():
                lags = np.arange(1, (finish - begin).days)
                spread = sd * np.sqrt((1 + 2 * np.sum((1 - lags / len(lags)) * persistence**lags)) / (len(lags) + 1))
                level[kind] = float(np.exp(rng.normal(0, spread) - spread**2 / 2)) if sd > 0 else 1.0
            refit_table, _ = _bed_table(_simulate(copy, _BASELINE, horizon, max(runs // 3, 50), seed + 1000 + b, start_from, level), cover)
            draws.append(refit_table.set_index("group")[["core beds", "escalation beds"]])
        stacked = pd.concat(draws, keys=range(refits), names=["copy"]).reset_index()
        ranges = stacked.groupby("group", sort=False)[["core beds", "escalation beds"]].quantile([0.025, 0.975]).unstack()
        ranges.columns = [f"{name} {'low' if q < 0.5 else 'high'}" for name, q in ranges.columns]
        ranges = ranges.round().astype(int).reindex(bed_table["group"]).reset_index()
        details["ranges"] = ranges
        whole = ranges.iloc[-1]
        headline["core beds range from refitting"] = f"{whole['core beds low']} to {whole['core beds high']}"

    unit_days = (finish - begin).days
    assumptions = [
        f"Fitted to stays starting from {begin:%Y-%m-%d} up to {finish:%Y-%m-%d} ({unit_days} days), "
        f"and simulated for the {horizon} nights from {finish:%Y-%m-%d}, {runs} times.",
        "Beds are counted at midnight, and each row's time is that midnight: a patient admitted on Monday and "
        "discharged on Tuesday is counted at 00:00 on Tuesday. A patient admitted and discharged on the same day "
        "never appears, and daytime peaks will be higher than these numbers.",
        "The future is assumed to look like the data: the same admission rates, weekly pattern and mix of stays. "
        "Add a Scenario for growth or shorter stays.",
        "Lengths of stay are resampled from the data, not fitted to a curve, so long stays count in full. "
        "Patients still in hospital are used too, as stays known only to be at least as long as they are so far.",
        "Beds are assumed always available: nobody is turned away or waits for one, so this is demand for beds, "
        "not what a full hospital would record.",
    ]
    if start_from == "steady":
        assumptions.append(f"The simulation runs for {_WARMUP} nights first, so the hospital starts full, long stays included.")
    else:
        assumptions.append(
            f"The simulation starts from the {sum(len(s.in_hospital) for s in model.streams)} patients in hospital when "
            "the data end. Each is given a whole stay at least as long as theirs so far."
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
    if not refits:
        assumptions.append(
            "No range is given for the bed numbers. The data are one sample of what the hospital can do, "
            "which usually matters more than simulation noise: pass refits=30 to measure it."
        )

    assumptions += notes["columns"]
    if notes["after_end"]:
        assumptions.append(f"{notes['after_end']} stays start on or after {finish:%Y-%m-%d}, the end of the period, and were left out.")
    for flag, empty in notes["unflagged"].items():
        assumptions.append(f"{empty} rows have no value in {flag!r} and are treated as not flagged.")

    thin = [f"{s.group}/{s.kind}" if split else s.group for s in model.streams if s.stays < _MIN_STAYS]
    checks = [
        Check(
            "every stream has enough stays",
            not thin,
            f"smallest stream has {min(s.stays for s in model.streams)} stays"
            + (f"; fewer than {_MIN_STAYS} in: {', '.join(thin)}. Combine small groups" if thin else ""),
        )
    ]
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
    copied = copied_rows_check(table, 2 + bool(group) + bool(split) + len(flags))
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
    return Result("beds", headline, out, assumptions, checks, details=details, _plotter=_plot)
