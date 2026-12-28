"""Scenarios: what is different from the baseline. One kind, accepted by every simulator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import zlib

import numpy as np
import pandas as pd

from hospitools.columns import as_moment

# what each field changes, in the words of dev/core-conventions.md
KINDS = {"admissions": "demand", "stay": "duration", "long_stay": "duration", "divert": "routing", "staff": "capacity", "capacity": "capacity",
         "treatments": "treatments", "removals": "removals", "validation": "removals", "order": "order",
         "turnaround": "sessions", "late_start": "sessions"}
ORDERS = ("as now", "longest first", "priority then longest")


@dataclass(frozen=True)
class Scenario:
    """A change to demand, applied to individual simulated patients.

    Parameters
    ----------
    name
        What to call it in the output. ``"baseline"`` is reserved for the
        unchanged case every scenario is compared with.
    admissions
        Multiplies admissions: 1.03 is 3% more.
    stay
        Multiplies the average stay: 0.9 is stays 10% shorter. A stay cannot
        fall below one night, so longer stays shorten a little more to make
        the average come out right.

        Either of these can be a range when the size is not known:
        ``stay=(0.85, 0.95)`` is "between 5% and 15% shorter". The main
        estimate uses the middle, and each refit draws its own value from the
        range, so the range reported for the saving includes not knowing how
        big the change will be.
    divert
        Patients who would no longer be admitted: ``{"sdec_eligible": 0.5}``
        removes half the admissions where the column ``sdec_eligible`` is yes.
    long_stay
        ``(threshold, target, share)``: of stays of ``threshold`` nights or
        more, ``share`` are cut to ``target`` nights.
    groups
        Apply the change to these groups only. Leave out for all of them.
    starts, ends
        When the change holds: patients admitted from ``starts`` up to, but
        not including, ``ends``. Leave out for "from the beginning" and
        "for good".
    staff
        For a simulator with staff (``ed``): how many more are on duty.
        ``1`` is one more at every hour, ``-1`` one fewer. A list of 24
        numbers is the change at each hour of the day, from midnight:
        ``[0] * 16 + [1] * 8`` is one more from 4pm to midnight.
    capacity
        For a simulator with staff: multiplies how many patients the staff
        on duty can see in an hour. ``1.1`` is a tenth more at every hour;
        24 numbers are the multiplier at each hour of the day. Use it where
        you know the capacity and not the headcount.
    treatments
        For ``waiting_list``: multiplies the treatments done each week. 1.1
        is a tenth more. (``admissions`` multiplies additions to the list.)
    removals
        For ``waiting_list``: multiplies the rate at which people leave the
        list without being treated.
    validation
        For ``waiting_list``: a one-off check of the list that removes this
        share of everyone waiting, on the date in ``starts`` or at the
        beginning. 0.05 removes one in twenty.
    order
        For ``waiting_list``: who is treated first. ``"as now"`` keeps the
        order the history shows, ``"longest first"`` treats strictly by time
        waited, ``"priority then longest"`` takes the most urgent first and
        the longest waiters within each priority.
    turnaround
        For ``sessions``: multiplies the time between one case ending and
        the next starting. 0.8 is a fifth quicker.
    late_start
        For ``sessions``: multiplies how late the first case starts. 0.5
        halves every late start; a list that starts early is left as it is.

    Examples
    --------
    >>> import hospitools as ht
    >>> growth = ht.Scenario("3% more admissions", admissions=1.03)
    >>> winter_ward = ht.Scenario("shorter stays from October", stay=0.9, groups="Elderly care", starts="2027-10-01")
    >>> both = ht.Scenario.combine("growth and shorter stays", growth, winter_ward)
    >>> sorted(part.name for part in both.parts)
    ['3% more admissions', 'shorter stays from October']
    """

    name: str
    admissions: float = 1.0
    stay: float = 1.0
    divert: Mapping[str, float] = field(default_factory=dict)
    long_stay: tuple[int, int, float] | None = None
    groups: tuple[str, ...] | None = None
    starts: str | pd.Timestamp | None = None
    ends: str | pd.Timestamp | None = None
    staff: float | tuple | None = None
    capacity: float | tuple | None = None
    treatments: float = 1.0
    removals: float = 1.0
    validation: float = 0.0
    order: str | None = None
    turnaround: float = 1.0
    late_start: float = 1.0
    _parts: tuple = field(default=(), repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a scenario needs a name")
        if self.name.strip().lower() == "baseline":
            raise ValueError("'baseline' is the name of the unchanged case every scenario is compared with: choose another")
        for label in ("admissions", "stay"):
            value = getattr(self, label)
            ends = tuple(value) if isinstance(value, (tuple, list)) else (value, value)
            if len(ends) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) for v in ends):
                raise ValueError(f"{label} must be a number, or a lowest and a highest such as (0.85, 0.95); got {value!r}")
            if ends[0] > ends[1]:
                raise ValueError(f"the range for {label} must have the lower number first, got {value!r}")
            object.__setattr__(self, label, float(ends[0]) if ends[0] == ends[1] else (float(ends[0]), float(ends[1])))
        if _ends(self.admissions)[0] < 0 or _ends(self.stay)[0] <= 0:
            raise ValueError("admissions cannot be negative and stay must be positive")
        if not isinstance(self.divert, Mapping):
            raise ValueError("divert must be a dictionary of column name to share, such as {'sdec_eligible': 0.5}")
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
        if self.staff is not None:
            hours = tuple(self.staff) if isinstance(self.staff, (tuple, list, np.ndarray)) else (self.staff,) * 24
            if len(hours) != 24 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or v != int(v) for v in hours):
                raise ValueError(
                    f"staff must be a whole number of people (1 is one more at every hour), or 24 of them, one for each hour "
                    f"of the day from midnight; got {self.staff!r}"
                )
            hours = tuple(int(v) for v in hours)
            object.__setattr__(self, "staff", None if not any(hours) else hours[0] if len(set(hours)) == 1 else hours)
        if self.capacity is not None:
            hours = tuple(self.capacity) if isinstance(self.capacity, (tuple, list, np.ndarray)) else (self.capacity,) * 24
            if len(hours) != 24 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not 0 < v < float("inf") for v in hours):
                raise ValueError(
                    f"capacity must be a positive multiplier (1.1 is a tenth more at every hour), or 24 of them, one for each "
                    f"hour of the day from midnight; got {self.capacity!r}"
                )
            hours = tuple(float(v) for v in hours)
            object.__setattr__(self, "capacity", None if all(v == 1 for v in hours) else hours[0] if len(set(hours)) == 1 else hours)
        for label in ("treatments", "removals", "turnaround", "late_start"):
            value = getattr(self, label)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not 0 <= value < float("inf"):
                raise ValueError(f"{label} must be a multiplier of 0 or more (1.1 is a tenth more), got {value!r}")
            object.__setattr__(self, label, float(value))
        if isinstance(self.validation, bool) or not isinstance(self.validation, (int, float, np.integer, np.floating)) or not 0 <= self.validation <= 1:
            raise ValueError(f"validation must be the share of the list removed, from 0 to 1, got {self.validation!r}")
        object.__setattr__(self, "validation", float(self.validation))
        if self.order is not None and self.order not in ORDERS:
            raise ValueError(f"order must be one of {list(ORDERS)}, got {self.order!r}")
        if self.groups is not None:
            groups = (self.groups,) if isinstance(self.groups, str) else tuple(str(g) for g in self.groups)
            if not groups:
                raise ValueError(
                    "groups is empty, so the change would apply to nothing. Name the groups it applies to, "
                    "or leave groups out to apply it to all of them"
                )
            object.__setattr__(self, "groups", groups)
        for label in ("starts", "ends"):
            if getattr(self, label) is not None:
                object.__setattr__(self, label, as_moment(getattr(self, label), label).normalize())
        if self.starts is not None and self.ends is not None and self.ends <= self.starts:
            raise ValueError("a scenario's ends must be after its starts")

    @property
    def parts(self) -> tuple[Scenario, ...]:
        """The single changes this scenario is made of: itself, unless it was built with ``combine``."""
        return self._parts or (self,)

    @classmethod
    def combine(cls, name: str, *scenarios: Scenario) -> Scenario:
        """Several scenarios happening together, under one name.

        Each keeps its own groups and dates, so this is how to describe
        changes that start at different times or apply to different wards.
        Neither the order they are given in nor their names change the result.

        Where two changes could both apply to the same patient, each is judged
        on the patient as they would have been without the other: two
        long-stay caps both look at the stay before any cap, and the shorter
        target wins; a patient is diverted if any change diverts them.
        """
        if len(scenarios) < 2 or any(not isinstance(s, Scenario) for s in scenarios):
            raise ValueError("combine needs a name followed by two or more scenarios")
        flat = tuple(part for scenario in scenarios for part in scenario.parts)
        flat = tuple(sorted(flat, key=lambda part: part.key()))  # so neither the order given nor the names can matter
        return cls(name, _parts=flat)

    @property
    def uncertain(self) -> bool:
        """Whether the size of any change was given as a range."""
        return any(isinstance(getattr(part, label), tuple) for part in self.parts for label in ("admissions", "stay"))

    def settled(self, seed=None) -> Scenario:
        """This scenario with every size a single number.

        With no ``seed``, the middle of each range. With one (a list of whole
        numbers), a draw from each range, every value in it equally likely.
        The draw depends on what a change does and not on what it is called.
        """
        if not self.uncertain:
            return self

        def fixed(part: Scenario) -> Scenario:
            rng = None if seed is None else np.random.default_rng([*seed, part.key(groups=False)])
            sizes = {}
            for label in ("admissions", "stay"):
                low, high = _ends(getattr(part, label))
                sizes[label] = low if low == high else (low + high) / 2 if rng is None else float(rng.uniform(low, high))
            return Scenario(part.name, divert=part.divert, long_stay=part.long_stay, groups=part.groups, starts=part.starts, ends=part.ends, staff=part.staff, capacity=part.capacity,
                            treatments=part.treatments, removals=part.removals, validation=part.validation, order=part.order,
                            turnaround=part.turnaround, late_start=part.late_start, **sizes)

        if not self._parts:
            return fixed(self)
        return Scenario(self.name, _parts=tuple(sorted((fixed(part) for part in self._parts), key=lambda part: part.key())))

    def key(self, groups: bool = True) -> int:
        """A number that identifies what a single change does, whatever it is called.

        Used to order changes and to give each its own stream of random
        numbers, so that renaming a scenario cannot alter a result. With
        ``groups=False`` the groups it applies to are left out as well, so
        that renaming a ward cannot either: that is the form random numbers
        are drawn by.
        """
        # groups in sorted order: the same groups named in another order are the same change
        content = (self.admissions, self.stay, tuple(sorted(self.divert.items())), self.long_stay, tuple(sorted(self.groups)) if groups and self.groups else None,
                   str(self.starts), str(self.ends))
        if self.staff is not None:  # added to the key only when used, so that every key from before it existed is unchanged
            content += (self.staff,)
        if self.capacity is not None:
            content += ("capacity", self.capacity)
        for label, unused in (("treatments", 1.0), ("removals", 1.0), ("validation", 0.0), ("order", None), ("turnaround", 1.0), ("late_start", 1.0)):
            if getattr(self, label) != unused:
                content += (label, getattr(self, label))
        return zlib.crc32(repr(content).encode())

    def kinds(self) -> set[str]:
        """Which kinds of change this scenario makes: demand, duration, routing, timing."""
        found = set()
        for part in self.parts:
            defaults = {f.name: f.default for f in fields(part) if f.name in KINDS}
            found |= {KINDS[label] for label in KINDS if getattr(part, label) not in (defaults[label], {}, None)}
            if part.starts is not None or part.ends is not None:
                found.add("timing")
        return found

    def staff_by_hour(self) -> np.ndarray:
        """The change in staff at each hour of the day, every part added together."""
        total = np.zeros(24, dtype=int)
        for part in self.parts:
            if part.staff is not None:
                total += np.asarray(part.staff if isinstance(part.staff, tuple) else (part.staff,) * 24, dtype=int)
        return total

    def capacity_by_hour(self) -> np.ndarray:
        """What capacity is multiplied by at each hour of the day, every part multiplied together."""
        total = np.ones(24)
        for part in self.parts:
            if part.capacity is not None:
                total = total * np.asarray(part.capacity if isinstance(part.capacity, tuple) else (part.capacity,) * 24, dtype=float)
        return total

    def columns(self) -> set[str]:
        """The yes/no columns this scenario needs in the table."""
        return {column for part in self.parts for column in part.divert}

    def active(self, dates: pd.DatetimeIndex):
        """For a single change: true on the dates it holds."""
        on = np.ones(len(dates), dtype=bool)
        if self.starts is not None:
            on = on & (dates >= self.starts)
        if self.ends is not None:
            on = on & (dates < self.ends)
        return on


def _ends(size) -> tuple[float, float]:
    """The lowest and highest a size can be: the same number twice unless a range was given."""
    return size if isinstance(size, tuple) else (size, size)


def _text(size) -> str | float:
    return f"{size[0]:g} to {size[1]:g}" if isinstance(size, tuple) else size


def _baseline() -> Scenario:
    scenario = Scenario("unchanged")
    object.__setattr__(scenario, "name", "baseline")  # the one scenario allowed this name
    return scenario


BASELINE = _baseline()


def describe(scenarios) -> pd.DataFrame:
    """What each scenario consists of, one row per change, so that a result can be read without the code that made it."""
    rows = []
    for scenario in scenarios:
        for part in scenario.parts:
            threshold, target, share = part.long_stay or (None, None, None)
            diverted = sorted(part.divert.items()) or [(None, None)]
            for column, divert_share in diverted:
                rows.append(
                    {
                        "scenario": scenario.name,
                        "change": part.name,
                        "admissions multiplied by": _text(part.admissions),
                        "stays multiplied by": _text(part.stay),
                        "not admitted if yes in": column,
                        "share not admitted": divert_share,
                        "long stays of at least (nights)": threshold,
                        "cut to (nights)": target,
                        "share of long stays cut": share,
                        "groups": ", ".join(part.groups) if part.groups else "all",
                        "starts": part.starts.strftime("%Y-%m-%d") if part.starts is not None else "from the beginning",
                        "ends": part.ends.strftime("%Y-%m-%d") if part.ends is not None else "for good",
                    }
                )
    table = pd.DataFrame(rows)
    staffed = [part.staff for scenario in scenarios for part in scenario.parts for _ in (sorted(part.divert.items()) or [None])]
    if any(change is not None for change in staffed):
        table.insert(4, "staff added", [None if c is None else c if isinstance(c, int) else ", ".join(str(v) for v in c) + " (by hour from midnight)" for c in staffed])
    for label, heading, unused in (("late_start", "late starts multiplied by", 1.0), ("turnaround", "turnaround multiplied by", 1.0),
                                   ("order", "treated in the order", None), ("validation", "share removed by a one-off check", 0.0),
                                   ("removals", "removals multiplied by", 1.0), ("treatments", "treatments multiplied by", 1.0)):
        values = [getattr(part, label) for scenario in scenarios for part in scenario.parts for _ in (sorted(part.divert.items()) or [None])]
        if any(value != unused for value in values):
            table.insert(4, heading, [None if value == unused else value for value in values])
    faster = [part.capacity for scenario in scenarios for part in scenario.parts for _ in (sorted(part.divert.items()) or [None])]
    if any(change is not None for change in faster):
        table.insert(4, "capacity multiplied by", [None if c is None else c if isinstance(c, float) else ", ".join(f"{v:g}" for v in c) + " (by hour from midnight)" for c in faster])
    return table


def check_scenarios(scenarios, tool: str, supports: set[str], groups=None) -> list[Scenario]:
    """Check a list of scenarios against what one simulator can do, refusing by name anything it cannot."""
    scenarios = list(scenarios)
    if any(not isinstance(s, Scenario) for s in scenarios):
        raise ValueError("scenarios must be hospitools.Scenario objects")
    names = [s.name for s in scenarios]
    if len(set(names)) < len(names):
        raise ValueError(f"two scenarios share a name: {sorted({n for n in names if names.count(n) > 1})}")
    for scenario in scenarios:
        beyond = sorted(scenario.kinds() - supports)
        if beyond:
            raise ValueError(f"scenario {scenario.name!r} changes {beyond}, which {tool} cannot simulate. It supports {sorted(supports)}")
        if groups is not None:
            unknown = sorted({g for part in scenario.parts for g in (part.groups or ())} - set(groups))
            if unknown:
                raise ValueError(f"scenario {scenario.name!r} names groups that are not in the data: {unknown}")
    return scenarios
