"""A synthetic hospital: realistic-looking tables generated from known parameters.

Nothing here is real patient data. Every row is drawn from the distributions
recorded in ``Hospital.truth``, so a tool can be tested by checking that it
recovers those numbers.

The hospital is internally consistent: every emergency inpatient stay that
begins in the period follows an emergency department attendance that ended in
admission.

Bank holidays in England and Wales are quieter in the emergency department and
have no elective admissions.

The hospital is already full on its first day. Generation starts some weeks
before the requested period (the run-in) and every stay that overlaps the period
is kept, so ``spells`` includes patients admitted before ``start`` who were still
in hospital when it began.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from hospitools.calendars import holiday_groups
from hospitools.columns import as_moment, whole_number

WARD_GROUPS = ("Medical", "Surgical", "Elderly care")

_DEFAULT_TRUTH: dict[str, Any] = {
    # emergency department
    "ed_mean_daily_attendances": 300.0,
    "ed_weekday_multiplier": {"Mon": 1.08, "Tue": 1.01, "Wed": 0.99, "Thu": 0.98, "Fri": 1.00, "Sat": 0.96, "Sun": 0.98},
    "ed_seasonal_amplitude": 0.06,  # demand is this fraction higher at the mid-January peak
    "ed_bank_holiday_multiplier": 0.93,  # demand on a bank holiday, against the same weekday otherwise
    "ed_christmas_day_multiplier": 0.80,
    "ed_hourly_weights": [1.0, 0.8, 0.7, 0.6, 0.6, 0.7, 1.0, 1.6, 2.4, 3.2, 3.6, 3.7,
                          3.6, 3.5, 3.4, 3.4, 3.5, 3.6, 3.6, 3.3, 2.8, 2.3, 1.8, 1.3],
    "ed_acuity_share": {1: 0.01, 2: 0.09, 3: 0.45, 4: 0.35, 5: 0.10},
    "ed_admit_probability_by_acuity": {1: 0.85, 2: 0.60, 3: 0.30, 4: 0.10, 5: 0.02},
    "ed_hours_in_department_median": {"admitted": 6.0, "not admitted": 3.2},
    "ed_hours_in_department_sigma": 0.6,
    # where emergency admissions go
    "emergency_ward_group_share": {"Medical": 0.60, "Surgical": 0.12, "Elderly care": 0.28},
    # elective admissions
    "elective_mean_weekday_admissions": 18.0,
    "elective_on_bank_holidays": False,
    "elective_ward_group_share": {"Medical": 0.15, "Surgical": 0.85, "Elderly care": 0.0},
    # length of stay in days: log-normal with this median and spread (sigma of the log)
    "los_median_days": {
        ("emergency", "Medical"): 3.5,
        ("emergency", "Surgical"): 2.5,
        ("emergency", "Elderly care"): 7.0,
        ("elective", "Medical"): 1.5,
        ("elective", "Surgical"): 1.5,
    },
    "los_sigma": {
        ("emergency", "Medical"): 1.0,
        ("emergency", "Surgical"): 0.9,
        ("emergency", "Elderly care"): 0.9,
        ("elective", "Medical"): 0.8,
        ("elective", "Surgical"): 0.8,
    },
    "age_mean_sd": {"Medical": (68, 17), "Surgical": (58, 18), "Elderly care": (84, 6)},
}


@dataclass
class Hospital:
    """A generated hospital.

    Attributes
    ----------
    spells
        One row per inpatient stay that overlaps the period. Stays in progress
        on the first day have an ``admitted`` time before ``start``.
        ``discharged`` is empty for patients still in hospital when the period ends.
    ed_attendances
        One row per emergency department attendance.
    truth
        The parameters everything was drawn from. With ``noise``,
        ``truth["noise"]`` holds what was added: the multiplier on demand for
        each day, the outbreaks and the step.
    start, end
        The period covered.
    faults
        With ``mess``, the recording faults that were planted: one row per
        kind, with the table it is in and how many rows it touched. Empty for
        a tidy hospital.
    """

    spells: pd.DataFrame
    ed_attendances: pd.DataFrame
    truth: dict[str, Any] = field(repr=False)
    start: pd.Timestamp
    end: pd.Timestamp
    faults: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["table", "fault", "rows"]), repr=False)

    def __repr__(self) -> str:
        return (
            f"<synthetic hospital {self.start.date()} to {self.end.date()}: "
            f"{len(self.spells):,} spells, {len(self.ed_attendances):,} ED attendances>"
        )


def _weekday_multipliers(truth: dict[str, Any]) -> np.ndarray:
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    values = np.array([truth["ed_weekday_multiplier"][n] for n in names], dtype=float)
    return values / values.mean()


def _daytime_discharge(admitted: pd.Series, los_days: np.ndarray, rng: np.random.Generator) -> pd.Series:
    """Turn a length of stay into a discharge time that falls in working hours."""
    raw = admitted + pd.to_timedelta(los_days, unit="D")
    hour = np.clip(rng.normal(15.0, 2.5, size=len(raw)), 8.0, 21.0)
    discharged = raw.dt.normalize() + pd.to_timedelta(hour, unit="h")
    too_early = discharged <= admitted
    discharged = discharged.where(~too_early, discharged + pd.Timedelta(days=1))
    return discharged.dt.floor("min")


def make_hospital(
    seed: int = 0,
    days: int = 365,
    start: str = "2025-04-01",
    scale: float = 1.0,
    run_in_days: int = 120,
    noise: float = 0.0,
    mess: float = 0.0,
) -> Hospital:
    """Generate a synthetic hospital.

    Parameters
    ----------
    seed
        The same seed always gives the same hospital.
    days
        Length of the period.
    start
        First day of the period.
    scale
        Multiplies demand. ``scale=0.5`` gives a hospital half the size.
    run_in_days
        How long before ``start`` generation begins, so that the hospital is
        full on day one. ``0`` gives a hospital that opens empty.
    noise
        How much less regular the hospital itself is, from 0 to 1. At 0 (the
        default) demand follows its weekly pattern and season with nothing
        but chance on top, which is what makes the true answer to a test
        knowable. Above 0, demand also wanders from week to week, two
        outbreaks push attendances and lengths of stay up for a fortnight or
        so, and the level steps once, part-way through. Everything added is
        recorded in ``truth["noise"]``. At 1 the result looks like a hard
        year at a real hospital.
    mess
        How untidy the recording is, from 0 to 1. Above 0, faults of the
        kinds real extracts have are planted in the finished tables: copied
        rows, discharges never recorded, discharges stamped with a date and
        no time, a ward renamed part-way through, a ward name in two
        spellings, and a week of attendances mostly missing. The value sets
        how many rows each fault touches. ``faults`` on the result lists
        what was planted, so ``data_quality`` can be tested against it.

    ``noise`` and ``mess`` are for seeing how a tool copes, and for practice
    on something closer to a real table. Leave both at 0 to test whether a
    tool finds the right answer: only then is the right answer known.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=30, scale=0.2)
    >>> list(hospital.spells.columns)
    ['spell_id', 'patient_id', 'admitted', 'discharged', 'admission_method', 'ward_group', 'age', 'attendance_id']
    >>> hospital.truth["ed_mean_daily_attendances"]
    60.0
    """
    days = whole_number(days, "days", minimum=1)
    run_in_days = whole_number(run_in_days, "run_in_days", minimum=0)
    seed = whole_number(seed, "seed", minimum=0)
    if not isinstance(scale, (int, float)) or not 0 < scale < float("inf"):
        raise ValueError("scale must be a positive number")
    for label, amount in (("noise", noise), ("mess", mess)):
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 <= amount <= 1:
            raise ValueError(f"{label} must be a number from 0 to 1, got {amount!r}")

    rng = np.random.default_rng(seed)
    truth = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _DEFAULT_TRUTH.items()}
    truth["run_in_days"] = run_in_days
    truth["ed_mean_daily_attendances"] *= scale
    truth["elective_mean_weekday_admissions"] *= scale
    truth["ed_overall_admit_probability"] = sum(
        truth["ed_acuity_share"][a] * truth["ed_admit_probability_by_acuity"][a] for a in truth["ed_acuity_share"]
    )

    period_start = as_moment(start, "start").normalize()
    period_end = period_start + pd.Timedelta(days=days)
    days = days + run_in_days  # generate the run-in as well, then trim to the period below
    dates = pd.date_range(period_start - pd.Timedelta(days=run_in_days), periods=days, freq="D")

    # ---- emergency department attendances -------------------------------------------------
    weekday = _weekday_multipliers(truth)[dates.day_of_week]
    seasonal = 1.0 + truth["ed_seasonal_amplitude"] * np.cos(2 * np.pi * (dates.day_of_year - 15) / 365.25)
    holidays = holiday_groups(dates[0].year, dates[-1].year)
    on_holiday = np.where(dates.isin(holidays["bank holiday"]), truth["ed_bank_holiday_multiplier"], 1.0)
    on_holiday = np.where(dates.isin(holidays["Christmas Day"]), truth["ed_christmas_day_multiplier"], on_holiday)
    daily_mean = truth["ed_mean_daily_attendances"] * weekday * seasonal * on_holiday
    longer_stays = np.ones(days)  # multiplier on emergency lengths of stay, by day of admission
    if noise:
        extra = _noise(noise, dates, period_start, period_end, np.random.default_rng([seed, 1]))
        daily_mean = daily_mean * extra["demand"]
        longer_stays = extra["stay"]
        truth["noise"] = extra["truth"]
    daily_count = rng.poisson(daily_mean)
    n_ed = int(daily_count.sum())

    hourly = np.array(truth["ed_hourly_weights"], dtype=float)
    day_of = np.repeat(np.arange(days), daily_count)
    hour = rng.choice(24, size=n_ed, p=hourly / hourly.sum())
    minute = rng.integers(0, 60, size=n_ed)
    arrived = dates[day_of] + pd.to_timedelta(hour * 60 + minute, unit="m")

    acuities = np.array(list(truth["ed_acuity_share"]))
    acuity = rng.choice(acuities, size=n_ed, p=np.array(list(truth["ed_acuity_share"].values())))
    admit_p = np.array([truth["ed_admit_probability_by_acuity"][a] for a in acuity])
    admitted_flag = rng.random(n_ed) < admit_p

    median_hours = np.where(
        admitted_flag,
        truth["ed_hours_in_department_median"]["admitted"],
        truth["ed_hours_in_department_median"]["not admitted"],
    )
    hours_in_dept = np.exp(np.log(median_hours) + truth["ed_hours_in_department_sigma"] * rng.standard_normal(n_ed))
    departed = arrived + pd.to_timedelta(np.round(hours_in_dept * 60), unit="m")

    n_patients = max(1, int(n_ed * 0.7))
    ed = pd.DataFrame(
        {
            "attendance_id": np.arange(1, n_ed + 1),
            "patient_id": rng.integers(1, n_patients + 1, size=n_ed),
            "arrived": arrived,
            "departed": departed,
            "acuity": acuity,
            "admitted": admitted_flag,
            "age": np.clip(np.round(rng.normal(45, 25, size=n_ed)), 0, 100).astype(int),
        }
    ).sort_values("arrived", kind="stable", ignore_index=True)
    ed["attendance_id"] = np.arange(1, n_ed + 1)

    # ---- emergency spells: one per admitted attendance ------------------------------------
    adm = ed.loc[ed["admitted"]].reset_index(drop=True)
    groups = np.array(WARD_GROUPS)
    share = np.array([truth["emergency_ward_group_share"][g] for g in groups])
    em_group = rng.choice(groups, size=len(adm), p=share)
    em_age = np.zeros(len(adm), dtype=int)
    em_los = np.zeros(len(adm))
    for g in groups:
        idx = em_group == g
        mean, sd = truth["age_mean_sd"][g]
        em_age[idx] = np.clip(np.round(rng.normal(mean, sd, size=idx.sum())), 18, 104).astype(int)
        em_los[idx] = np.exp(
            np.log(truth["los_median_days"][("emergency", g)])
            + truth["los_sigma"][("emergency", g)] * rng.standard_normal(idx.sum())
        )
    ed.loc[ed["admitted"], "age"] = em_age  # keep the two tables consistent

    emergency = pd.DataFrame(
        {
            "patient_id": adm["patient_id"].to_numpy(),
            "admitted": adm["departed"].to_numpy(),
            "admission_method": "emergency",
            "ward_group": em_group,
            "age": em_age,
            "attendance_id": adm["attendance_id"].astype("Int64").to_numpy(),
        }
    )
    emergency["admitted"] = pd.to_datetime(emergency["admitted"])
    if noise:
        on_day = (emergency["admitted"].dt.normalize() - dates[0]).dt.days.clip(0, days - 1).to_numpy()
        em_los = em_los * longer_stays[on_day]
    emergency["discharged"] = _daytime_discharge(emergency["admitted"], em_los, rng)

    # ---- elective spells: weekdays only, and not on bank holidays -------------------------
    is_weekday = (dates.day_of_week < 5) & ~dates.isin(holidays["bank holiday"]) & ~dates.isin(holidays["Christmas Day"])
    el_count = rng.poisson(truth["elective_mean_weekday_admissions"] * is_weekday)
    n_el = int(el_count.sum())
    el_day = np.repeat(np.arange(days), el_count)
    el_admitted = dates[el_day] + pd.to_timedelta(rng.integers(7 * 60, 11 * 60, size=n_el), unit="m")
    el_share = np.array([truth["elective_ward_group_share"][g] for g in groups])
    el_group = rng.choice(groups, size=n_el, p=el_share)
    el_age = np.zeros(n_el, dtype=int)
    el_los = np.zeros(n_el)
    for g in groups:
        idx = el_group == g
        if not idx.any():
            continue
        mean, sd = truth["age_mean_sd"][g]
        el_age[idx] = np.clip(np.round(rng.normal(mean, sd, size=idx.sum())), 18, 104).astype(int)
        el_los[idx] = np.exp(
            np.log(truth["los_median_days"][("elective", g)])
            + truth["los_sigma"][("elective", g)] * rng.standard_normal(idx.sum())
        )
    elective = pd.DataFrame(
        {
            "patient_id": rng.integers(1, n_patients + 1, size=n_el),
            "admitted": el_admitted,
            "admission_method": "elective",
            "ward_group": el_group,
            "age": el_age,
            "attendance_id": pd.array([pd.NA] * n_el, dtype="Int64"),
        }
    )
    elective["discharged"] = _daytime_discharge(elective["admitted"], el_los, rng)

    spells = pd.concat([emergency, elective], ignore_index=True)
    overlaps_period = (spells["admitted"] < period_end) & (spells["discharged"] >= period_start)
    spells = spells.loc[overlaps_period].sort_values("admitted", kind="stable", ignore_index=True)
    spells.loc[spells["discharged"] >= period_end, "discharged"] = pd.NaT  # still in hospital at the end

    # trim the attendances to the period, and renumber so the two tables still link
    ed = ed.loc[ed["arrived"] >= period_start].reset_index(drop=True)
    new_id = pd.Series(np.arange(1, len(ed) + 1), index=ed["attendance_id"].to_numpy())
    ed["attendance_id"] = new_id.to_numpy()
    spells["attendance_id"] = spells["attendance_id"].map(new_id).astype("Int64")  # empty for arrivals before the period
    spells.insert(0, "spell_id", np.arange(1, len(spells) + 1))
    spells = spells[
        ["spell_id", "patient_id", "admitted", "discharged", "admission_method", "ward_group", "age", "attendance_id"]
    ]

    hospital = Hospital(spells=spells, ed_attendances=ed, truth=truth, start=period_start, end=period_end)
    return _untidy(hospital, mess, np.random.default_rng([seed, 2])) if mess else hospital


def _noise(noise: float, dates: pd.DatetimeIndex, period_start, period_end, rng: np.random.Generator) -> dict:
    """What an irregular year adds: demand that wanders, two outbreaks, and one step in the level."""
    days = len(dates)
    # demand wanders: each day's level is mostly yesterday's, so busy and quiet spells last a few weeks
    hold, size = 0.95, 0.08 * noise
    shocks = rng.standard_normal(days) * size * np.sqrt(1 - hold**2)
    wander = np.zeros(days)
    wander[0] = rng.standard_normal() * size
    for day in range(1, days):
        wander[day] = hold * wander[day - 1] + shocks[day]
    demand = np.exp(wander - size**2 / 2) * rng.gamma(1 / (0.06 * noise) ** 2, (0.06 * noise) ** 2, size=days)  # and day-to-day scatter

    length = (period_end - period_start).days
    in_period = np.flatnonzero((dates >= period_start) & (dates < period_end))
    stay = np.ones(days)
    outbreaks = []
    for third in (0, 2):  # one in the first third of the period and one in the last, so they do not run together
        if length < 90:
            break
        begins = in_period[0] + third * length // 3 + int(rng.integers(0, max(length // 3 - 21, 1)))
        lasts = int(rng.integers(10, 22))
        demand[begins : begins + lasts] *= 1 + 0.15 * noise
        stay[begins : begins + lasts] *= 1 + 0.30 * noise
        outbreaks.append({"start": dates[begins], "end": dates[min(begins + lasts, days - 1)], "demand": 1 + 0.15 * noise, "stay": 1 + 0.30 * noise})
    step = None
    if length >= 120:
        at = in_period[0] + length // 3 + int(rng.integers(0, length // 3))
        by = float(rng.choice([-1, 1]) * rng.uniform(0.04, 0.08) * noise)
        demand[at:] *= 1 + by
        step = {"date": dates[at], "demand": 1 + by}
    return {
        "demand": demand,
        "stay": stay,
        "truth": {
            "level": noise,
            "daily": pd.DataFrame({"date": dates, "demand multiplier": demand, "stay multiplier": stay}),
            "outbreaks": outbreaks,
            "step": step,
        },
    }


def _untidy(hospital: Hospital, mess: float, rng: np.random.Generator) -> Hospital:
    """Plant the faults real extracts have in a finished hospital's tables, and record each one."""
    spells, ed = hospital.spells.copy(), hospital.ed_attendances.copy()
    planted = []

    def some(candidates, share, least=1):
        """A random ``share`` of the candidate rows, and never none of them."""
        count = min(len(candidates), max(least, int(round(share * len(candidates)))))
        return rng.choice(np.asarray(candidates), size=count, replace=False)

    finished = spells.index[spells["discharged"].notna()]
    long_ago = spells.index[spells["discharged"].notna() & (spells["admitted"] < hospital.end - pd.Timedelta(days=90))]
    if len(long_ago):
        lost = some(long_ago, 0.01 * mess)
        spells.loc[lost, "discharged"] = pd.NaT
        planted.append(("spells", "discharge never recorded", len(lost)))
    still = spells.index[spells["discharged"].notna()]
    stamped = some(still, 0.15 * mess)
    spells.loc[stamped, "discharged"] = spells.loc[stamped, "discharged"].dt.normalize()
    early = spells["discharged"] < spells["admitted"]  # a same-day stay, stamped at midnight, would end before it began
    spells.loc[early, "discharged"] = spells.loc[early, "admitted"]
    planted.append(("spells", "discharge stamped with a date and no time", len(stamped)))

    renamed_on = hospital.start + (hospital.end - hospital.start) * 0.6
    renamed = spells.index[(spells["ward_group"] == "Elderly care") & (spells["admitted"] >= renamed_on)]
    spells.loc[renamed, "ward_group"] = "Care of the elderly"
    planted.append(("spells", "ward renamed part-way through", len(renamed)))
    medical = spells.index[spells["ward_group"] == "Medical"]
    if len(medical):
        respelt = some(medical, 0.02 * mess)
        spells.loc[respelt, "ward_group"] = "medical "
        planted.append(("spells", "ward name spelt a second way", len(respelt)))

    copied = some(spells.index, 0.01 * mess)
    spells = pd.concat([spells, spells.loc[copied]]).sort_values("admitted", kind="stable", ignore_index=True)
    planted.append(("spells", "row copied", len(copied)))

    weeks = pd.date_range(hospital.start + pd.Timedelta(days=(-hospital.start.day_of_week) % 7), hospital.end - pd.Timedelta(days=7), freq="7D")
    if len(weeks) >= 8:
        week = weeks[int(rng.integers(2, len(weeks) - 2))]
        in_week = ed.index[(ed["arrived"] >= week) & (ed["arrived"] < week + pd.Timedelta(days=7))]
        gone = some(in_week, 0.6 + 0.3 * mess)
        ed = ed.drop(index=gone)
        planted.append(("ed_attendances", f"most of the week of {week:%Y-%m-%d} missing", len(gone)))
    again = some(ed.index, 0.01 * mess)
    ed = pd.concat([ed, ed.loc[again]]).sort_values("arrived", kind="stable", ignore_index=True)
    planted.append(("ed_attendances", "row copied", len(again)))

    hospital.spells, hospital.ed_attendances = spells, ed
    hospital.faults = pd.DataFrame(planted, columns=["table", "fault", "rows"])
    hospital.truth["mess"] = mess
    return hospital


# ---- an emergency department with a real queue in it ------------------------------------------

_DEFAULT_ED_TRUTH: dict[str, Any] = {
    "mean_daily_attendances": 240.0,
    "weekday_multiplier": {"Mon": 1.08, "Tue": 1.01, "Wed": 0.99, "Thu": 0.98, "Fri": 1.00, "Sat": 0.96, "Sun": 0.98},
    "hourly_weights": [1.0, 0.8, 0.7, 0.6, 0.6, 0.7, 1.0, 1.6, 2.4, 3.2, 3.6, 3.7,
                       3.6, 3.5, 3.4, 3.4, 3.5, 3.6, 3.6, 3.3, 2.8, 2.3, 1.8, 1.3],
    "stream_share": {"majors": 0.45, "minors": 0.55},
    # clinician time per patient: varies from patient to patient as widely as its average (exponential)
    "minutes_with_clinician": {"majors": 50.0, "minors": 25.0},
    # everything after the clinician that needs no clinician: tests, results, waiting for a bed or transport
    "rest_hours_median": {"majors": 2.2, "minors": 0.9},
    "rest_hours_sigma": 0.6,
    "staff_by_hour": [4] * 8 + [8] * 4 + [10] * 8 + [7] * 4,
}


@dataclass
class Department:
    """A generated emergency department in which waits come from a real queue.

    Attributes
    ----------
    attendances
        One row per attendance: when the patient arrived, when a clinician
        first saw them (``seen``), when they left, and which stream they were in.
    staff
        Clinicians on duty at each hour of the day, from midnight.
    minutes
        Average clinician minutes per patient, by stream.
    truth
        The parameters everything was drawn from.
    start, end
        The period covered.
    """

    attendances: pd.DataFrame
    staff: list[int]
    minutes: dict[str, float]
    truth: dict[str, Any] = field(repr=False)
    start: pd.Timestamp
    end: pd.Timestamp

    def __repr__(self) -> str:
        return f"<synthetic emergency department {self.start.date()} to {self.end.date()}: {len(self.attendances):,} attendances>"


def make_ed(seed: int = 0, days: int = 84, start: str = "2025-04-07", scale: float = 1.0, staff=None, demand: float = 1.0) -> Department:
    """Generate a synthetic emergency department by simulating it patient by patient.

    Patients arrive at random, more of them by day than by night. Each waits,
    in order of arrival, for one of the clinicians on duty; is with the
    clinician for a while; and then spends further time in the department
    that needs no clinician. A clinician whose shift ends finishes the patient
    they are with. Nothing here is real patient data.

    Parameters
    ----------
    seed
        The same seed always gives the same patients. With the same seed and
        different ``staff``, the same patients meet a different rota, which is
        how the true effect of a change in staffing can be known.
    days
        Length of the period.
    start
        First day of the period.
    scale
        Multiplies both demand and staff, for a bigger or smaller department.
    staff
        Clinicians on duty at each hour of the day, from midnight: 24 whole
        numbers. Leave out for the default rota.
    demand
        Multiplies attendances and leaves the staff alone.

    Examples
    --------
    >>> import hospitools as ht
    >>> department = ht.synthetic.make_ed(seed=1, days=28, scale=0.5)
    >>> list(department.attendances.columns)
    ['attendance_id', 'arrived', 'seen', 'departed', 'stream']
    """
    import heapq
    from collections import deque

    days = whole_number(days, "days", minimum=1)
    seed = whole_number(seed, "seed", minimum=0)
    for label, value in (("scale", scale), ("demand", demand)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
            raise ValueError(f"{label} must be a positive number")
    truth = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in _DEFAULT_ED_TRUTH.items()}
    if staff is None:
        staff = [max(1, round(n * scale)) for n in truth["staff_by_hour"]]
    staff = [whole_number(n, "staff", minimum=0) for n in staff]
    if len(staff) != 24 or not any(staff):
        raise ValueError("staff must be 24 whole numbers, one for each hour of the day from midnight, and not all zero")
    truth["staff_by_hour"] = staff
    truth["mean_daily_attendances"] *= scale * demand
    first = as_moment(start, "start").normalize()
    dates = pd.date_range(first, periods=days, freq="D")

    # ---- the patients: everything about them is drawn before anyone queues, so the rota cannot change who they are
    rng = np.random.default_rng(seed)
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekday = np.array([truth["weekday_multiplier"][n] for n in names])
    weekday = weekday / weekday.mean()
    count = rng.poisson(truth["mean_daily_attendances"] * weekday[dates.day_of_week])
    n = int(count.sum())
    hourly = np.array(truth["hourly_weights"], dtype=float)
    day = np.repeat(np.arange(days), count)
    arrived = np.sort(day * 24.0 + rng.choice(24, size=n, p=hourly / hourly.sum()) + rng.random(n))  # hours from the start
    streams = np.array(list(truth["stream_share"]))
    stream = rng.choice(streams, size=n, p=np.array(list(truth["stream_share"].values())))
    with_clinician = rng.exponential(1.0, n) * np.array([truth["minutes_with_clinician"][s] for s in stream]) / 60.0
    rest = np.exp(np.log(np.array([truth["rest_hours_median"][s] for s in stream])) + truth["rest_hours_sigma"] * rng.standard_normal(n))

    # ---- the queue: a list of events in time order (an arrival, a clinician becoming free, an hour striking)
    events = [(float(arrived[i]), 1, i) for i in range(n)]
    events += [(float(hour), 0, -1) for hour in range(1, days * 24 + 24 * 30)]  # the rota is looked at again every hour
    heapq.heapify(events)
    waiting: deque[int] = deque()
    busy, seen = 0, np.full(n, np.nan)
    left = n
    while events and left:
        now, kind, who = heapq.heappop(events)
        if kind == 1:
            waiting.append(who)
        elif kind == 2:
            busy -= 1
        on_duty = staff[int(now) % 24]
        while waiting and busy < on_duty:
            patient = waiting.popleft()
            seen[patient] = now
            busy += 1
            left -= 1
            heapq.heappush(events, (now + float(with_clinician[patient]), 2, patient))
    if left:
        raise ValueError("the clinicians never catch up with this demand: use more staff or less demand")
    departed = seen + with_clinician + rest

    def moment(hours):
        return (first + pd.to_timedelta(np.round(hours * 3600), unit="s")).astype("datetime64[ns]")

    attendances = pd.DataFrame(
        {"attendance_id": np.arange(1, n + 1), "arrived": moment(arrived), "seen": moment(seen), "departed": moment(departed), "stream": stream}
    )
    truth["hours_with_clinician"] = with_clinician  # one for each attendance, in the order of the table: not something a real table has
    return Department(attendances, staff, dict(truth["minutes_with_clinician"]), truth, first, first + pd.Timedelta(days=days))


# ---- a waiting list ----------------------------------------------------------------------------

_DEFAULT_LIST_TRUTH: dict[str, Any] = {
    "additions_per_week": 300.0,
    "specialties": {"Orthopaedics": 0.5, "General surgery": 0.3, "Ophthalmology": 0.2},  # share of additions
    # treatments each week as a share of that specialty's additions: under 1 and the list grows
    "treatments_per_addition": {"Orthopaedics": 0.93, "General surgery": 0.96, "Ophthalmology": 1.0},
    "priorities": {"urgent": 0.15, "routine": 0.85},
    "urgent_weight": 8.0,  # how much likelier an urgent patient is to be picked than a routine one who has just joined
    "weight_per_week_waited": 0.04,  # and how much likelier a routine patient becomes with each week waited
    "removal_per_week": 0.004,  # the chance each week of leaving the list without treatment
    "share_joining_with_time_on_the_clock": 0.45,
    "mean_weeks_already_waited": 8.0,
    "opening_weeks_of_additions": 20.0,  # the size of the list at the outset, in weeks' worth of additions
}


@dataclass
class WaitingList:
    """A generated waiting list, made by picking individual patients for treatment week by week.

    Attributes
    ----------
    pathways
        One row per pathway: when it joined this list (``joined``), when its
        wait began (``clock_start``, on or before ``joined``), when it ended
        (``ended``, empty if still waiting), how (``outcome``: ``"treated"``
        or ``"removed"``), its ``priority`` and its ``specialty``.
    truth
        The parameters everything was drawn from, and the treatments done in
        each week of the period, by specialty.
    start, end
        The period covered. ``end`` is the date of the extract: everyone
        still waiting then has no ``ended``.
    """

    pathways: pd.DataFrame
    truth: dict[str, Any] = field(repr=False)
    start: pd.Timestamp
    end: pd.Timestamp

    def __repr__(self) -> str:
        waiting = int(self.pathways["ended"].isna().sum())
        return f"<synthetic waiting list {self.start.date()} to {self.end.date()}: {len(self.pathways):,} pathways, {waiting:,} waiting at the end>"


def make_waiting_list(seed: int = 0, weeks: int = 104, start: str = "2025-04-07", scale: float = 1.0, after: dict | None = None) -> WaitingList:
    """Generate a waiting list for three specialties, with known rates and a known order of treatment.

    Each week every specialty treats a set number of patients. Who is picked
    is a draw in which urgent patients are far likelier than routine ones and
    a routine patient becomes likelier the longer they have waited: the
    mixture real lists show. Some patients leave untreated. Nearly half join
    with time already on the clock, as a patient listed for surgery has
    already waited for a first appointment.

    It is made patient by patient, by different code from ``waiting_list``,
    so that the tool can be tested against it.

    Parameters
    ----------
    seed
        Same seed, same list.
    weeks
        How many weeks the period covers. The list is run for a year before
        the period so that it starts in an ordinary state.
    start
        First day of the period: a Monday, or the Monday before is used.
    scale
        Multiplies the size of everything. 0.1 is quick, for tests.
    after
        A change that takes hold part-way through, for working out what a
        scenario should give: ``{"week": 104, "treatments": 1.1}`` does a
        tenth more treatments from week 104. Also understood:
        ``"additions"`` (a multiplier), ``"removals"`` (a multiplier) and
        ``"order"`` (``"longest first"``). Everything before the change is
        the same as without it, pathway for pathway, and so is everyone who
        joins after it, apart from those a change in additions adds or
        takes away.

    Examples
    --------
    >>> import hospitools as ht
    >>> made = ht.synthetic.make_waiting_list(seed=1, weeks=60, scale=0.2)
    >>> list(made.pathways.columns)
    ['pathway_id', 'joined', 'clock_start', 'ended', 'outcome', 'priority', 'specialty']
    """
    seed = whole_number(seed, "seed", minimum=0)
    weeks = whole_number(weeks, "weeks", minimum=8)
    if not isinstance(scale, (int, float)) or not 0 < scale < float("inf"):
        raise ValueError("scale must be a positive number")
    after = dict(after or {})
    unknown = sorted(set(after) - {"week", "treatments", "additions", "removals", "order"})
    if unknown:
        raise ValueError(f"after= does not understand {unknown}. It takes 'week', 'treatments', 'additions', 'removals' and 'order'")
    change_at = int(after.get("week", 0)) if after else None

    truth = {key: (dict(value) if isinstance(value, dict) else value) for key, value in _DEFAULT_LIST_TRUTH.items()}
    truth["additions_per_week"] *= scale
    first = pd.Timestamp(start).normalize()
    first -= pd.Timedelta(days=first.day_of_week)
    run_in = 52
    week = pd.Timedelta(days=7)
    origin = first - run_in * week
    total = run_in + weeks
    names = list(truth["specialties"])

    arrivals, picking, leaving = (np.random.default_rng([seed, 10 + k]) for k in range(3))

    more_arrivals = np.random.default_rng([seed, 13])  # extra pathways have a stream of their own, so adding them moves nobody else

    def people(count, week_start, opening=False, rng=arrivals):
        """Draw ``count`` people joining in the week from ``week_start`` (or already waiting at it, for the opening list)."""
        joined = week_start + pd.to_timedelta(rng.uniform(0, 7, count), unit="D")
        already = np.where(rng.random(count) < truth["share_joining_with_time_on_the_clock"],
                           rng.gamma(2.0, truth["mean_weeks_already_waited"] / 2.0, count), 0.0)
        if opening:  # people on the list at the outset joined some weeks ago
            joined = week_start - pd.to_timedelta(rng.exponential(16.0, count) * 7, unit="D")
        return pd.DataFrame({
            "joined": joined,
            "clock_start": joined - pd.to_timedelta(already * 7, unit="D"),
            "priority": rng.choice(list(truth["priorities"]), size=count, p=list(truth["priorities"].values())),
            "specialty": rng.choice(names, size=count, p=list(truth["specialties"].values())),
        })

    # everyone who will ever join is drawn first, so that a change made part-way through cannot alter who arrives
    opening = people(int(round(truth["opening_weeks_of_additions"] * truth["additions_per_week"])), origin, opening=True)
    counts = arrivals.poisson(truth["additions_per_week"], total)
    extra = more_arrivals.poisson(truth["additions_per_week"] * max(float(after.get("additions", 1.0)) - 1.0, 0.0), total)
    thinned = arrivals.random((total, int(counts.max()) + 1))
    joining = []
    for w in range(total):
        changed = change_at is not None and w - run_in >= change_at
        batch = people(int(counts[w]), origin + w * week)
        more = people(int(extra[w]), origin + w * week, rng=more_arrivals)
        if changed and after.get("additions", 1.0) < 1:
            batch = batch[thinned[w, : len(batch)] < after["additions"]]
        joining.append(pd.concat([batch, more]) if changed and after.get("additions", 1.0) > 1 else batch)
    everyone = pd.concat([opening, *joining], ignore_index=True)
    joins_in = np.r_[np.full(len(opening), -1), np.repeat(np.arange(total), [len(batch) for batch in joining])]

    joined = everyone["joined"].to_numpy()
    clock = everyone["clock_start"].to_numpy()
    urgent = (everyone["priority"] == "urgent").to_numpy()
    specialty = everyone["specialty"].map({name: k for k, name in enumerate(names)}).to_numpy()
    ended = np.full(len(everyone), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    outcome = np.full(len(everyone), None, dtype=object)
    waiting = np.zeros(len(everyone), dtype=bool)
    waiting[joins_in == -1] = True
    done = np.zeros((total, len(names)), dtype=int)

    for w in range(total):
        week_start, week_end = (origin + w * week).to_datetime64(), (origin + (w + 1) * week).to_datetime64()
        changed = change_at is not None and w - run_in >= change_at
        waiting[joins_in == w] = True
        here = np.flatnonzero(waiting)
        # some leave untreated
        rate = truth["removal_per_week"] * (float(after.get("removals", 1.0)) if changed else 1.0)
        gone = here[leaving.random(len(here)) < rate]
        # the rest are in the draw for this week's treatments, specialty by specialty
        left = np.setdiff1d(here, gone, assume_unique=True)
        weeks_waited = (week_end - clock[left]) / np.timedelta64(7, "D")
        weight = np.where(urgent[left], truth["urgent_weight"], 1.0 + truth["weight_per_week_waited"] * weeks_waited)
        picked = []
        for k, name in enumerate(names):
            mean = truth["additions_per_week"] * truth["specialties"][name] * truth["treatments_per_addition"][name]
            slots = int(picking.poisson(mean * (float(after.get("treatments", 1.0)) if changed else 1.0)))
            pool = np.flatnonzero(specialty[left] == k)
            slots = min(slots, len(pool))
            if slots == 0:
                continue
            if changed and after.get("order") == "longest first":
                chosen = pool[np.argsort(clock[left][pool], kind="stable")[:slots]]
            else:
                chosen = picking.choice(pool, size=slots, replace=False, p=weight[pool] / weight[pool].sum())
            picked.append(left[chosen])
            done[w, k] = slots
        picked = np.concatenate(picked) if picked else np.array([], dtype=int)
        for rows, how in ((gone, "removed"), (picked, "treated")):
            earliest = np.maximum(joined[rows], week_start)  # nobody leaves before they join
            ended[rows] = earliest + (week_end - earliest) * leaving.random(len(rows))
            outcome[rows] = how
            waiting[rows] = False

    last = first + weeks * week
    pathways = everyone.assign(ended=ended, outcome=outcome)
    pathways = pathways[(pathways["ended"].isna() | (pathways["ended"] >= first)) & (pathways["joined"] < last)]
    pathways = pathways.sort_values("joined", kind="stable", ignore_index=True)
    for column in ("joined", "clock_start", "ended"):
        pathways[column] = pathways[column].dt.floor("min")
    pathways["clock_start"] = pathways["clock_start"].where(pathways["clock_start"] <= pathways["joined"], pathways["joined"])
    pathways["ended"] = pathways["ended"].where(pathways["ended"].isna() | (pathways["ended"] >= pathways["joined"]), pathways["joined"])
    pathways.insert(0, "pathway_id", np.arange(1, len(pathways) + 1))
    pathways = pathways[["pathway_id", "joined", "clock_start", "ended", "outcome", "priority", "specialty"]]
    truth["treatments_by_week"] = pd.DataFrame(done[run_in:], columns=names).assign(week=first + np.arange(weeks) * week)
    return WaitingList(pathways=pathways, truth=truth, start=first, end=last)


# ---- theatre sessions --------------------------------------------------------------------------

_DEFAULT_THEATRE_TRUTH: dict[str, Any] = {
    "sessions_per_week": 20.0,
    "session_minutes": 240,
    # what each procedure takes: its average in minutes, and how spread out it is (standard deviation over average)
    "procedures": {
        "Cataract": {"share": 0.40, "minutes": 28.0, "spread": 0.30},
        "Hernia repair": {"share": 0.22, "minutes": 55.0, "spread": 0.35},
        "Knee arthroscopy": {"share": 0.16, "minutes": 45.0, "spread": 0.30},
        "Hip replacement": {"share": 0.14, "minutes": 95.0, "spread": 0.25},
        "Bowel resection": {"share": 0.08, "minutes": 150.0, "spread": 0.30},
    },
    "surgeons": {"A": 0.90, "B": 0.95, "C": 1.0, "D": 1.0, "E": 1.05, "F": 1.15},  # each one's times against the average
    "turnaround_minutes": 14.0,
    "share_starting_on_time": 0.55,
    "minutes_late_when_late": 16.0,
    "booked_to_fill_minutes": 235,  # the planner stops when the booked times and gaps reach this
}


@dataclass
class Theatres:
    """Generated theatre lists, made one case at a time.

    Attributes
    ----------
    cases
        One row per case: its session (``session_id``, with the session's
        planned ``session_start`` and ``session_end``), when it started and
        ended (``case_start``, ``case_end``), the ``procedure``, the
        ``surgeon``, and the minutes it was booked for (``planned_minutes``).
    truth
        The parameters everything was drawn from.
    """

    cases: pd.DataFrame
    truth: dict[str, Any] = field(repr=False)

    def __repr__(self) -> str:
        return f"<synthetic theatres: {self.cases['session_id'].nunique():,} sessions, {len(self.cases):,} cases>"


def make_theatres(seed: int = 0, weeks: int = 52, start: str = "2025-04-07", scale: float = 1.0, absent: float = 0.0) -> Theatres:
    """Generate theatre lists with known durations, turnaround and late starts.

    Each session is four hours, morning or afternoon, and belongs to one
    surgeon. A planner fills it from the procedures in their usual
    proportions, booking each at a round figure near its average, until the
    booked times reach the end. The day then runs: the first case starts on
    time or late, each case takes a time drawn for that procedure and that
    surgeon, and a gap follows it.

    It is made by different code from ``sessions``, so that the tool can be
    tested against it.

    Parameters
    ----------
    seed
        Same seed, same lists.
    weeks
        How many weeks of lists.
    start
        The Monday of the first week, or the Monday before the date given.
    scale
        Multiplies the number of sessions a week. 0.25 is quick, for tests.
    absent
        The chance that a booked case does not go ahead. Above 0, the table
        is one row per booking, with an ``outcome`` column saying
        ``"completed"`` or ``"did not attend"``; a patient who does not come
        takes no time and the next case moves up. A ``booking_id`` column
        tells apart bookings that are otherwise alike. At 0 the table is as it
        always was, with no such column.

    Examples
    --------
    >>> import hospitools as ht
    >>> made = ht.synthetic.make_theatres(seed=1, weeks=4)
    >>> list(made.cases.columns)
    ['session_id', 'session_start', 'session_end', 'case_start', 'case_end', 'procedure', 'surgeon', 'planned_minutes']
    """
    seed = whole_number(seed, "seed", minimum=0)
    weeks = whole_number(weeks, "weeks", minimum=1)
    if not isinstance(scale, (int, float)) or not 0 < scale < float("inf"):
        raise ValueError("scale must be a positive number")
    truth = {key: ({k: (dict(v) if isinstance(v, dict) else v) for k, v in value.items()} if isinstance(value, dict) else value) for key, value in _DEFAULT_THEATRE_TRUTH.items()}
    truth["sessions_per_week"] *= scale
    if isinstance(absent, bool) or not isinstance(absent, (int, float)) or not 0 <= absent < 1:
        raise ValueError("absent must be a chance from 0 to under 1")
    truth["chance_a_booking_does_not_go_ahead"] = float(absent)
    coming = np.random.default_rng([seed, 32])  # its own stream, so that the lists are the same whoever comes
    monday = pd.Timestamp(start).normalize()
    monday -= pd.Timedelta(days=monday.day_of_week)
    planning, running = (np.random.default_rng([seed, 30 + k]) for k in range(2))
    names = list(truth["procedures"])
    shares = [truth["procedures"][name]["share"] for name in names]
    surgeons = list(truth["surgeons"])
    rows, number = [], 0
    for week in range(weeks):
        for _ in range(max(int(planning.poisson(truth["sessions_per_week"])), 1)):
            number += 1
            day = monday + pd.Timedelta(days=7 * week + int(planning.integers(0, 5)))
            opens = day + (pd.Timedelta(hours=8, minutes=30) if planning.random() < 0.5 else pd.Timedelta(hours=13, minutes=30))
            closes = opens + pd.Timedelta(minutes=truth["session_minutes"])
            surgeon = surgeons[int(planning.integers(0, len(surgeons)))]
            booked, total = [], 0.0
            while True:  # the planner adds cases until the booked times reach the end
                name = names[int(planning.choice(len(names), p=shares))]
                slot = 5 * round(truth["procedures"][name]["minutes"] / 5)
                extra = slot + (truth["turnaround_minutes"] if booked else 0)
                if total + extra > truth["booked_to_fill_minutes"]:
                    if booked:
                        break
                    continue  # too long to be the only case: try another
                booked.append((name, slot))
                total += extra
            on_time = running.random() < truth["share_starting_on_time"]
            clock = opens + pd.Timedelta(minutes=float(running.uniform(0, 4) if on_time else 4 + running.exponential(truth["minutes_late_when_late"] - 4)))
            for name, slot in booked:
                if absent and coming.random() < absent:
                    rows.append((f"S{number:05d}", opens, closes, pd.NaT, pd.NaT, name, surgeon, slot, "did not attend"))
                    continue
                about = truth["procedures"][name]
                sigma = np.sqrt(np.log(1 + about["spread"] ** 2))
                minutes = float(running.lognormal(np.log(about["minutes"] * truth["surgeons"][surgeon]) - sigma**2 / 2, sigma))
                ends = clock + pd.Timedelta(minutes=minutes)
                rows.append((f"S{number:05d}", opens, closes, clock, ends, name, surgeon, slot, "completed"))
                clock = ends + pd.Timedelta(minutes=float(running.gamma(4.0, truth["turnaround_minutes"] / 4.0)))
    cases = pd.DataFrame(rows, columns=["session_id", "session_start", "session_end", "case_start", "case_end", "procedure", "surgeon", "planned_minutes", "outcome"])
    cases["order"] = np.arange(len(cases))  # bookings keep their place on the list, whether or not they have a time
    for column in ("case_start", "case_end"):
        cases[column] = cases[column].dt.round("s")
    cases = cases.sort_values(["session_start", "session_id", "order"], kind="stable", ignore_index=True).drop(columns="order")
    if not absent:
        cases = cases.drop(columns="outcome")
    else:  # two patients who both miss the same procedure on the same list are two bookings, and the table has to say so
        cases.insert(0, "booking_id", [f"B{number:06d}" for number in range(1, len(cases) + 1)])
    return Theatres(cases=cases, truth=truth)
