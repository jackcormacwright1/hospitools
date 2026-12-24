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
        The parameters everything was drawn from.
    start, end
        The period covered.
    """

    spells: pd.DataFrame
    ed_attendances: pd.DataFrame
    truth: dict[str, Any] = field(repr=False)
    start: pd.Timestamp
    end: pd.Timestamp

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

    return Hospital(spells=spells, ed_attendances=ed, truth=truth, start=period_start, end=period_end)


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
