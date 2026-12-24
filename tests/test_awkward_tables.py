"""Awkward inputs. For each, a tool must give the right answer, fail a named check, or refuse by name.

What it must never do is return a plausible wrong answer with every check
passing, or fall over with an error from deep inside pandas or numpy.
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import hospitools as ht


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=1, days=150, scale=0.2)


def daily(n=120, value=None):
    days = pd.date_range("2026-01-05", periods=n, freq="D")
    return pd.DataFrame({"day": days, "value": (np.arange(n) % 7 + 5.0) if value is None else value})


# ---- the four tools, each run on a table of stays -----------------------------------------------


def run_occupancy(spells, hospital):
    return ht.occupancy(spells, group="ward_group", period_start=hospital.start)


def run_beds(spells, hospital):
    return ht.beds(spells, group="ward_group", period_start=hospital.start, period_end=hospital.end, runs=20, horizon=30, refits=2)


def run_forecast(spells, hospital):
    return ht.forecast(spells, when="admitted", period_start=hospital.start, period_end=hospital.end, horizon=14)


def run_compare(spells, hospital):
    return ht.compare(spells, outcome="age", group="ward_group", resamples=200)


def run_event_times(spells, hospital):
    return ht.event_times(spells, start="admitted", end="discharged", group="ward_group", at=[7], period_end=hospital.end)


def run_spc(spells, hospital):
    return ht.spc(spells, when="admitted", freq="W", period_start=hospital.start, period_end=hospital.end)


TOOLS = {"occupancy": run_occupancy, "beds": run_beds, "forecast": run_forecast, "compare": run_compare,
         "event_times": run_event_times, "spc": run_spc}
ONE_DATE_COLUMN = ("forecast", "spc")


def as_text(spells, pattern):
    return spells.assign(admitted=spells["admitted"].dt.strftime(pattern), discharged=spells["discharged"].dt.strftime(pattern))


def in_zone(spells, zone):
    def put(column):
        return column.dt.tz_localize(zone, ambiguous="NaT", nonexistent="shift_forward")

    return spells.assign(admitted=put(spells["admitted"]), discharged=put(spells["discharged"]))


# Different ways of holding the same data: the answer must not change.
SAME_DATA = {
    "rows in another order": lambda s: s.sample(frac=1, random_state=0),
    "every row with the same index label": lambda s: s.set_axis(np.zeros(len(s), dtype=int)),
    "text index": lambda s: s.set_axis([f"row {i}" for i in range(len(s))]),
    "dates as ISO text": lambda s: as_text(s, "%Y-%m-%d %H:%M"),
    "dates as ISO text with T": lambda s: as_text(s, "%Y-%m-%dT%H:%M:%S"),
    "dates as UK text": lambda s: as_text(s, "%d/%m/%Y %H:%M"),
    "dates as UK text with dashes": lambda s: as_text(s, "%d-%m-%Y %H:%M"),
    "dates as US text": lambda s: as_text(s, "%m/%d/%Y %H:%M"),
    "dates with month names": lambda s: as_text(s, "%d %b %Y %H:%M"),
    "dates carrying a time zone": lambda s: in_zone(s, "UTC"),
    "ward as a category with an unused level": lambda s: s.assign(
        ward_group=pd.Categorical(s["ward_group"], categories=["Medical", "Surgical", "Elderly care", "Maternity"])
    ),
    "pyarrow-backed columns": lambda s: s.convert_dtypes(dtype_backend="pyarrow"),
    "pyarrow-backed columns with dates as text": lambda s: as_text(s, "%Y-%m-%d %H:%M").convert_dtypes(dtype_backend="pyarrow"),
    "pyarrow-backed columns with a time zone": lambda s: in_zone(s, "UTC").convert_dtypes(dtype_backend="pyarrow"),
    "nullable pandas types": lambda s: s.convert_dtypes(),
    "an unrelated column called start": lambda s: s.assign(start="x", end="y", group="z", when="w", outcome="o"),
}


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("shape", SAME_DATA)
def test_the_same_data_held_differently_gives_the_same_answer(hospital, tool, shape):
    if "pyarrow" in shape:
        pytest.importorskip("pyarrow")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = TOOLS[tool](hospital.spells, hospital)
        got = TOOLS[tool](SAME_DATA[shape](hospital.spells), hospital)
    pd.testing.assert_frame_equal(got.to_frame(), expected.to_frame(), check_dtype=False, check_categorical=False)
    assert got.headline == expected.headline
    if "time zone" in shape and tool != "compare":
        assert any("time zone" in line for line in got.assumptions)  # said, not done quietly


# Tables no tool can use: each must be refused with a message that names the problem.
REFUSED = {
    "no rows": (lambda s: s.iloc[:0], "no rows|only one group"),
    "not a table": (lambda s: s.to_dict("list"), "expected a pandas DataFrame"),
    "dates that could be day-first or month-first": (
        lambda s: as_text(s[(s["admitted"].dt.day <= 12) & (s["discharged"].dt.day <= 12)], "%d/%m/%Y %H:%M"),
        "could be day-first or month-first",
    ),
    "day-first and month-first dates mixed": (
        lambda s: s.assign(admitted=np.where(np.arange(len(s)) % 2 == 0, s["admitted"].dt.strftime("%d/%m/%Y"), s["admitted"].dt.strftime("%m/%d/%Y")), discharged=pd.NaT),
        "mixes day-first and month-first",
    ),
    "dates as numbers": (lambda s: s.assign(admitted=np.arange(len(s)), discharged=np.arange(len(s)) + 3), "holds numbers, not dates"),
    "dates that are not dates": (lambda s: s.assign(admitted="soon"), "not dates"),
    "one date column with a time zone, one without": (lambda s: s.assign(admitted=s["admitted"].dt.tz_localize("UTC")), "carry a time zone"),
    "a column that is not there": (lambda s: s.drop(columns=["admitted"]), "missing column for role"),
}


# a tool that reads one date column has no quarrel with a table whose two date columns disagree
REFUSALS = [
    (tool, problem)
    for problem in REFUSED
    for tool in ("occupancy", "beds", "forecast", "event_times", "spc")
    if not (tool in ONE_DATE_COLUMN and problem == "one date column with a time zone, one without")
]


@pytest.mark.parametrize("tool, problem", REFUSALS)
def test_unusable_tables_are_refused_by_name(hospital, tool, problem):
    change, message = REFUSED[problem]
    with pytest.raises((ht.ColumnError, ValueError), match=message):
        TOOLS[tool](change(hospital.spells), hospital)


def test_two_digit_dates_are_read_the_uk_way_only_when_the_column_proves_it():
    stays = pd.DataFrame({"admitted": ["03/04/2026 09:00", "25/04/2026 10:00"], "discharged": ["05/04/2026 12:00", "28/04/2026 09:00"]})
    days = ht.length_of_stay(stays, "admitted", "discharged")
    assert days.tolist() == pytest.approx([2.125, 2 + 23 / 24])  # 3 April, not 4 March
    with pytest.raises(ht.ColumnError, match="could be day-first or month-first"):
        ht.length_of_stay(stays.iloc[:1], "admitted", "discharged")
    blank = pd.DataFrame({"admitted": ["2026-04-03 09:00", "2026-04-04 09:00"], "discharged": ["2026-04-05 09:00", "  "]})
    assert ht.length_of_stay(blank, "admitted", "discharged").isna().tolist() == [False, True]  # a blank end is an open stay


# ---- arguments ---------------------------------------------------------------------------------


def test_arguments_are_checked_before_any_work(hospital):
    spells, period = hospital.spells, dict(period_start=hospital.start, period_end=hospital.end)
    bad_calls = {
        "horizon must be a whole number": lambda: ht.beds(spells, horizon=30.5, **period),
        "horizon must be at least 1": lambda: ht.beds(spells, horizon=0, **period),
        "runs must be at least 10": lambda: ht.beds(spells, runs=3, **period),
        "refits must be at least 0": lambda: ht.beds(spells, refits=-1, **period),
        "seed must be a whole number": lambda: ht.beds(spells, seed=None, **period),
        "seed must be at least 0": lambda: ht.compare(spells, "age", "ward_group", seed=-1),
        "cover must be two shares": lambda: ht.beds(spells, cover=0.85, **period),
        "period_start must be a date": lambda: ht.occupancy(spells, period_start="last Tuesday"),
        "period_end must be a date": lambda: ht.forecast(spells, when="admitted", period_end="soon"),
        "freq must be a fixed step": lambda: ht.occupancy(spells, freq="W"),
        "holidays must be dates": lambda: ht.forecast(daily(), when="day", value="value", holidays=["Christmas"]),
        "adjust cannot include the outcome": lambda: ht.compare(spells, "age", "ward_group", adjust="age"),
        "outcome and group are the same": lambda: ht.compare(spells, "ward_group", "ward_group"),
        "two scenarios share a name": lambda: ht.beds(spells, scenarios=[ht.Scenario("a", stay=0.9), ht.Scenario("a", stay=0.8)], **period),
        "'baseline' is the name": lambda: ht.Scenario("baseline", stay=0.9),
        "a scenario needs a name": lambda: ht.Scenario(" "),
        "long_stay must be": lambda: ht.Scenario("a", long_stay=(21,)),
        "no more than the threshold": lambda: ht.Scenario("a", long_stay=(7, 30, 1.0)),
        "long_stay share": lambda: ht.Scenario("a", long_stay=(21, 14, 2.0)),
        "days must be a whole number": lambda: ht.synthetic.make_hospital(days=10.5),
        "scale must be a positive number": lambda: ht.synthetic.make_hospital(scale=0),
    }
    for message, call in bad_calls.items():
        with pytest.raises(ValueError, match=message):
            call()
    # a whole number written as a decimal is fine, and so is a time zone on the period
    assert ht.beds(spells, horizon=30.0, runs=20.0, **period).to_frame()["time"].nunique() == 30
    zoned = ht.occupancy(spells, period_start=pd.Timestamp(hospital.start, tz="UTC"))
    assert zoned.headline == ht.occupancy(spells, period_start=hospital.start).headline
    as_text = ht.compare(hospital.ed_attendances, "admitted", "acuity", reference="3")  # "3" for the group numbered 3
    assert as_text.headline["compared with"] == "3" and len(as_text.to_frame()) == 4


# ---- tables that run, but should not pass unremarked -------------------------------------------


def failed(result):
    return result.diagnostics().query("not passed")["check"].tolist()


def test_an_extract_duplicated_by_a_join_is_flagged(hospital):
    spells = hospital.spells
    doubled = pd.concat([spells, spells])
    assert "no row is an exact copy of another" in failed(ht.occupancy(doubled, period_start=hospital.start))
    assert "no row is an exact copy of another" in failed(run_beds(doubled, hospital))
    assert "no row is an exact copy of another" in failed(run_compare(doubled, hospital))
    assert "no row is an exact copy of another" not in failed(ht.occupancy(spells, period_start=hospital.start))
    # with nothing but dates in the table, two patients can share them: not a fault
    dates_only = pd.concat([spells[["admitted", "discharged"]]] * 2)
    assert "no row is an exact copy of another" not in failed(ht.occupancy(dates_only, period_start=hospital.start))
    # for events being counted, identical rows are ordinary
    assert "no row is an exact copy of another" not in failed(ht.forecast(pd.concat([daily(), daily()]), when="day"))


def test_a_table_of_daily_totals_is_not_quietly_counted_as_events():
    totals = daily()
    counted = ht.forecast(totals, when="day")
    assert failed(counted) == ["rows are events to be counted"]
    assert "value=" in counted.diagnostics().query("not passed")["detail"].iloc[0]
    assert ht.forecast(totals, when="day", value="value").ok


def test_daily_data_forecast_by_the_hour_is_flagged():
    assert "the times have a time of day" in failed(ht.forecast(daily(), when="day", value="value", freq="h"))
    hours = pd.date_range("2026-01-05", periods=24 * 7 * 6, freq="h")
    hourly = pd.DataFrame({"hour": hours, "value": 3.0 + hours.hour % 4})
    assert "the times have a time of day" not in failed(ht.forecast(hourly, when="hour", value="value", freq="h"))


def test_a_period_that_is_mostly_empty_is_flagged():
    two_days = pd.DataFrame({"day": pd.to_datetime(["2016-01-05", "2026-01-05"])})
    assert "no long gaps in the data" in failed(ht.forecast(two_days, when="day"))
    early = ht.forecast(daily(), when="day", value="value", period_start="2024-01-01")
    assert "no long gaps in the data" in failed(early)
    assert "period_start" in early.diagnostics().query("not passed")["detail"].iloc[0]


def test_values_that_cannot_be_used_are_refused():
    table = daily()
    with pytest.raises(ht.ColumnError, match="infinite values"):
        ht.forecast(table.assign(value=table["value"].where(table.index != 5, np.inf)), when="day", value="value")
    with pytest.raises(ht.ColumnError, match="is empty in 14 rows"):
        ht.forecast(table.assign(value=table["value"].where(table.index % 9 != 0)), when="day", value="value")
    with pytest.raises(ht.ColumnError, match="holds dates or durations"):
        ht.forecast(table, when="day", value="day")
    with pytest.raises(ht.ColumnError, match="not numbers"):
        ht.forecast(table.assign(value="lots"), when="day", value="value")
    stays = pd.DataFrame({"ward": np.repeat(["A", "B"], 50), "nights": np.r_[np.arange(99.0), np.inf]})
    with pytest.raises(ht.ColumnError, match="infinite values"):
        ht.compare(stays, "nights", "ward", resamples=200)
    assert ht.forecast(table.assign(value=table["value"].astype(str)), when="day", value="value").ok  # numbers as text are numbers


# ---- extremes that should simply work ----------------------------------------------------------


def test_extreme_but_valid_inputs_work(hospital):
    spells, period = hospital.spells, dict(period_start=hospital.start, period_end=hospital.end)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for value in (0.0, 7.0, 1e12 + np.arange(120.0) % 7, -np.arange(120.0)):
            ahead = ht.forecast(daily(value=value), when="day", value="value", how="mean").to_frame().query("kind == 'forecast'")
            assert np.isfinite(ahead[["value", "lower", "upper"]].to_numpy()).all()
        assert len(ht.forecast(daily(60), when="day", value="value", horizon=200).to_frame().query("kind == 'forecast'")) == 200
        assert ht.forecast(daily(), when="day", value="value", horizon=1, under_cost=1e6, level=0.999).ok

        nobody_leaves = ht.beds(spells.assign(discharged=pd.NaT), runs=20, horizon=30, refits=0, **period)
        assert "simulation matches occupancy in the data" in failed(nobody_leaves)
        home_same_day = ht.beds(spells.assign(discharged=spells["admitted"] + pd.Timedelta(minutes=30)), runs=20, horizon=30, refits=0, **period)
        assert home_same_day.headline["mean occupied"] < 2  # only the few who arrive just before midnight are in at midnight
        scenarios = [ht.Scenario("no admissions", admissions=0), ht.Scenario("tiny stays", stay=0.01), ht.Scenario("long stays", stay=5)]
        compared = ht.beds(spells, runs=20, horizon=30, refits=0, scenarios=scenarios, **period).details["scenarios"].set_index("scenario")
        assert compared.loc["no admissions", "mean occupied"] == 0
        assert compared.loc["tiny stays", "mean occupied"] < compared.loc["baseline", "mean occupied"] < compared.loc["long stays", "mean occupied"]

        flat = ht.compare(spells.assign(nights=3.0), "nights", "ward_group", resamples=200).to_frame()
        assert (flat["difference"] == 0).all() and not flat["clear difference"].any()
        lone = pd.concat([spells, spells.iloc[:1].assign(ward_group="Solo")])
        assert "every group has enough rows" in failed(ht.compare(lone, "age", "ward_group", resamples=200))
        assert "few enough comparisons to read one by one" in failed(ht.compare(spells.assign(g=spells["spell_id"] % 60), "age", "g", resamples=200))

        every_quarter_hour = ht.occupancy(spells.iloc[:300], freq="15min").to_frame()
        assert every_quarter_hour["time"].diff().dropna().eq(pd.Timedelta(minutes=15)).all()
        assert ht.occupancy(spells.assign(discharged=spells["admitted"]), period_start=hospital.start).to_frame()["occupied"].eq(0).all()

    tiny = ht.synthetic.make_hospital(days=1, scale=0.01)
    assert tiny.spells.columns.tolist() == hospital.spells.columns.tolist()
