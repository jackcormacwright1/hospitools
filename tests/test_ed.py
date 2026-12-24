"""ed: the emergency department simulator, tested against a synthetic department whose queue is real and known."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
from hospitools.ed import _serve
from hospitools.queueing import _row as erlang

HOURS = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def department():
    return ht.synthetic.make_ed(seed=1, days=84)


@pytest.fixture(scope="module")
def result(department):
    return ht.ed(
        department.attendances, group="stream", staff=department.staff, minutes=department.minutes,
        scenarios=[ht.Scenario("one more clinician", staff=1), ht.Scenario("10% more arrivals", admissions=1.1)],
    )


def within(table, hours=4):
    return float((((table["departed"] - table["arrived"]) / HOURS) <= hours).mean())


def mean_wait(table):
    return float(((table["seen"] - table["arrived"]) / pd.Timedelta(minutes=1)).mean())


# ---- the queue itself ---------------------------------------------------------------------------


@pytest.mark.parametrize("arrivals, service, servers", [(6, 1 / 3, 3), (10, 0.5, 6), (2, 0.4, 1), (20, 0.25, 7)])
def test_the_queue_gives_what_the_formula_gives_when_the_formula_applies(arrivals, service, servers):
    rng = np.random.default_rng(servers)
    n = 300_000
    arrived = np.cumsum(rng.exponential(1 / arrivals, n))
    wait = (_serve(arrived, rng.exponential(service, n), np.array([servers])) - arrived)[n // 20 :]
    known = erlang(arrivals, service, servers, 0.25)
    assert wait.mean() == pytest.approx(known["mean wait"], rel=0.08)
    assert (wait > 0).mean() == pytest.approx(known["chance of waiting"], abs=0.02)
    assert (wait <= 0.25).mean() == pytest.approx(known["share waiting no longer than the limit"], abs=0.02)


@pytest.mark.parametrize("staff", [None, [0] * 6 + [4] * 4 + [13] * 8 + [5] * 6, [9] * 24, [2] * 8 + [14] * 16])
def test_the_queue_agrees_patient_by_patient_with_a_simulation_written_another_way(staff):
    """make_ed works through a list of events; ed works through the patients in turn. Same patients, same rota, same answer."""
    made = ht.synthetic.make_ed(seed=3, days=40, staff=staff)
    table = made.attendances
    arrived = ((table["arrived"] - made.start) / HOURS).to_numpy()
    seen = ((table["seen"] - made.start) / HOURS).to_numpy()
    mine = _serve(arrived, made.truth["hours_with_clinician"], np.array(made.staff))
    assert np.abs(mine - seen).max() < 1.1 / 3600  # the table holds times to the second
    assert (np.diff(mine) >= 0).all()  # seen in the order they arrived


def test_a_pace_by_hour_changes_how_long_a_patient_takes_by_the_hour_they_start_in():
    took = np.zeros(3)
    seen = _serve(np.array([0.1, 1.2, 1.3]), np.array([1.0, 1.0, 1.0]), np.array([1, 1]), pace=np.array([0.5, 2.0]), took=took)
    assert seen.tolist() == [0.1, 1.2, 3.2] and took.tolist() == [0.5, 2.0, 2.0]  # the third starts at an odd hour, where the pace is 2


def test_a_clinician_finishes_the_patient_they_are_with_and_nobody_starts_until_there_is_room():
    # two on duty in the first hour, one after. Three patients arrive at once; the first two take 1.5 and 2.5 hours.
    seen = _serve(np.array([0.0, 0.0, 0.0]), np.array([1.5, 2.5, 1.0]), np.array([2, 1, 1, 1]))
    assert seen.tolist() == [0.0, 0.0, 2.5]  # at 1.5 one is free, but the other is still busy and only one is on duty now
    assert _serve(np.array([0.5]), np.array([1.0]), np.array([0, 0, 3])).tolist() == [2.0]  # nobody on duty until hour 2


# ---- the whole tool against a department with known answers -----------------------------------------


def test_the_simulated_department_matches_the_table(result, department):
    assert result.ok, result.diagnostics()
    seen = within(department.attendances)
    assert result.headline["share leaving within 4 hours"] == pytest.approx(seen, abs=0.02)
    assert result.headline["share leaving within 4 hours, in your table"] == pytest.approx(seen, abs=5e-4)
    assert result.headline["mean wait for a clinician (minutes)"] == pytest.approx(mean_wait(department.attendances), rel=0.25)
    fit = result.details["fit"]
    medians = fit[fit["measure"] == "50% leave within (hours)"]
    assert medians["simulated"].to_numpy() == pytest.approx(medians["in your table"].to_numpy(), rel=0.05)
    assert set(fit["group"]) == {"majors", "minors", "all"}


def test_what_a_scenario_does_is_what_it_does_in_the_true_department(result, department):
    """The truth is known by making the same department again with the change made for real."""
    truth = ht.synthetic.make_ed(seed=1, days=336).attendances
    more_staff = ht.synthetic.make_ed(seed=1, days=336, staff=[n + 1 for n in department.staff]).attendances
    more_demand = ht.synthetic.make_ed(seed=1, days=336, demand=1.1).attendances
    compared = result.details["compared"].set_index("scenario")
    share, wait = "change in share leaving within 4 hours", "change in mean wait (minutes)"
    assert compared.loc["one more clinician", share] == pytest.approx(within(more_staff) - within(truth), abs=0.015)
    assert compared.loc["one more clinician", wait] == pytest.approx(mean_wait(more_staff) - mean_wait(truth), rel=0.25)
    assert compared.loc["10% more arrivals", share] == pytest.approx(within(more_demand) - within(truth), abs=0.03)
    assert compared.loc["10% more arrivals", wait] == pytest.approx(mean_wait(more_demand) - mean_wait(truth), rel=0.3)
    # and each true change lies inside the range given for it
    for name, real in (("one more clinician", within(more_staff) - within(truth)), ("10% more arrivals", within(more_demand) - within(truth))):
        assert compared.loc[name, share + " low"] - 0.01 <= real <= compared.loc[name, share + " high"] + 0.01


def test_more_clinicians_never_make_any_patient_wait_longer_and_fewer_never_shorter(department):
    made = ht.ed(
        department.attendances, group="stream", staff=department.staff, minutes=department.minutes, refits=0, weeks=8,
        scenarios=[ht.Scenario("more in the evening", staff=[0] * 16 + [2] * 8), ht.Scenario("one fewer overnight", staff=[-1] * 8 + [0] * 16)],
    )
    checks = {c.name: c.passed for c in made.checks}
    assert checks["no patient waits longer under 'more in the evening'"] is True
    assert checks["no patient waits less under 'one fewer overnight'"] is True
    compared = made.details["compared"].set_index("scenario")
    assert compared.loc["more in the evening", "change in mean wait (minutes)"] < 0 < compared.loc["one fewer overnight", "change in mean wait (minutes)"]
    hours = made.to_frame()
    evening = hours[(hours["scenario"] == "more in the evening") & (hours["hour"] == 18)]["staff on duty"].iloc[0]
    assert evening == department.staff[18] + 2


def test_a_scenario_that_changes_nothing_gives_the_baseline_exactly(department):
    made = ht.ed(
        department.attendances, staff=department.staff, minutes=35, refits=0, weeks=6,
        scenarios=[ht.Scenario("nothing", admissions=1.0), ht.Scenario("a few more", admissions=1.02)],
    )
    compared = made.details["compared"].set_index("scenario")
    assert compared.loc["nothing", "mean wait (minutes)"] == compared.loc["baseline", "mean wait (minutes)"]
    assert 0 < compared.loc["a few more", "change in mean wait (minutes)"]
    assert compared.loc["a few more", "attendances per day"] == pytest.approx(1.02 * compared.loc["baseline", "attendances per day"], rel=0.01)


def test_a_table_with_no_queue_in_it_fails_the_check_that_the_waits_can_be_seen():
    """The ordinary synthetic hospital's time in department has nothing to do with how busy it is."""
    hospital = ht.synthetic.make_hospital(seed=1, days=120)
    made = ht.ed(hospital.ed_attendances, staff=[6] * 8 + [12] * 4 + [14] * 8 + [10] * 4, minutes=40, refits=0, weeks=8)
    check = {c.name: c for c in made.checks}["the waits the model has can be seen in your table"]
    assert check.passed is False and "should not be relied on" in check.detail
    assert {c.name: c.passed for c in made.checks}["the simulated department matches the one in your table"] is True


def test_minutes_too_high_for_the_times_in_the_table_fail_a_check_or_are_refused(department):
    quick = department.attendances.assign(departed=department.attendances["arrived"] + pd.Timedelta(minutes=20))
    made = ht.ed(quick, staff=department.staff, minutes=30, refits=0, weeks=6)
    checks = {c.name: c for c in made.checks}
    assert checks["there is time left once waiting and the clinician are taken off"].passed is False
    assert checks["the simulated department matches the one in your table"].passed is False
    with pytest.raises(ht.ColumnError, match="queue would grow without end"):
        ht.ed(department.attendances, staff=department.staff, minutes=90, refits=0)
    with pytest.raises(ValueError, match="no steady answer"):
        ht.ed(department.attendances, staff=department.staff, minutes=36, refits=0, scenarios=[ht.Scenario("surge", admissions=1.5)])


# ---- nothing but the data decides the answer ----------------------------------------------------------


def test_the_same_data_give_the_same_answer_whatever_the_order_or_the_names(department):
    table = department.attendances
    settings = dict(staff=department.staff, refits=4, weeks=6, scenarios=[ht.Scenario("one more", staff=1), ht.Scenario("more majors", admissions=1.05, groups="majors")])
    one = ht.ed(table, group="stream", minutes=department.minutes, **settings)
    shuffled = ht.ed(table.sample(frac=1, random_state=4), group="stream", minutes=department.minutes, **settings)
    renamed_table = table.assign(stream=table["stream"].map({"majors": "zebra", "minors": "aardvark"}))
    renamed = ht.ed(
        renamed_table, group="stream", minutes={"zebra": 50, "aardvark": 25}, staff=department.staff, refits=4, weeks=6,
        scenarios=[ht.Scenario("staff up", staff=1), ht.Scenario("zebra up", admissions=1.05, groups="zebra")],
    )
    numbers = one.details["compared"].drop(columns="scenario").to_numpy(dtype=float)
    assert np.allclose(numbers, shuffled.details["compared"].drop(columns="scenario").to_numpy(dtype=float), equal_nan=True, rtol=1e-12, atol=1e-12)
    assert np.allclose(numbers, renamed.details["compared"].drop(columns="scenario").to_numpy(dtype=float), equal_nan=True, rtol=1e-12, atol=1e-12)
    assert one.headline == shuffled.headline == renamed.headline
    again = ht.ed(table, group="stream", minutes=department.minutes, **settings)
    assert again.headline == one.headline
    other_seed = ht.ed(table, group="stream", minutes=department.minutes, seed=5, **settings)
    assert other_seed.headline != one.headline


def test_ranges_come_from_the_refits_as_they_are_and_a_scenario_given_as_a_range_is_drawn(department):
    made = ht.ed(
        department.attendances, staff=department.staff, minutes=36, refits=10, weeks=9,
        scenarios=[ht.Scenario("growth", admissions=(1.0, 1.08))],
    )
    compared = made.details["compared"].set_index("scenario")
    low, high = compared.loc["growth", "change in mean wait (minutes) low"], compared.loc["growth", "change in mean wait (minutes) high"]
    assert 0 <= low < compared.loc["growth", "change in mean wait (minutes)"] < high  # more arrivals cannot shorten the wait in any refit
    assert made.settings["refits_usable"] == 10 and made.settings["scenario size drawn from a range: growth"] is True
    assert "range" in made.details["scenarios"]["admissions multiplied by"].iloc[0] or "to" in str(made.details["scenarios"]["admissions multiplied by"].iloc[0])
    none = ht.ed(department.attendances, staff=department.staff, minutes=36, refits=0, weeks=6)
    assert "share leaving within 4 hours, range" not in none.headline and any("refits=0" in line for line in none.assumptions)


def test_how_far_the_answer_leans_on_the_minutes_is_shown(result):
    lean = result.details["if the minutes were different"]
    one = lean[lean["scenario"] == "one more clinician"].set_index("minutes multiplied by")
    assert abs(one.loc[0.8, "change in mean wait (minutes)"]) < abs(one.loc[1.0, "change in mean wait (minutes)"])
    assert np.isnan(one.loc[1.2, "change in mean wait (minutes)"]) and "more work arrives" in one.loc[1.2, "note"]
    assert any("leans on it" in line for line in result.assumptions)


# ---- inputs -----------------------------------------------------------------------------------------------


def test_staff_can_be_given_four_ways_and_means_the_same(department):
    table = department.attendances
    by_hour = department.staff
    as_table = pd.DataFrame({"hour": range(24), "staff": by_hour})
    by_week = pd.DataFrame({"weekday": np.repeat(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], 24), "hour": list(range(24)) * 7, "staff": by_hour * 7})
    results = [ht.ed(table, staff=s, minutes=36, refits=0, weeks=5).headline for s in (by_hour, as_table.sample(frac=1, random_state=1), by_hour * 7, by_week)]
    assert results[0] == results[1] == results[2] == results[3]
    flat = ht.ed(table, staff=9, minutes=36, refits=0, weeks=5)
    assert flat.to_frame()["staff on duty"].eq(9).all()


@pytest.mark.parametrize(
    "arguments, error, message",
    [
        (dict(minutes=30), ValueError, "ed needs staff="),
        (dict(staff=8), ValueError, "ed needs minutes="),
        (dict(staff=8.5, minutes=30), ValueError, "whole number"),
        (dict(staff=[8] * 23, minutes=30), ValueError, "24 numbers"),
        (dict(staff=[0] * 24, minutes=30), ValueError, "nobody would ever be seen"),
        (dict(staff=8, minutes=-3), ValueError, "positive number of minutes"),
        (dict(staff=8, minutes={"majors": 50}), ValueError, "needs group="),
        (dict(staff=8, minutes={"majors": 50}, group="stream"), ValueError, "no minutes for"),
        (dict(staff=8, minutes=30, target=0), ValueError, "target must be"),
        (dict(staff=8, minutes=30, weeks=2), ValueError, "weeks must be at least 4"),
        (dict(staff=8, minutes=30, scenarios=[ht.Scenario("s", stay=0.9)]), ValueError, "ed cannot simulate"),
        (dict(staff=8, minutes=30, scenarios=[ht.Scenario("s", admissions=2.5)]), ValueError, "more than doubles"),
        (dict(staff=8, minutes=30, group="stream", scenarios=[ht.Scenario("s", admissions=1.1, groups="resus")]), ValueError, "not in the data"),
        (dict(staff=pd.DataFrame({"hour": range(24), "people": 8}), minutes=30), ValueError, "staff table has columns"),
        (dict(staff=[2] * 8 + [9] * 16, minutes=30, scenarios=[ht.Scenario("s", staff=-3)]), ValueError, "more clinicians than are on duty at hour 0"),
        (dict(staff=9, minutes=30, group="stream", scenarios=[ht.Scenario("s", staff=1, groups="majors")]), ValueError, "shared by"),
        (dict(staff=8, minutes=30, period_end="2025-04-12"), ht.ColumnError, "at least 14 whole days"),
    ],
)
def test_what_is_refused_and_why(department, arguments, error, message):
    with pytest.raises(error, match=message):
        ht.ed(department.attendances, refits=0, **arguments)


def test_awkward_tables(department):
    table = department.attendances
    with pytest.raises(ht.ColumnError, match="before"):
        ht.ed(table.assign(departed=table["arrived"] - pd.Timedelta(minutes=5)), staff=9, minutes=30)
    with pytest.raises(ht.ColumnError, match="called 'all'"):
        ht.ed(table.assign(stream="all"), group="stream", staff=9, minutes=30)
    open_ended = table.copy()
    open_ended.loc[open_ended.index[-40:], "departed"] = pd.NaT
    made = ht.ed(open_ended, staff=department.staff, minutes=36, refits=0, weeks=5, period_end=department.end)
    assert any("40 rows have no 'departed'" in line for line in made.assumptions)
    text = table.assign(arrived=table["arrived"].dt.strftime("%Y-%m-%d %H:%M:%S"), departed=table["departed"].dt.strftime("%Y-%m-%d %H:%M:%S"))
    assert ht.ed(text, staff=department.staff, minutes=36, refits=0, weeks=5).headline == ht.ed(table, staff=department.staff, minutes=36, refits=0, weeks=5).headline


def test_the_result_has_every_part_and_can_be_drawn_and_saved(result, tmp_path):
    hours = result.to_frame()
    assert set(hours["scenario"]) == {"baseline", "one more clinician", "10% more arrivals"} and len(hours) == 72
    assert (hours["in department, quiet day"] <= hours["in department, typical day"]).all()
    assert (hours["in department, typical day"] <= hours["in department, busy day"]).all()
    assert result.settings["tool"] == "ed" and result.settings["minutes"] == "majors: 50, minors: 25"
    assert {"compared", "fit", "by group", "scenarios", "if the minutes were different"} <= set(result.details)
    assert "staff added" in result.details["scenarios"].columns
    import matplotlib

    matplotlib.use("Agg")
    result.plot()
    result.plot(backend="plotly")
    pytest.importorskip("openpyxl")
    result.to_excel(tmp_path / "ed.xlsx")
    with pd.ExcelFile(tmp_path / "ed.xlsx") as book:
        assert {"Summary", "Results", "Compared", "Fit"} <= set(book.sheet_names)


def test_a_staffing_change_is_not_something_beds_can_simulate():
    hospital = ht.synthetic.make_hospital(seed=1, days=60, scale=0.2)
    with pytest.raises(ValueError, match="beds cannot simulate"):
        ht.beds(hospital.spells, scenarios=[ht.Scenario("one more", staff=1)], runs=10, refits=0)
    assert ht.Scenario("a", stay=0.9).key() == 558659301  # scenarios from before staff existed keep the random numbers they had


def test_a_refit_is_made_of_whole_weeks_of_the_table_each_used_as_it_was(department, monkeypatch):
    """Every reshuffled copy must cover the same number of days with no day used twice over or left empty."""
    import sys

    module = sys.modules["hospitools.ed"]  # ht.ed is the function; this is the file it lives in

    seen = []
    real = module._fit

    def spy(data, begin, days, *rest):
        seen.append((days, data["start"].min(), data["start"].max(), len(data), data["start"].dt.normalize().nunique()))
        return real(data, begin, days, *rest)

    monkeypatch.setattr(module, "_fit", spy)
    table = department.attendances[department.attendances["arrived"] < department.start + pd.Timedelta(days=45)]  # six weeks and three days
    ht.ed(table, staff=department.staff, minutes=36, refits=5, weeks=6)
    main, copies = seen[0], seen[1:]
    assert main[0] == 45 and len(copies) == 5
    for days, first, last, rows, distinct in copies:
        assert days == 42 and distinct == 42
        assert first >= department.start and last < department.start + pd.Timedelta(days=42)


# ---- capacity learned from when patients were first seen (seen=) ------------------------------------------


@pytest.fixture(scope="module")
def learned(department):
    return ht.ed(
        department.attendances, group="stream", seen="seen", staff=department.staff,
        scenarios=[ht.Scenario("one more clinician", staff=1), ht.Scenario("10% more arrivals", admissions=1.1), ht.Scenario("10% more capacity", capacity=1.1)],
    )


def test_capacity_is_learned_from_first_seen_times_and_is_the_true_one(learned, department):
    """Nobody told it the minutes. The department was made with 36.25 on average, so each clinician sees 1.66 patients an hour."""
    assert learned.ok, learned.diagnostics()
    true_minutes = 0.45 * 50 + 0.55 * 25
    assert learned.headline["clinician minutes for each patient, from the rota"] == pytest.approx(true_minutes, rel=0.06)
    capacity = learned.details["capacity"]
    assert capacity["patients an hour"].to_numpy() == pytest.approx(np.array(department.staff) * 60 / true_minutes, rel=0.06)
    assert capacity["measured"].all() and (capacity["hours of queue it rests on"] >= 3).all()
    # hour by hour the raw reading is rougher, but follows the rota
    assert np.corrcoef(capacity["patients an hour when busy"], department.staff)[0, 1] > 0.9
    assert learned.headline["mean wait for a clinician (minutes)"] == pytest.approx(learned.headline["mean wait for a clinician (minutes), in your table"], rel=0.1)
    assert learned.headline["share leaving within 4 hours"] == pytest.approx(within(department.attendances), abs=0.02)
    assert learned.settings["column used as seen"] == "seen" and learned.settings["minutes"] is None


def test_scenarios_on_learned_capacity_do_what_they_do_in_the_true_department(learned, department):
    truth = ht.synthetic.make_ed(seed=1, days=336).attendances
    more_staff = ht.synthetic.make_ed(seed=1, days=336, staff=[n + 1 for n in department.staff]).attendances
    more_demand = ht.synthetic.make_ed(seed=1, days=336, demand=1.1).attendances
    compared = learned.details["compared"].set_index("scenario")
    share, wait = "change in share leaving within 4 hours", "change in mean wait (minutes)"
    assert compared.loc["one more clinician", share] == pytest.approx(within(more_staff) - within(truth), abs=0.015)
    assert compared.loc["one more clinician", wait] == pytest.approx(mean_wait(more_staff) - mean_wait(truth), rel=0.25)
    assert compared.loc["10% more arrivals", share] == pytest.approx(within(more_demand) - within(truth), abs=0.04)
    assert compared.loc["10% more capacity", wait] < 0 < compared.loc["10% more arrivals", wait]
    assert compared.loc["one more clinician", share + " low"] - 0.01 <= within(more_staff) - within(truth) <= compared.loc["one more clinician", share + " high"] + 0.01


def test_with_no_rota_rough_minutes_are_enough_and_the_headcount_matters_little(department):
    truth = ht.synthetic.make_ed(seed=1, days=336).attendances
    more_staff = ht.synthetic.make_ed(seed=1, days=336, staff=[n + 1 for n in department.staff]).attendances
    real = mean_wait(more_staff) - mean_wait(truth)
    scenario = [ht.Scenario("one more clinician", staff=1)]
    changes = []
    for minutes in (30, 36, 45):  # the truth is about 36
        made = ht.ed(department.attendances, seen="seen", minutes=minutes, scenarios=scenario, refits=0)
        assert made.ok, made.diagnostics()
        changes.append(made.details["compared"].set_index("scenario").loc["one more clinician", "change in mean wait (minutes)"])
        assert "worked out from the capacity and the minutes" in made.settings["staff"]
    assert all(c == pytest.approx(real, rel=0.35) for c in changes)
    lean = made.details["if the headcount were different"]
    one = lean[lean["scenario"] == "one more clinician"].set_index("clinicians multiplied by")["change in mean wait (minutes)"]
    assert one.max() - one.min() < 0.5 * abs(one.loc[1.0])  # against a table that swung from -3 to no answer at all without seen=


def test_a_rota_that_is_not_the_one_worked_fails_its_check(department):
    made = ht.ed(department.attendances, seen="seen", staff=8, refits=0, weeks=8)  # the department has 4 overnight and 10 by day
    check = {c.name: c for c in made.checks}["the rota fits the capacity measured"]
    assert check.passed is False and "leave staff= out" in check.detail


def test_a_department_whose_waits_are_not_a_queue_for_a_clinician_fails(department):
    """Waits that have nothing to do with how busy the department is: no queue for a clinician can account for them."""
    rng = np.random.default_rng(3)
    table = department.attendances.copy()
    table["seen"] = table["arrived"] + pd.to_timedelta(rng.exponential(30, len(table)), unit="m")
    table["departed"] = table["seen"] + pd.to_timedelta(rng.exponential(120, len(table)), unit="m")
    made = ht.ed(table, seen="seen", staff=department.staff, refits=0, weeks=8)
    failed = {c.name for c in made.checks if not c.passed}
    assert failed & {"the simulated wait to be seen matches the recorded one", "the pick-up rate and the recorded waits give the same capacity", "the rota fits the capacity measured"}


def test_first_seen_times_that_cannot_be_used_are_counted_and_refusals_are_named(department):
    table = department.attendances.copy()
    table.loc[table.index[:30], "seen"] = pd.NaT  # left without being seen
    table.loc[table.index[30:40], "seen"] = table.loc[table.index[30:40], "arrived"] - pd.Timedelta(minutes=5)
    made = ht.ed(table, seen="seen", staff=department.staff, refits=0, weeks=8)
    assert any("30 rows have no 'seen'" in line for line in made.assumptions)
    check = {c.name: c for c in made.checks}["every 'seen' lies within the visit"]
    assert check.passed is False and "10 rows" in check.detail
    with pytest.raises(ValueError, match="Give staff="):
        ht.ed(table, seen="seen")
    with pytest.raises(ht.ColumnError, match="too few to learn"):
        ht.ed(table.assign(seen=pd.NaT), seen="seen", staff=department.staff)
    with pytest.raises(ht.ColumnError, match="seen_time"):
        ht.ed(table, seen="seen_time", staff=department.staff)


def test_learned_capacity_gives_the_same_answer_whatever_the_order_or_the_names(department):
    table = department.attendances
    settings = dict(seen="seen", staff=department.staff, refits=3, weeks=6, scenarios=[ht.Scenario("one more", staff=1)])
    one = ht.ed(table, group="stream", **settings)
    shuffled = ht.ed(table.sample(frac=1, random_state=4), group="stream", **settings)
    renamed = ht.ed(table.assign(stream=table["stream"].map({"majors": "zebra", "minors": "aardvark"})), group="stream", **settings)
    assert one.headline == shuffled.headline == renamed.headline
    numbers = one.details["compared"].drop(columns="scenario").to_numpy(dtype=float)
    for other in (shuffled, renamed):
        assert np.allclose(numbers, other.details["compared"].drop(columns="scenario").to_numpy(dtype=float), equal_nan=True, rtol=1e-12, atol=1e-12)


def test_a_capacity_scenario_also_works_without_first_seen_times_and_is_not_for_beds(department):
    made = ht.ed(department.attendances, staff=department.staff, minutes=36, refits=0, weeks=6,
                 scenarios=[ht.Scenario("a tenth quicker", capacity=1.1), ht.Scenario("evenings", capacity=[1.0] * 16 + [1.2] * 8)])
    compared = made.details["compared"].set_index("scenario")
    assert compared.loc["a tenth quicker", "change in mean wait (minutes)"] < compared.loc["evenings", "change in mean wait (minutes)"] < 0
    assert "capacity multiplied by" in made.details["scenarios"].columns
    assert ht.Scenario("x", capacity=1.0).capacity is None and ht.Scenario("x", capacity=1.1).kinds() == {"capacity"}
    with pytest.raises(ValueError, match="positive multiplier"):
        ht.Scenario("x", capacity=0)
    with pytest.raises(ValueError, match="beds cannot simulate"):
        ht.beds(ht.synthetic.make_hospital(seed=1, days=60, scale=0.2).spells, scenarios=[ht.Scenario("x", capacity=1.1)], runs=10, refits=0)
