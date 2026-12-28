"""Faults found by review of 0.7.1, each held down by a test, and the two columns added in 0.7.2: booked and available_from.

The lists here are built so that the right answer is plain arithmetic.
"""

import importlib

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools import Scenario

wl = importlib.import_module("hospitools.waiting_list")

NOW = pd.Timestamp("2026-01-05")
WEEK = pd.Timedelta(weeks=1)
FULL = dict(start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated", priority="priority", group="specialty")


def steady():
    # Ten new pathways a week, all treated exactly five weeks later: always 50 waiting, nobody over five weeks.
    joined = pd.date_range(end=NOW - WEEK, periods=31, freq="7D").repeat(10) + pd.Timedelta(hours=12)
    ends = joined + 5 * WEEK
    return pd.DataFrame({"joined": joined, "ended": ends.where(ends < NOW), "pid": range(len(joined))})


def forecast(table, **options):
    defaults = dict(start="joined", end="ended", period_end=NOW, treated=True, weeks=10, runs=100, seed=0)
    return ht.waiting_list(table, **(defaults | options))


def backlog(old=20, young=20, a_week=10):
    """``old`` people who have waited 30 weeks and ``young`` who have waited 10, with ``a_week`` treated every week before now."""
    rows = [(NOW - 30 * WEEK, pd.NaT)] * old + [(NOW - 10 * WEEK, pd.NaT)] * young
    for weeks_ago in range(1, 27):
        rows.extend([(NOW - 40 * WEEK, NOW - weeks_ago * WEEK + pd.Timedelta(hours=10))] * a_week)
    table = pd.DataFrame(rows, columns=["joined", "ended"])
    table["pid"] = range(len(table))
    return table


@pytest.fixture(scope="module")
def made():
    return ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2)


# ---- a share met exactly ------------------------------------------------------------------------------------


def test_a_share_target_met_exactly_is_met():
    # 100 waiting, seven of them 30 weeks: 93% inside 18 weeks, in every future. Six join a week and six are treated at once.
    rows = [(NOW - 30 * WEEK, pd.NaT)] * 7 + [(NOW - 10 * WEEK, pd.NaT)] * 93
    for weeks_ago in range(1, 27):
        day = NOW - weeks_ago * WEEK + pd.Timedelta(hours=10)
        rows.extend([(day, day + pd.Timedelta(hours=5))] * 6)
    table = pd.DataFrame(rows, columns=["joined", "ended"]).assign(pid=lambda t: range(len(t)))
    result = forecast(table, within=18, target=0.93, by=NOW + WEEK, history=8)
    then = result.table.set_index("time").loc[NOW + WEEK]
    assert then["waiting"] == then["waiting lower"] == then["waiting upper"] == 100  # in every future
    assert then["18 weeks or more"] == then["18 weeks or more lower"] == then["18 weeks or more upper"] == 7
    assert result.headline["chance of meeting the target as now"] == 1
    assert result.headline["treatments per week needed"] <= result.headline["treated per week"] == 6
    assert "more than now" not in result.headline
    assert forecast(table, within=18, target=0.9301, by=NOW + WEEK, history=8).headline["chance of meeting the target as now"] == 0


@pytest.mark.parametrize("inside,total", [(93, 100), (57, 100), (29, 100), (7, 10), (1, 3), (58, 63)])
def test_whole_people_decide_a_share(inside, total):
    # the comparison the engine makes, on the cases where 1 - over / total falls a hair short
    waiting, over = np.array([total]), np.array([total - inside])
    met = (waiting - over) >= (inside / total) * waiting - 1e-9 * np.maximum(waiting, 1)
    assert met.all()
    assert not ((waiting - over) >= (inside / total + 1e-6) * waiting - 1e-9 * np.maximum(waiting, 1)).any()


# ---- every digit kept -------------------------------------------------------------------------------------------


def test_the_activity_found_is_given_to_every_digit_and_the_chance_beside_it_is_its_own(made):
    by = made.end + 26 * WEEK
    goal = round(0.85 * made.pathways["ended"].isna().sum())
    result = ht.waiting_list(made.pathways, **FULL, runs=80, target=goal, by=by, period_end=made.end)
    table = result.details["activity needed"]
    per_week = made.pathways.loc[made.pathways["ended"].between(made.end - 26 * WEEK, made.end, inclusive="left") & made.pathways["outcome"].eq("treated")].shape[0] / 26
    assert np.allclose(table["treatments per week"], per_week * table["against now"], rtol=1e-12)
    assert table["treatments per week"].is_unique  # two levels are never shown as one number
    row = table.loc[table["treatments per week"] == result.headline["treatments per week needed"]]
    assert len(row) == 1 and round(float(row["chance of meeting the target"].iloc[0]), 2) == result.headline["chance with that many"]
    assert result.headline["more than now"] == pytest.approx(result.headline["treatments per week needed"] - per_week)
    assert "treatments per week needed: " in str(result)  # and it still prints


# ---- a longer forecast begins as the shorter one did ----------------------------------------------------------------


@pytest.mark.parametrize("extra", [{}, {"scenarios": [Scenario("more", treatments=1.1)]}, {"order": "longest first"}])
def test_asking_for_more_weeks_leaves_the_earlier_weeks_exactly_as_they_were(made, extra):
    by = made.end + 13 * WEEK
    goal = round(0.97 * made.pathways["ended"].isna().sum())
    short = ht.waiting_list(made.pathways, **FULL, runs=60, weeks=13, target=goal, by=by, period_end=made.end, **extra)
    long = ht.waiting_list(made.pathways, **FULL, runs=60, weeks=30, target=goal, by=by, period_end=made.end, **extra)
    pd.testing.assert_frame_equal(short.table, long.table.iloc[: len(short.table)])
    for key in ("chance of meeting the target as now", "treatments per week needed", "chance with that many"):
        assert short.headline[key] == long.headline[key]
    pd.testing.assert_frame_equal(short.details["activity needed"], long.details["activity needed"])
    pd.testing.assert_frame_equal(short.details["treatment order"], long.details["treatment order"])


# ---- names decide nothing -----------------------------------------------------------------------------------------


def test_two_groups_the_same_size_with_different_histories_do_not_swap_random_numbers_when_renamed():
    # both have 50 waiting and the same number of weeks spent on the list; one treats at five weeks, the other at four and at six
    joined = pd.date_range(end=NOW - WEEK, periods=40, freq="7D").repeat(10) + pd.Timedelta(hours=12)
    one = pd.DataFrame({"joined": joined, "ended": joined + 5 * WEEK, "specialty": "A"})
    waits = pd.TimedeltaIndex(list(pd.to_timedelta([4 * 7] * 5 + [6 * 7] * 5, unit="D")) * 40)
    two = pd.DataFrame({"joined": joined, "ended": joined + waits, "specialty": "B"})
    table = pd.concat([one, two], ignore_index=True)
    table["ended"] = table["ended"].where(table["ended"] < NOW)
    table["pid"] = range(len(table))
    past_sizes = table[table["ended"].isna()].groupby("specialty").size()
    assert past_sizes["A"] == past_sizes["B"] == 50

    def run(names):
        renamed = table.assign(specialty=table["specialty"].map(names))
        scenario = [Scenario("fewer", admissions=0.7, groups=[names["B"]]), Scenario("more", treatments=1.3, groups=[names["A"]])]
        return forecast(renamed, group="specialty", thresholds=[5, 6], weeks=12, scenarios=scenario)

    a, b = run({"A": "A", "B": "B"}), run({"A": "Z", "B": "B"})  # renaming A puts it after B
    pd.testing.assert_frame_equal(a.table, b.table)
    pd.testing.assert_frame_equal(a.details["scenarios"], b.details["scenarios"])
    first, second = a.details["by group"].set_index("group"), b.details["by group"].set_index("group")
    assert (first.loc["A"] == second.loc["Z"]).all() and (first.loc["B"] == second.loc["B"]).all()


def test_renaming_the_priorities_alters_no_number(made):
    renamed = made.pathways.assign(priority=made.pathways["priority"].map({"urgent": "z urgent", "routine": "a routine"}))
    scenario = [Scenario("more", treatments=1.2)]
    a = ht.waiting_list(made.pathways, **FULL, weeks=20, runs=40, period_end=made.end, scenarios=scenario, order="priority then longest", urgent_first=["urgent", "routine"])
    b = ht.waiting_list(renamed, **FULL, weeks=20, runs=40, period_end=made.end, scenarios=scenario, order="priority then longest", urgent_first=["z urgent", "a routine"])
    pd.testing.assert_frame_equal(a.table, b.table)
    pd.testing.assert_frame_equal(a.details["scenarios"], b.details["scenarios"])


# ---- what happened after the extract ---------------------------------------------------------------------------------


def test_an_exit_after_the_extract_needs_no_outcome_and_tells_the_forecast_nothing(made):
    early = made.end - 10 * WEEK
    later = made.pathways["ended"] >= early
    unknown = made.pathways.copy()
    unknown.loc[later, "outcome"] = None  # ended after the extract, and nothing says how
    odd = made.pathways.copy()
    odd.loc[later, "outcome"] = "something not seen before the extract"
    plain = made.pathways.copy()
    plain.loc[later, ["ended", "outcome"]] = [pd.NaT, None]
    expected = ht.waiting_list(plain, **FULL, weeks=8, runs=20, period_end=early)
    for table in (unknown, odd, made.pathways):
        result = ht.waiting_list(table, **FULL, weeks=8, runs=20, period_end=early)
        pd.testing.assert_frame_equal(result.table, expected.table)
    with pytest.raises(ht.ColumnError, match="nothing in 'outcome' to say how"):  # before the extract it is still refused
        ht.waiting_list(made.pathways.assign(outcome=None), **FULL, period_end=made.end)


# ---- booked -----------------------------------------------------------------------------------------------------


def test_a_booked_patient_is_treated_in_their_week_and_uses_one_of_its_treatments():
    table = steady()
    newest = table.index[table["joined"] == table["joined"].max()][:3]
    table["tci"] = pd.NaT
    table.loc[newest, "tci"] = NOW + WEEK + pd.Timedelta(days=1)  # three who joined last week are booked for the second week
    inside = forecast(table, booked="tci", thresholds=[5])
    ahead = inside.table.tail(10)
    assert (ahead["waiting"] == 50).all()  # ten in and ten treated every week: three with a date and seven without
    assert inside.headline["waiting now with a date booked"] == 3
    assert inside.details["bookings"]["booked"].tolist() == [3]
    assert inside.details["bookings"]["week ending"].iloc[0] == NOW + 2 * WEEK
    assert ahead["5 weeks or more"].tolist()[:2] == [0, 3]  # three who would have been treated that week lose their place to the booked
    on_top = forecast(table, booked="tci", booked_in_activity=False, thresholds=[5])
    assert on_top.table.tail(10)["waiting"].tolist()[:3] == [50, 47, 47]  # thirteen treated in the second week
    assert (on_top.table.tail(10)["5 weeks or more"] == 0).all()
    assert inside.ok and on_top.ok


def test_booked_patients_are_treated_on_their_dates_whatever_else_stops():
    table = backlog(old=20, young=20)
    table["tci"] = pd.NaT
    waiting = table.index[table["ended"].isna()]
    table.loc[waiting[:4], "tci"] = NOW + pd.Timedelta(days=2)  # four of the old, this week
    table.loc[waiting[20:26], "tci"] = NOW + 3 * WEEK  # six of the young, in the fourth week
    table.loc[waiting[26:28], "tci"] = NOW + 60 * WEEK  # two beyond the forecast
    frozen = Scenario("frozen", admissions=0, treatments=0, removals=0)
    result = forecast(table, booked="tci", thresholds=[26, 12], weeks=8, scenarios=[frozen, Scenario("checked", validation=1.0)])
    past, rates, drawn = _pieces(table, weeks=8, booked=True)
    future = wl._simulate(past, rates, drawn, frozen, "as now", None, [12, 26], seed=0)
    assert (future.waiting.sum(axis=2) == np.array([40, 36, 36, 36, 30, 30, 30, 30, 30])).all()
    assert (future.over[:, :, 1] == np.array([20, 16, 16, 16, 16, 16, 16, 16, 16])).all()  # the old, less the four treated
    assert (future.over[:, :, 0] == np.array([20, 16, 36, 36, 30, 30, 30, 30, 30])).all()  # the young reach twelve weeks at the second week's end
    assert (future.treated == np.array([4, 0, 0, 6, 0, 0, 0, 0])).all()
    assert result.details["bookings"]["booked"].tolist() == [4, 6, 2] and pd.isna(result.details["bookings"]["week ending"].iloc[-1])
    checked = result.details["scenarios"].set_index("scenario").loc["checked"]
    assert checked[f"waiting on {NOW + 8 * WEEK:%Y-%m-%d}"] == 2  # a check that removes everyone leaves those with a date, who are then treated


def test_a_date_that_has_passed_and_a_week_overbooked_each_fail_a_check():
    table = backlog(old=40, young=20)
    table["tci"] = pd.NaT
    waiting = table.index[table["ended"].isna()]
    table.loc[waiting[:2], "tci"] = NOW - 3 * WEEK
    result = forecast(table, booked="tci", weeks=6)
    failed = {check.name for check in result.checks if not check.passed}
    assert failed == {"no booked date has already passed"} and result.headline["waiting now with a date booked"] == 0
    table.loc[waiting[:30], "tci"] = NOW + WEEK + pd.Timedelta(days=3)  # thirty in a week that has never treated more than ten
    result = forecast(table, booked="tci", weeks=6, order="longest first")
    failed = {check.name: check.detail for check in result.checks if not check.passed}
    assert "30 booked, 10 the most treated in a week" in failed["no week has more booked than the history ever treated in a week"]
    assert result.table.tail(6)["waiting"].tolist() == [50, 20, 10, 0, 0, 0]  # all thirty are treated, and nobody else that week


def test_booked_is_refused_where_nothing_is_known_of_treatments_and_empty_columns_change_nothing(made):
    with pytest.raises(ValueError, match="booked= is about treatments"):
        ht.waiting_list(steady().assign(tci=pd.NaT), start="joined", end="ended", booked="tci", period_end=NOW)
    with pytest.raises(ValueError, match="booked_in_activity must be True or False"):
        forecast(steady().assign(tci=pd.NaT), booked="tci", booked_in_activity="yes")
    with pytest.raises(ht.ColumnError):
        forecast(steady(), booked="tci")
    plain = ht.waiting_list(made.pathways, **FULL, weeks=12, runs=30, period_end=made.end)
    empty = made.pathways.assign(tci=pd.NaT, free=pd.NaT)
    both = ht.waiting_list(empty, **FULL, weeks=12, runs=30, period_end=made.end, booked="tci", available_from="free")
    pd.testing.assert_frame_equal(plain.table, both.table)
    past_dates = made.pathways.assign(free=made.pathways["joined"] - pd.Timedelta(days=3))  # a date before joining holds nobody back
    pd.testing.assert_frame_equal(plain.table, ht.waiting_list(past_dates, **FULL, weeks=12, runs=30, period_end=made.end, available_from="free").table)


# ---- available_from -------------------------------------------------------------------------------------------------


def test_someone_not_yet_available_waits_and_is_not_treated_until_their_week():
    table = backlog(old=20, young=20)
    table["free"] = pd.NaT
    waiting = table.index[table["ended"].isna()]
    table.loc[waiting[:20], "free"] = NOW + 3 * WEEK + pd.Timedelta(days=2)  # the twenty longest waiters, from the fourth week
    result = forecast(table, available_from="free", order="longest first", thresholds=[26], weeks=6, scenarios=[Scenario("no arrivals", admissions=0)])
    ahead = result.table.tail(6)
    # ten a week: the young first, because the old cannot be; then a week with nobody to treat; then the old
    assert ahead["waiting"].tolist() == [30, 20, 20, 10, 0, 0]
    assert ahead["26 weeks or more"].tolist() == [20, 20, 20, 10, 0, 0]
    assert result.headline["waiting now and not yet available"] == 20
    without = forecast(table, order="longest first", thresholds=[26], weeks=6)
    assert without.table.tail(6)["26 weeks or more"].tolist() == [10, 0, 0, 0, 0, 0]


def test_arrivals_held_back_in_the_history_are_held_back_in_the_forecast():
    table = steady()
    table["free"] = table["joined"] + pd.Timedelta(days=21)  # nobody can be treated for three weeks after joining
    result = forecast(table, available_from="free", thresholds=[6])
    assert (result.table.tail(10)["waiting"] == 50).all() and (result.table.tail(10)["6 weeks or more"] == 0).all()
    assert result.headline["waiting now and not yet available"] == 20  # those who joined in the last two weeks
    order = result.details["treatment order"]
    assert order.iloc[0]["chance of being treated in a week"] == 0 and order.iloc[-1]["chance of being treated in a week"] == pytest.approx(1)
    assert result.ok
    # the same list where they are held back for longer than they actually waited: the column cannot mean what it says
    wrong = forecast(table.assign(free=table["joined"] + pd.Timedelta(days=60)), available_from="free")
    failed = [check.name for check in wrong.checks if not check.passed]
    assert "nobody was treated before the date they were available from" in failed


def test_nobody_is_lost_or_made_while_being_held_back_or_booked(made):
    rng = np.random.default_rng(0)
    table = made.pathways.copy()
    table["free"] = (table["joined"] + pd.to_timedelta(rng.integers(0, 70, len(table)), unit="D")).where(rng.random(len(table)) < 0.3)
    table["tci"] = (made.end + pd.to_timedelta(rng.integers(0, 150, len(table)), unit="D")).where(table["ended"].isna() & (rng.random(len(table)) < 0.2))
    data = table.rename(columns={"joined": "start", "ended": "end", "clock_start": "clock", "specialty": "group", "tci": "booked", "free": "available"})
    data = data.assign(treated=data["outcome"].eq("treated"))
    for horizon in (6, 20):
        past = wl._lay_out(data, made.end, 26, [18, 52], horizon, labelled=True)
        assert past.everyone().sum() == table["ended"].isna().sum()
        weights = np.random.default_rng(0).multinomial(26, np.full(26, 1 / 26), size=30).astype(float)
        rates = wl._learn(past, weights)
        drawn = np.random.default_rng(1).integers(0, 26, size=(30, horizon))
        for order in wl.ORDERS:
            ranks = past.classes["priority"].map({"urgent": 0, "routine": 1}).to_numpy()
            future = wl._simulate(past, rates, drawn, wl.BASELINE, order, ranks, [18, 52], seed=0)
            total = future.waiting.sum(axis=2)
            assert (total[:, 1:] == total[:, :-1] + future.added - future.removed - future.treated).all()
            assert (future.waiting >= 0).all() and (future.over >= 0).all() and (future.over <= total[:, :, None]).all()
    result = ht.waiting_list(table, **FULL, booked="tci", available_from="free", weeks=13, runs=40, period_end=made.end)
    longer = ht.waiting_list(table, **FULL, booked="tci", available_from="free", weeks=26, runs=40, period_end=made.end)
    pd.testing.assert_frame_equal(result.table, longer.table.iloc[: len(result.table)])
    assert result.settings["column used as booked"] == "tci" and result.settings["column used as available_from"] == "free"


def _pieces(table, weeks, booked=False, runs=20, history=26):
    data = table.rename(columns={"joined": "start", "ended": "end", "tci": "booked"}).assign(clock=table["joined"], group="all", priority="all", treated=True)
    past = wl._lay_out(data, NOW, history, [12, 26], weeks, labelled=True)
    weights = np.random.default_rng(0).multinomial(history, np.full(history, 1 / history), size=runs).astype(float)
    return past, wl._learn(past, weights), np.random.default_rng(1).integers(0, history, size=(runs, weeks))
