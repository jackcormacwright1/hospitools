"""waiting_list: the list rolled forward by weeks waited, tested against a list made patient by patient by other code."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools import ColumnError, Scenario
import importlib

wl = importlib.import_module("hospitools.waiting_list")

COLUMNS = dict(start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated")
FULL = COLUMNS | dict(priority="priority", group="specialty")


@pytest.fixture(scope="module")
def made():
    return ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2)


@pytest.fixture(scope="module")
def result(made):
    return ht.waiting_list(made.pathways, **FULL, weeks=30, runs=60, period_end=made.end)


def waiting_on(pathways, day, clock="clock_start"):
    """Counted the slow way, one pathway at a time: who is waiting on a day, and for how many whole weeks."""
    on = pathways[(pathways["joined"] < day) & (pathways["ended"].isna() | (pathways["ended"] >= day))]
    return len(on), ((day - on[clock]).dt.days // 7).to_numpy()


def pieces(made, history=26, weeks=20, runs=40, thresholds=(18, 52)):
    """The engine's parts, for tests of what must hold in every simulated week."""
    data = made.pathways.rename(columns={"joined": "start", "ended": "end", "clock_start": "clock", "specialty": "group"})
    data = data.assign(treated=data["outcome"].eq("treated"))
    past = wl._lay_out(data, made.end, history, list(thresholds), weeks, labelled=True)
    weights = np.random.default_rng(0).multinomial(history, np.full(history, 1 / history), size=runs).astype(float)
    rates = wl._learn(past, weights)
    drawn = np.random.default_rng(1).integers(0, history, size=(runs, weeks))
    return past, rates, drawn


# ---- the synthetic list ---------------------------------------------------------------------------


def test_the_synthetic_list_is_the_same_for_the_same_seed_and_sound(made):
    again = ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2)
    pd.testing.assert_frame_equal(made.pathways, again.pathways)
    p = made.pathways
    assert (p["clock_start"] <= p["joined"]).all()
    assert (p["ended"].dropna() >= p.loc[p["ended"].notna(), "joined"]).all()  # nobody leaves before they join
    assert p["outcome"].isna().eq(p["ended"].isna()).all()
    assert p["pathway_id"].is_unique
    assert set(p["outcome"].dropna()) == {"treated", "removed"}


def test_a_change_part_way_through_leaves_everything_before_it_alone(made):
    changed = ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2, after={"week": 40, "treatments": 1.3})
    cut = made.start + pd.Timedelta(weeks=40)
    before = lambda p: p[p["joined"] < cut].assign(ended=lambda d: d["ended"].where(d["ended"] < cut), outcome=lambda d: d["outcome"].where(d["ended"] < cut))
    a, b = before(made.pathways).reset_index(drop=True), before(changed.pathways).reset_index(drop=True)
    pd.testing.assert_frame_equal(a.drop(columns="pathway_id"), b.drop(columns="pathway_id"))
    assert changed.pathways["ended"].isna().sum() < made.pathways["ended"].isna().sum()


# ---- what the table says, exactly ---------------------------------------------------------------


def test_the_history_matches_a_count_made_one_pathway_at_a_time(made, result):
    seen = result.to_frame().query("kind == 'observed'")
    for row in seen.itertuples():
        size, weeks_waited = waiting_on(made.pathways, row.time)
        assert row.waiting == size
        assert row._6 == (weeks_waited >= 18).sum()  # '18 weeks or more'
    assert result.headline["waiting now"] == made.pathways["ended"].isna().sum()


def test_every_week_of_the_history_reconciles(result):
    flows = result.details["flows"]
    opening = result.to_frame().query("kind == 'observed'")["waiting"].to_numpy()[:-1]
    assert (opening + flows["added"] - flows["treated"] - flows["removed"] == flows["waiting at the end"]).all()


def test_a_threshold_is_whole_weeks_since_the_clock_started_counted_at_the_week_end():
    made = ht.synthetic.make_waiting_list(seed=5, weeks=40, scale=0.1)
    end = made.end
    extra = pd.DataFrame({
        "pathway_id": [-1, -2, -3],
        "joined": [end - pd.Timedelta(weeks=3)] * 3,
        # exactly 52 weeks, a minute short of it, and a minute over
        "clock_start": [end - pd.Timedelta(weeks=52), end - pd.Timedelta(weeks=52) + pd.Timedelta(minutes=1), end - pd.Timedelta(weeks=52) - pd.Timedelta(minutes=1)],
        "ended": pd.NaT, "outcome": None, "priority": "routine", "specialty": "Orthopaedics",
    })
    base = ht.waiting_list(made.pathways, **COLUMNS, runs=20, weeks=4, thresholds=[52], period_end=end)
    more = ht.waiting_list(pd.concat([made.pathways, extra]), **COLUMNS, runs=20, weeks=4, thresholds=[52], period_end=end)
    assert more.headline["waited 52 weeks or more now"] - base.headline["waited 52 weeks or more now"] == 2
    assert more.headline["waiting now"] - base.headline["waiting now"] == 3


def test_time_waited_runs_from_the_clock_and_joining_from_the_start(made):
    with_clock = ht.waiting_list(made.pathways, **COLUMNS, runs=20, weeks=4, period_end=made.end)
    without = ht.waiting_list(made.pathways, start="joined", end="ended", outcome="outcome", treated="treated", runs=20, weeks=4, period_end=made.end)
    assert with_clock.headline["waiting now"] == without.headline["waiting now"]
    assert with_clock.headline["waited 18 weeks or more now"] > without.headline["waited 18 weeks or more now"]
    assert with_clock.details["flows"]["added"].tolist() == without.details["flows"]["added"].tolist()


def test_approaching_thresholds_counts_who_is_about_to_cross(made, result):
    _, weeks_waited = waiting_on(made.pathways, made.end)
    table = result.details["approaching thresholds"].set_index("threshold (weeks)")
    for n in (18, 52):
        assert table.loc[n, "already over"] == (weeks_waited >= n).sum()
        assert table.loc[n, "crossing within 4 weeks"] == ((weeks_waited >= n - 4) & (weeks_waited < n)).sum()
        assert table.loc[n, "crossing within 13 weeks"] == ((weeks_waited >= n - 13) & (weeks_waited < n)).sum()


# ---- what must hold in every simulated week -------------------------------------------------------


@pytest.mark.parametrize("order", ["as now", "longest first", "priority then longest"])
def test_every_simulated_week_reconciles_and_nothing_goes_negative(made, order):
    past, rates, drawn = pieces(made)
    ranks = past.classes["priority"].map({"urgent": 0, "routine": 1}).to_numpy()
    future = wl._simulate(past, rates, drawn, wl.BASELINE, order, ranks, [18, 52], seed=0)
    total = future.waiting.sum(axis=2)
    assert (total[:, 1:] == total[:, :-1] + future.added - future.removed - future.treated).all()
    assert (future.waiting >= 0).all() and (future.over >= 0).all() and (future.unused >= 0).all()
    assert (future.over <= total[:, :, None]).all()
    assert (future.over[:, :, 1] <= future.over[:, :, 0]).all()  # 52 weeks or more is never more than 18 weeks or more


@pytest.mark.parametrize("order", ["as now", "longest first", "priority then longest"])
def test_nobody_is_treated_who_is_not_there_and_every_place_is_used(order):
    rng = np.random.default_rng(4)
    state = rng.integers(0, 6, size=(50, 3, 30))
    state[:, 2, :] = 0
    state[:10] = 0  # some runs have nobody waiting at all
    pick = rng.random((50, 3, 30))
    pick[:, 0, :10] = 0  # some are never picked in the history
    slots = rng.integers(0, 400, size=50)
    taken = wl._allocate(state, slots, order, pick, np.array([1, 0, 2]), rng)
    assert (taken >= 0).all() and (taken <= state).all()
    assert (taken.sum(axis=(1, 2)) == np.minimum(slots, state.sum(axis=(1, 2)))).all()


def test_longest_first_takes_nobody_while_someone_has_waited_longer():
    rng = np.random.default_rng(2)
    state = rng.integers(0, 5, size=(40, 4, 25))
    slots = rng.integers(0, 150, size=40)
    taken = wl._oldest_first(state, slots, rng)
    left, by_age = (state - taken).sum(axis=1), taken.sum(axis=1)
    for run in range(40):
        treated_ages, still = np.flatnonzero(by_age[run]), np.flatnonzero(left[run])
        if len(treated_ages) and len(still):
            assert treated_ages.min() >= still.max()  # the youngest treated has waited at least as long as the oldest left


def test_priority_then_longest_finishes_the_urgent_before_starting_the_routine():
    rng = np.random.default_rng(3)
    state = rng.integers(0, 5, size=(30, 2, 20))
    slots = rng.integers(0, 120, size=30)
    taken = wl._allocate(state, slots, "priority then longest", np.ones(state.shape), np.array([1, 0]), rng)  # class 1 is the urgent one
    urgent_left, routine_taken = (state - taken)[:, 1].sum(axis=1), taken[:, 0].sum(axis=1)
    assert ((urgent_left == 0) | (routine_taken == 0)).all()


def test_with_no_exits_and_no_additions_everyone_ages_exactly_one_week_a_week(made):
    frozen = Scenario("frozen", admissions=0, treatments=0, removals=0)
    result = ht.waiting_list(made.pathways, **COLUMNS, weeks=30, runs=20, scenarios=[frozen], period_end=made.end)
    past, rates, drawn = pieces(made, weeks=30, runs=20)
    future = wl._simulate(past, rates, drawn, frozen, "as now", None, [18, 52], seed=0)
    _, weeks_waited = waiting_on(made.pathways, made.end)
    for t in range(31):
        assert (future.waiting.sum(axis=2)[:, t] == len(weeks_waited)).all()
        assert (future.over[:, t, 0] == (weeks_waited + t >= 18).sum()).all()
        assert (future.over[:, t, 1] == (weeks_waited + t >= 52).sum()).all()
    row = result.details["scenarios"].set_index("scenario").loc["frozen"]
    assert row[f"waiting on {made.end + pd.Timedelta(weeks=30):%Y-%m-%d}"] == len(weeks_waited)
    assert row["18 weeks or more"] == (weeks_waited + 30 >= 18).sum()


def test_the_order_of_treatment_never_changes_the_size_of_the_list(made):
    past, rates, drawn = pieces(made)
    ranks = past.classes["priority"].map({"urgent": 0, "routine": 1}).to_numpy()
    no_removals = Scenario("no removals", removals=0)
    sizes = [wl._simulate(past, rates, drawn, no_removals, order, ranks, [18, 52], seed=0) for order in wl.ORDERS]
    for other in sizes[1:]:
        assert (other.waiting == sizes[0].waiting).all()  # group by group, week by week, run by run
        assert (other.treated == sizes[0].treated).all()
    assert not (sizes[1].over == sizes[0].over).all()  # but who has waited longest is not the same


def test_longest_first_leaves_fewer_long_waits_than_the_order_as_now(made):
    result = ht.waiting_list(made.pathways, **FULL, weeks=30, runs=60, period_end=made.end, scenarios=[Scenario("longest", order="longest first")])
    row = result.details["scenarios"].set_index("scenario").loc["longest"]
    assert row["change in 52 weeks or more"] < 0
    assert abs(row["change in waiting"]) < 0.02 * result.headline["waiting now"]


# ---- answers that do not depend on how the table is laid out ------------------------------------------


def test_the_same_data_in_another_order_with_other_names_gives_the_same_answer(made, result):
    shuffled = made.pathways.sample(frac=1, random_state=1).rename(columns={"joined": "a", "ended": "b", "clock_start": "c", "outcome": "d", "priority": "e", "specialty": "f"})
    other = ht.waiting_list(shuffled, start="a", end="b", clock_start="c", outcome="d", treated="treated", priority="e", group="f", weeks=30, runs=60, period_end=made.end)
    pd.testing.assert_frame_equal(result.to_frame(), other.to_frame())
    assert result.headline == other.headline


def test_dates_as_text_and_dates_without_times_are_read_alike(made):
    text = made.pathways.assign(**{c: made.pathways[c].dt.strftime("%Y-%m-%d %H:%M").where(made.pathways[c].notna()) for c in ("joined", "ended", "clock_start")})
    a = ht.waiting_list(made.pathways, **COLUMNS, weeks=8, runs=20, period_end=made.end)
    b = ht.waiting_list(text, **COLUMNS, weeks=8, runs=20, period_end=str(made.end.date()))
    pd.testing.assert_frame_equal(a.to_frame(), b.to_frame())


def test_the_same_seed_gives_the_same_answer_and_another_seed_another(made, result):
    again = ht.waiting_list(made.pathways, **FULL, weeks=30, runs=60, period_end=made.end)
    other = ht.waiting_list(made.pathways, **FULL, weeks=30, runs=60, period_end=made.end, seed=1)
    pd.testing.assert_frame_equal(result.to_frame(), again.to_frame())
    assert not result.to_frame().equals(other.to_frame())


def test_what_happened_after_the_extract_is_not_known_to_it(made):
    early = made.end - pd.Timedelta(weeks=10)
    cut = made.pathways[made.pathways["joined"] < early].copy()
    late = cut["ended"] >= early
    cut.loc[late, ["ended", "outcome"]] = [pd.NaT, None]
    a = ht.waiting_list(made.pathways, **COLUMNS, weeks=8, runs=20, period_end=early)
    b = ht.waiting_list(cut, **COLUMNS, weeks=8, runs=20, period_end=early)
    pd.testing.assert_frame_equal(a.to_frame(), b.to_frame())


def test_the_forecast_is_never_negative_and_ranges_hold_the_middle(result):
    frame = result.to_frame().query("kind == 'forecast'")
    for name in ("waiting", "18 weeks or more", "52 weeks or more"):
        assert (frame[f"{name} lower"] >= 0).all()
        assert (frame[f"{name} lower"] <= frame[name]).all() and (frame[name] <= frame[f"{name} upper"]).all()
    assert (frame["52 weeks or more"] <= frame["18 weeks or more"]).all()


def test_a_list_that_empties_stops_at_nothing_and_says_treatments_went_unused(made):
    result = ht.waiting_list(made.pathways, **COLUMNS, weeks=40, runs=30, period_end=made.end, scenarios=[Scenario("flood", treatments=3)])
    row = result.details["scenarios"].set_index("scenario").loc["flood"]
    assert row[f"waiting on {made.end + pd.Timedelta(weeks=40):%Y-%m-%d}"] >= 0
    assert row["treatments with nobody to give them to, per week"] > 0
    assert row["treated per week"] < 3 * result.headline["treated per week"]


# ---- against what really happened in the synthetic list -------------------------------------------------


def test_the_ranges_hold_what_really_happened_about_as_often_as_they_say():
    held, total = 0, 0
    for seed in range(12):
        made = ht.synthetic.make_waiting_list(seed=seed, weeks=130, scale=0.2)
        cut = made.start + pd.Timedelta(weeks=104)
        known = made.pathways[made.pathways["joined"] < cut]
        frame = ht.waiting_list(known, **FULL, weeks=26, runs=100, period_end=cut, seed=seed).to_frame().set_index("time")
        for ahead in (13, 26):
            day = cut + pd.Timedelta(weeks=ahead)
            size, weeks_waited = waiting_on(made.pathways, day)
            row = frame.loc[day]
            held += row["waiting lower"] <= size <= row["waiting upper"]
            held += row["18 weeks or more lower"] <= (weeks_waited >= 18).sum() <= row["18 weeks or more upper"]
            total += 2
    assert held / total >= 0.75  # stated 90%; a sweep of 160 lists gave 86% to 92%


def test_more_treatments_shorten_the_list_by_about_what_really_happens():
    said, happened = [], []
    for seed in range(6):
        made = ht.synthetic.make_waiting_list(seed=seed, weeks=104, scale=0.3)
        more = ht.synthetic.make_waiting_list(seed=seed, weeks=130, scale=0.3, after={"week": 104, "treatments": 1.15})
        same = ht.synthetic.make_waiting_list(seed=seed, weeks=130, scale=0.3)
        day = made.end + pd.Timedelta(weeks=26)
        result = ht.waiting_list(made.pathways, **FULL, weeks=26, runs=60, period_end=made.end, scenarios=[Scenario("more", treatments=1.15)])
        said.append(result.details["scenarios"].set_index("scenario").loc["more", "change in waiting"])
        happened.append(waiting_on(more.pathways, day)[0] - waiting_on(same.pathways, day)[0])
    assert np.mean(said) < 0
    assert abs(np.mean(said) - np.mean(happened)) < 0.2 * abs(np.mean(happened))


def test_the_learned_order_shows_urgent_patients_and_long_waiters_picked_more(result):
    order = result.details["treatment order"]
    by_priority = order.groupby("priority")["against the list as a whole"].mean()
    assert by_priority["urgent"] > 2 * by_priority["routine"]
    routine = order[(order["priority"] == "routine") & (order["group"] == "Orthopaedics")]
    assert routine["chance of being treated in a week"].iloc[-1] > routine["chance of being treated in a week"].iloc[0]


# ---- a target, and the activity that meets it -------------------------------------------------------------


def test_the_search_finds_activity_that_meets_the_target_as_often_as_asked(made):
    by = made.end + pd.Timedelta(weeks=26)
    goal = round(0.85 * made.pathways["ended"].isna().sum())
    result = ht.waiting_list(made.pathways, **FULL, runs=80, target=goal, by=by, confidence=0.8, period_end=made.end)
    assert result.headline["chance of meeting the target as now"] < 0.8
    assert result.headline["chance with that many"] >= 0.8
    assert result.headline["treatments per week needed"] > result.headline["treated per week"]
    assert result.headline["more than now"] == pytest.approx(result.headline["treatments per week needed"] - result.headline["treated per week"], abs=0.11)
    table = result.details["activity needed"]
    assert table["chance of meeting the target"].between(0, 1).all()
    assert table["treatments per week"].is_monotonic_increasing
    assert all(check.passed for check in result.checks if check.name in ("more treatments bring the target nearer", "the target can be reached"))
    surer = ht.waiting_list(made.pathways, **FULL, runs=80, target=goal, by=by, confidence=0.95, period_end=made.end)
    assert surer.headline["treatments per week needed"] >= result.headline["treatments per week needed"]


def test_a_target_already_likely_to_be_met_says_how_much_less_would_do(made):
    goal = 2 * made.pathways["ended"].isna().sum()
    result = ht.waiting_list(made.pathways, **COLUMNS, runs=40, target=goal, by=made.end + pd.Timedelta(weeks=20), period_end=made.end)
    assert result.headline["chance of meeting the target as now"] == 1
    assert result.headline["treatments per week needed"] < result.headline["treated per week"]
    assert "fewer than now" in result.headline


def test_a_target_that_cannot_be_reached_is_said_to_be(made):
    result = ht.waiting_list(made.pathways, **COLUMNS, runs=40, over=18, target=0, by=made.end + pd.Timedelta(weeks=1), period_end=made.end)
    assert isinstance(result.headline["treatments per week needed"], str)
    assert "not reached" in result.headline["treatments per week needed"]
    failed = {check.name for check in result.checks if not check.passed}
    assert "the target can be reached" in failed
    assert "more than now" not in result.headline and "chance with that many" not in result.headline


def test_a_share_target_is_a_share(made):
    by = made.end + pd.Timedelta(weeks=20)
    with pytest.raises(ValueError, match="target=0.92"):
        ht.waiting_list(made.pathways, **COLUMNS, within=18, target=92, by=by, period_end=made.end)
    result = ht.waiting_list(made.pathways, **COLUMNS, runs=40, within=18, target=0.7, by=by, order="longest first", period_end=made.end)
    assert 0 <= result.headline["chance of meeting the target as now"] <= 1
    assert "share waiting less than 18 weeks" in result.headline["target"]


def test_the_date_a_target_is_judged_on_is_a_week_end_on_or_after_the_date_given(made):
    by = made.end + pd.Timedelta(days=10)
    result = ht.waiting_list(made.pathways, **COLUMNS, runs=30, weeks=4, target=10_000, by=by, period_end=made.end)
    assert f"{made.end + pd.Timedelta(weeks=2):%Y-%m-%d}" in result.headline["target"]
    on_the_day = ht.waiting_list(made.pathways, **COLUMNS, runs=30, weeks=4, target=10_000, by=made.end + pd.Timedelta(weeks=1), period_end=made.end)
    assert f"{made.end + pd.Timedelta(weeks=1):%Y-%m-%d}" in on_the_day.headline["target"]


# ---- scenarios ------------------------------------------------------------------------------------


def test_each_kind_of_scenario_moves_the_list_the_way_it_should(made):
    scenarios = [
        Scenario("more treated", treatments=1.2), Scenario("more added", admissions=1.2), Scenario("fewer added", admissions=0.8),
        Scenario("more removed", removals=3), Scenario("checked", validation=0.1),
        Scenario("ortho only", treatments=1.2, groups=["Orthopaedics"]), Scenario("later", treatments=1.2, starts=made.end + pd.Timedelta(weeks=15)),
    ]
    result = ht.waiting_list(made.pathways, **FULL, weeks=30, runs=60, scenarios=scenarios, period_end=made.end)
    change = result.details["scenarios"].set_index("scenario")["change in waiting"]
    assert change["more treated"] < 0 and change["fewer added"] < 0 and change["more removed"] < 0 and change["checked"] < 0
    assert change["more added"] > 0
    assert change["more treated"] < change["ortho only"] < 0
    assert change["more treated"] < change["later"] < 0
    assert change["checked"] == pytest.approx(-0.1 * result.headline["waiting now"], rel=0.5)
    assert list(result.details["scenario definitions"]["scenario"]) == [s.name for s in scenarios]


def test_a_scenario_that_changes_nothing_changes_nothing(made):
    result = ht.waiting_list(made.pathways, **FULL, weeks=20, runs=40, scenarios=[Scenario("same", treatments=1.0, starts=made.end)], period_end=made.end)
    row = result.details["scenarios"].set_index("scenario").loc["same"]
    assert row["change in waiting"] == 0 and row["change range"] == "0 to 0"


def test_scenarios_other_tools_cannot_run_are_refused_by_them_and_theirs_here(made):
    with pytest.raises(ValueError, match="cannot simulate"):
        ht.waiting_list(made.pathways, **COLUMNS, scenarios=[Scenario("shorter", stay=0.9)], period_end=made.end)
    hospital = ht.synthetic.make_hospital(seed=1, days=120, scale=0.3)
    with pytest.raises(ValueError, match="cannot simulate"):
        ht.beds(hospital.spells, start="admitted", end="discharged", scenarios=[Scenario("more", treatments=1.1)])
    with pytest.raises(ValueError, match="range for admissions"):
        ht.waiting_list(made.pathways, **COLUMNS, scenarios=[Scenario("either", admissions=(0.9, 1.1))], period_end=made.end)
    with pytest.raises(ValueError, match="not in the data"):
        ht.waiting_list(made.pathways, **FULL, scenarios=[Scenario("x", treatments=1.1, groups=["Cardiology"])], period_end=made.end)
    with pytest.raises(ValueError, match="no group column"):
        ht.waiting_list(made.pathways, **COLUMNS, scenarios=[Scenario("x", treatments=1.1, groups=["Orthopaedics"])], period_end=made.end)


# ---- when the table does not say how pathways ended ---------------------------------------------------------


def test_without_outcomes_exits_are_counted_and_nothing_is_said_about_treatments(made):
    result = ht.waiting_list(made.pathways, start="joined", end="ended", weeks=12, runs=30, period_end=made.end)
    assert "treated per week" not in result.headline and "left per week" in result.headline
    assert "leaving the list" in result.details and "treatment order" not in result.details
    assert "treated" not in result.details["flows"].columns
    assert any("does not say how pathways ended" in line for line in result.assumptions)
    for asked in (dict(scenarios=[Scenario("more", treatments=1.1)]), dict(target=100, by=made.end + pd.Timedelta(weeks=8)), dict(order="longest first")):
        with pytest.raises(ValueError, match="does not say which exits were treatments"):
            ht.waiting_list(made.pathways, start="joined", end="ended", period_end=made.end, **asked)
    allowed = ht.waiting_list(made.pathways, start="joined", end="ended", weeks=12, runs=30, period_end=made.end, scenarios=[Scenario("fewer", admissions=0.9)])
    assert allowed.details["scenarios"].set_index("scenario").loc["fewer", "change in waiting"] < 0


def test_treated_true_says_every_exit_was_a_treatment(made):
    result = ht.waiting_list(made.pathways, start="joined", end="ended", treated=True, weeks=12, runs=30, period_end=made.end)
    flows = result.details["flows"]
    assert flows["removed"].sum() == 0
    assert flows["treated"].sum() == made.pathways["ended"].between(made.end - pd.Timedelta(weeks=26), made.end, inclusive="left").sum()


# ---- refusals -----------------------------------------------------------------------------------------


def test_what_cannot_be_answered_is_refused_by_name(made):
    p, end = made.pathways, made.end
    with pytest.raises(ColumnError, match="no rows"):
        ht.waiting_list(p.iloc[:0], **COLUMNS)
    with pytest.raises(ColumnError, match="nobody is waiting"):
        ht.waiting_list(p.dropna(subset=["ended"]), **COLUMNS, period_end=end + pd.Timedelta(weeks=1))
    with pytest.raises(ColumnError, match="is after"):
        ht.waiting_list(p.assign(clock_start=p["joined"] + pd.Timedelta(days=1)), **COLUMNS, period_end=end)
    with pytest.raises(ColumnError, match="is before"):
        ht.waiting_list(p.assign(ended=p["joined"] - pd.Timedelta(days=1)), **COLUMNS, period_end=end)
    with pytest.raises(ColumnError, match="not in 'outcome'"):
        ht.waiting_list(p, **(COLUMNS | {"treated": "operated"}), period_end=end)
    with pytest.raises(ColumnError, match="nothing in 'outcome' to say how"):
        ht.waiting_list(p.assign(outcome=None), **COLUMNS, period_end=end)
    with pytest.raises(ValueError, match="which values of 'outcome' mean"):
        ht.waiting_list(p, start="joined", end="ended", outcome="outcome", period_end=end)
    with pytest.raises(ValueError, match="no outcome column"):
        ht.waiting_list(p, start="joined", end="ended", treated="treated", period_end=end)
    with pytest.raises(ColumnError, match="reaches back"):
        ht.waiting_list(p[p["joined"] >= end - pd.Timedelta(weeks=5)], **COLUMNS, period_end=end)
    with pytest.raises(ColumnError, match="not after the extract"):
        ht.waiting_list(p, **COLUMNS, target=10, by=end - pd.Timedelta(days=1), period_end=end)
    with pytest.raises(ValueError, match="go together"):
        ht.waiting_list(p, **COLUMNS, target=10, period_end=end)
    with pytest.raises(ValueError, match="not both"):
        ht.waiting_list(p, **COLUMNS, target=0.5, over=52, within=18, by=end + pd.Timedelta(weeks=4), period_end=end)
    with pytest.raises(ValueError, match="no target was given"):
        ht.waiting_list(p, **COLUMNS, over=52, period_end=end)
    with pytest.raises(ValueError, match="order must be one of"):
        ht.waiting_list(p, **COLUMNS, order="oldest", period_end=end)
    with pytest.raises(ValueError, match="needs a priority column"):
        ht.waiting_list(p, **COLUMNS, order="priority then longest", period_end=end)
    with pytest.raises(ValueError, match="most urgent first"):
        ht.waiting_list(p, **COLUMNS, priority="priority", order="priority then longest", period_end=end)
    with pytest.raises(ValueError, match="every priority once"):
        ht.waiting_list(p, **COLUMNS, priority="priority", order="priority then longest", urgent_first=["urgent"], period_end=end)
    with pytest.raises(ColumnError):
        ht.waiting_list(p, start="joined", end="left", period_end=end)


def test_a_group_called_all_is_refused(made):
    with pytest.raises(ColumnError):
        ht.waiting_list(made.pathways.assign(specialty="all"), **FULL, period_end=made.end)


# ---- checks ---------------------------------------------------------------------------------------------


def test_a_tidy_list_passes_its_checks(result):
    assert result.ok, result.diagnostics()


def test_a_step_in_activity_part_way_through_the_history_fails_a_check():
    made = ht.synthetic.make_waiting_list(seed=2, weeks=60, scale=0.3, after={"week": 47, "treatments": 1.5})
    result = ht.waiting_list(made.pathways, **COLUMNS, weeks=12, runs=30, period_end=made.end)
    failed = {check.name: check.detail for check in result.checks if not check.passed}
    assert "the weeks learned from were steady" in failed
    assert "treatments averaged" in failed["the weeks learned from were steady"]


def test_pathways_whose_end_was_never_recorded_fail_a_check(made):
    old = made.pathways.head(15).assign(pathway_id=-1, joined=made.end - pd.Timedelta(weeks=600), clock_start=made.end - pd.Timedelta(weeks=600), ended=pd.NaT, outcome=None)
    result = ht.waiting_list(pd.concat([made.pathways, old]), **COLUMNS, weeks=8, runs=20, period_end=made.end)
    failed = [check.name for check in result.checks if not check.passed]
    assert "nobody waiting has been on the list far longer than anyone who left" in failed


def test_a_short_history_is_used_and_flagged(made):
    recent = made.pathways[made.pathways["ended"].isna() | (made.pathways["ended"] >= made.end - pd.Timedelta(weeks=10))]
    recent = recent[recent["joined"] >= made.end - pd.Timedelta(weeks=10)]
    result = ht.waiting_list(recent, start="joined", end="ended", outcome="outcome", treated="treated", weeks=8, runs=20, period_end=made.end)
    assert result.settings["history"] < 13
    assert not next(check for check in result.checks if check.name == "enough history to learn the rates from").passed


def test_a_small_class_borrows_its_groups_rates_and_says_so(made):
    rare = made.pathways.copy()
    rare.loc[rare.index[:30], "priority"] = "cancer"
    result = ht.waiting_list(rare, **FULL, weeks=8, runs=20, period_end=made.end)
    assert any("Too few exits" in line and "cancer" in line for line in result.assumptions)


# ---- the result -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_it_draws(result, engine):
    pytest.importorskip(engine)
    assert result.plot(backend=engine) is not None


def test_it_records_how_it_was_made_and_writes_to_excel(result, tmp_path):
    pytest.importorskip("openpyxl")
    assert result.settings["tool"] == "waiting_list"
    assert result.settings["column used as clock_start"] == "clock_start"
    path = result.to_excel(tmp_path / "list.xlsx")
    with pd.ExcelFile(path) as book:
        sheets = book.sheet_names
    assert "Treatment order" in sheets and "Approaching thresholds" in sheets


def test_by_group_adds_up_to_the_whole(result):
    by_group = result.details["by group"]
    assert by_group["waiting now"].sum() == result.headline["waiting now"]
    assert set(by_group["group"]) == {"Orthopaedics", "General surgery", "Ophthalmology"}
