"""Black-box waiting-list checks. Run with python -m pytest -q test_hospitools_070.py."""
import pandas as pd
import pytest
import hospitools as ht

NOW = pd.Timestamp("2026-01-05")
WEEK = pd.Timedelta(weeks=1)


def steady():
    # Ten new pathways a week, all treated exactly five weeks later.
    joined = pd.date_range(end=NOW - WEEK, periods=31, freq="7D").repeat(10) + pd.Timedelta(hours=12)
    ends = joined + 5 * WEEK
    return pd.DataFrame({"joined": joined, "ended": ends.where(ends < NOW), "pid": range(len(joined))})


def forecast(table, **options):
    defaults = dict(start="joined", end="ended", period_end=NOW, treated=True, weeks=10, runs=100, seed=0)
    return ht.waiting_list(table, **(defaults | options))


def test_regular_five_week_service_keeps_its_wait_distribution():
    result = forecast(steady(), thresholds=[6])
    assert (result.table.tail(10)["waiting"] == 50).all()
    assert (result.table.tail(10)["6 weeks or more"] == 0).all()


def test_minimum_below_half_of_current_activity():
    result = forecast(steady(), target=130, by=NOW + 10 * WEEK,
                      scenarios=[ht.Scenario("two", treatments=0.2)])
    scenarios = result.details["scenarios"].set_index("scenario")
    assert scenarios.loc["two", "waiting on 2026-03-16"] == 130
    assert result.headline["treatments per week needed"] == 2  # 50 + 100 - 20


def test_no_treatments_needed_if_threshold_cannot_be_reached():
    result = forecast(steady(), target=0, over=18, by=NOW + 10 * WEEK)
    assert result.headline["treatments per week needed"] == 0


def test_no_negative_treatment_requirements_when_removals_exceed_additions():
    joined = pd.date_range(end=NOW - 27 * WEEK, periods=150, freq="h")
    ended = list(pd.date_range(end=NOW - WEEK, periods=26, freq="7D").repeat(4)) + [pd.NaT] * 46
    table = pd.DataFrame({"joined": joined, "ended": ended,
                          "how": ["treated", "other", "other", "other"] * 26 + [None] * 46})
    result = forecast(table, outcome="how", treated="treated", target=45, by=NOW + 10 * WEEK)
    assert result.headline["treatments per week that would hold the list level"] == 0
    assert result.headline["treatments per week needed"] == 0


def test_wait_target_does_not_claim_a_post_deadline_rate_from_pre_deadline_flows():
    # Even if nobody is treated, the oldest wait after one week is five weeks.
    result = forecast(steady(), over=6, target=0, by=NOW + WEEK)
    assert "treatments per week to hold it there afterwards" not in result.headline
    assert result.headline["net additions per week approaching the target date"] == 10


def test_synthetic_future_additions_preserve_every_pre_change_pathway():
    def history(after):
        made = ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2, after=after)
        cutoff = made.start + 40 * WEEK
        data = made.pathways.loc[made.pathways.joined < cutoff].copy()
        data.loc[data.ended >= cutoff, ["ended", "outcome"]] = [pd.NaT, None]
        return data.reset_index(drop=True)

    pd.testing.assert_frame_equal(history(None), history({"week": 40, "additions": 1.1}))


def test_duplicate_extract_with_pathway_ids_is_flagged():
    data = steady()
    assert forecast(data).ok
    result = forecast(pd.concat([data, data], ignore_index=True))
    failed = result.diagnostics().query("not passed")
    assert "no row is an exact copy of another" in set(failed["check"])


def test_integer_treatment_code_works_like_a_one_element_list():
    data = steady()
    data["code"] = data.ended.notna().astype(int)
    expected = forecast(data, outcome="code", treated=[1])
    actual = forecast(data, outcome="code", treated=1)
    pd.testing.assert_frame_equal(actual.table, expected.table)


def test_unknown_exit_types_do_not_report_zero_treatments():
    result = forecast(steady(), treated=None, scenarios=[ht.Scenario("fewer", admissions=0.8)])
    assert not any("treat" in key for key in result.details["scenarios"].columns)


@pytest.mark.parametrize("short,long,remaining,over52", [(8, 0, 48, 48), (4, 2, 72, 24), (0, 4, 96, 0)])
def test_two_sessions_a_week_for_twelve_weeks(short, long, remaining, over52):
    """Model the completions from two identical four-hour lists each week.

    Use separate groups to fix the weekly procedure mix. This checks the
    waiting-list arithmetic only. Session timing is assumed, not simulated.
    """
    rows = [(NOW - 10 * WEEK, pd.NaT, "45 min")] * 96 + [(NOW - 52 * WEEK, pd.NaT, "90 min")] * 48
    # Supply the same weekly completions in each historical week.
    for weeks_ago in range(1, 27):
        end = NOW - weeks_ago * WEEK + pd.Timedelta(hours=10)
        rows.extend((NOW - 40 * WEEK, end, group) for group in ["45 min"] * short + ["90 min"] * long)
    table = pd.DataFrame(rows, columns=["joined", "ended", "duration"])
    result = forecast(table, group="duration", order="longest first", weeks=12, history=26,
                      scenarios=[ht.Scenario("no arrivals", admissions=0)])
    scenario = result.details["scenarios"].set_index("scenario").loc["no arrivals"]
    assert scenario["waiting on 2026-03-30"] == remaining
    assert scenario["52 weeks or more"] == over52


# ---- added with the fixes: the same faults looked for in less tidy lists --------------------------------

import importlib

import numpy as np

wl = importlib.import_module("hospitools.waiting_list")


def irregular(seed, low=5, high=8):
    # Eight to fourteen join each week, and each is treated at some point between five and nine weeks later.
    rng = np.random.default_rng(seed)
    rows = []
    for weeks_ago in range(1, 45):
        count = rng.integers(8, 15)
        joined = NOW - weeks_ago * WEEK + pd.to_timedelta(rng.uniform(0, 7, count), unit="D")
        ends = joined + pd.to_timedelta(rng.uniform(low * 7, (high + 1) * 7 - 0.01, count), unit="D")
        rows.append(pd.DataFrame({"joined": joined, "ended": ends}))
    table = pd.concat(rows, ignore_index=True)
    return table.assign(ended=table["ended"].where(table["ended"] < NOW))


@pytest.mark.parametrize("seed", range(4))
def test_weeks_in_which_nobody_is_ever_treated_keep_a_chance_of_nothing(seed):
    result = forecast(irregular(seed), thresholds=[5, 12], weeks=12)
    order = result.details["treatment order"]
    assert order.iloc[0]["weeks waited"] == "0 to 4"
    assert order.iloc[0]["chance of being treated in a week"] == 0
    assert order["chance of being treated in a week"].iloc[1:].is_monotonic_increasing  # and likelier the longer the wait
    ahead = result.table.tail(12)
    assert (ahead["12 weeks or more"] <= 0.05 * ahead["waiting"]).all()
    assert (ahead["5 weeks or more"] > 0).all()  # nobody is treated before five weeks, so some have always waited five


def test_a_service_that_treats_at_two_separate_lengths_of_wait_keeps_them_separate():
    # Half are treated at exactly four weeks and half at exactly nine: nobody at five to eight.
    joined = pd.date_range(end=NOW - WEEK, periods=40, freq="7D").repeat(10) + pd.Timedelta(hours=12)
    waits = pd.to_timedelta([4 * 7] * 5 + [9 * 7] * 5, unit="D")
    ends = joined + pd.TimedeltaIndex(list(waits) * 40)
    table = pd.DataFrame({"joined": joined, "ended": ends.where(ends < NOW)})
    result = forecast(table, thresholds=[10])
    order = result.details["treatment order"].set_index("weeks waited")["chance of being treated in a week"]
    assert order["0 to 3"] == 0 and order["5 to 8"] == 0
    assert order["4 to 4"] == pytest.approx(0.5) and order.iloc[-1] == pytest.approx(1)
    assert (result.table.tail(10)["waiting"] == 65).all()  # five a week for four weeks and five a week for nine
    assert (result.table.tail(10)["10 weeks or more"] == 0).all()


def test_bands_join_what_agrees_and_keep_apart_what_clearly_does_not():
    rng = np.random.default_rng(0)
    waiting = np.full(60, 2000.0)
    # one rate throughout, with chance scatter: no reason for more bands than the events can support
    flat = rng.poisson(0.01 * waiting)
    edges = wl._bands(flat, waiting, 60)
    counts = np.add.reduceat(flat, edges)
    assert len(edges) <= flat.sum() // 60 and (counts >= 60).all()
    # a rate that is nothing for ten weeks and then the same as before
    stepped = np.r_[np.zeros(10, dtype=int), flat[10:]]
    assert 10 in wl._bands(stepped, waiting, 60)
    # weeks nobody was in say nothing, and join their neighbour
    assert list(wl._bands(np.r_[80, np.zeros(20, dtype=int)], np.r_[100.0, np.zeros(20)], 60)) == [0]
    # too few people in the early weeks to say that nobody is treated then
    assert list(wl._bands(np.r_[0, 0, 80], np.r_[3.0, 3.0, 100.0], 60)) == [0]


@pytest.mark.parametrize("change", [{"additions": 1.1}, {"additions": 0.8}, {"treatments": 1.2}, {"removals": 2.0}, {"order": "longest first"}])
def test_a_synthetic_change_alters_nothing_before_it_and_no_arrival_it_did_not_add(change):
    same = ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2)
    changed = ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2, after={"week": 40, **change})
    cutoff = same.start + 40 * WEEK

    def before(pathways):
        data = pathways.loc[pathways["joined"] < cutoff].drop(columns="pathway_id").copy()
        data.loc[data["ended"] >= cutoff, ["ended", "outcome"]] = [pd.NaT, None]
        return data.reset_index(drop=True)

    pd.testing.assert_frame_equal(before(same.pathways), before(changed.pathways))
    who = ["joined", "clock_start", "priority", "specialty"]
    later_same = same.pathways.loc[same.pathways["joined"] >= cutoff, who]
    later_changed = changed.pathways.loc[changed.pathways["joined"] >= cutoff, who]
    both = later_same.merge(later_changed, on=who)
    if change.get("additions", 1) > 1:
        assert len(both) == len(later_same) < len(later_changed)  # everyone who joined still joins, and more besides
    elif change.get("additions", 1) < 1:
        assert len(both) == len(later_changed) < len(later_same)  # nobody new: some of those who joined do not
    else:
        assert len(both) == len(later_same) == len(later_changed)


def test_a_list_that_shrinks_untreated_says_so_and_gives_no_negative_figure():
    joined = pd.date_range(end=NOW - 27 * WEEK, periods=150, freq="h")
    ended = list(pd.date_range(end=NOW - WEEK, periods=26, freq="7D").repeat(4)) + [pd.NaT] * 46
    table = pd.DataFrame({"joined": joined, "ended": ended, "how": ["treated", "other", "other", "other"] * 26 + [None] * 46})
    result = forecast(table, outcome="how", treated="treated", target=45, by=NOW + 10 * WEEK)
    assert any("shrinks with no treatments at all" in line for line in result.assumptions)
    assert result.headline["fewer than now"] == result.headline["treated per week"]
    # net additions are additions less removals, and here that is honestly below nothing; no other figure may be
    numbers = [value for key, value in result.headline.items() if isinstance(value, (int, float, np.integer, np.floating)) and not key.startswith("net additions")]
    assert min(numbers) >= 0 and result.headline["net additions per week approaching the target date"] < 0


def test_the_search_reaches_down_to_no_treatments_and_says_what_net_additions_are():
    result = forecast(steady(), target=0, over=18, by=NOW + 10 * WEEK)
    table = result.details["activity needed"]
    assert table["against now"].min() == 0 and table["chance of meeting the target"].iloc[0] == 1
    assert any("not the activity that would keep the target met afterwards" in line for line in result.assumptions)


@pytest.mark.parametrize("treated", [True, 1, 1.0, "1", [1]])
def test_treated_true_means_every_exit_only_when_it_is_really_true(treated):
    data = steady()
    data["code"] = data["ended"].notna().astype(int)
    if treated is True:
        with pytest.raises(ValueError, match="which values of 'code' mean"):
            forecast(data, outcome="code", treated=True)
        assert forecast(data, treated=True).ok
    elif treated == "1":
        with pytest.raises(ht.ColumnError, match="not in 'code'"):
            forecast(data, outcome="code", treated="1")
    else:
        assert forecast(data, outcome="code", treated=treated).headline["treated per week"] == 10
        with pytest.raises(ValueError, match="no outcome column"):
            forecast(data, treated=treated)


def test_two_patients_with_the_same_dates_are_not_called_copies():
    data = steady().drop(columns="pid")  # ten a week share their dates exactly, and that is all the table holds
    assert forecast(data).ok
    assert forecast(steady()).ok  # an identifier tells them apart


def test_scatter_between_two_close_levels_of_activity_is_not_read_as_activity_making_things_worse():
    # found while checking the fixes: 0.775 at 99.6 a week and 0.710 at 99.9, from 200 futures, refused a figure
    made = ht.synthetic.make_waiting_list(seed=326, weeks=104, scale=0.3)
    result = ht.waiting_list(made.pathways, start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated",
                             priority="priority", group="specialty", period_end=made.end, by=made.end + 39 * WEEK, seed=326, over=52, target=13)
    assert isinstance(result.headline["treatments per week needed"], float)
    assert all(check.passed for check in result.checks if check.name == "more treatments bring the target nearer")
