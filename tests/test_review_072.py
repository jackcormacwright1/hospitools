"""Public API checks for waiting lists in hospitools 0.7.2.

The tests use synthetic pathways and weekly counts with known totals.
New reporting labels match the proposed review patch.
"""
import pandas as pd
import pytest

import hospitools as ht

NOW = pd.Timestamp("2026-01-05")
WEEK = pd.Timedelta(weeks=1)


def steady(bookings=0):
    """Ten arrivals and ten completions each week, with 50 waiting at every boundary."""
    start = pd.date_range(end=NOW - WEEK, periods=31, freq="7D").repeat(10) + pd.Timedelta(hours=12)
    end = start + 5 * WEEK
    p = pd.DataFrame({"id": range(len(start)), "start": start, "end": end.where(end < NOW),
                      "booked": pd.NaT, "team": "A"})
    p.loc[p.index[p.end.isna()][:bookings], "booked"] = NOW + pd.Timedelta(days=1)
    return p


def run(p, **kwargs):
    defaults = dict(start="start", end="end", treated=True, period_end=NOW, weeks=1, runs=50, seed=0)
    return ht.waiting_list(p, **(defaults | kwargs))


def test_all_arrivals_count_even_if_they_cannot_yet_be_treated():
    p = steady()
    result = run(p.assign(free=p.start + 3 * WEEK), available_from="free", group="team")
    assert result.headline["waiting now and not yet available"] == 20
    assert result.headline["added per week (last 26 weeks)"] == 10
    assert result.headline["treatments per week that would hold the list level"] == 10
    assert result.details["by group"].iloc[0]["added per week"] == 10
    flows = result.details["flows"]
    opening = result.table.query("kind == 'observed'").waiting.iloc[:-1].to_numpy()
    assert (opening + flows.added - flows.treated - flows.removed == flows["waiting at the end"]).all()


def test_mixed_availability_in_different_teams():
    first = steady()
    first["free"] = first.start + WEEK
    other = steady().assign(team="B", free=pd.NaT)
    result = run(pd.concat([first, other], ignore_index=True), group="team", available_from="free")
    assert result.details["by group"].set_index("group")["added per week"].to_dict() == {"A": 10, "B": 10}
    assert (result.details["flows"].added == 20).all()


def test_treatment_profile_uses_only_the_available_population():
    p = steady()
    result = run(p.assign(free=p.start + 5 * WEEK), available_from="free")
    profile = result.details["treatment order"]
    # All ten are treated the week they become available.
    positive = profile.loc[profile["treated in a week"] > 0]
    assert positive["chance of being treated in a week"].tolist() == [1.0]


@pytest.mark.parametrize("included, remaining", [(True, 50), (False, 42)])
def test_booking_capacity_convention(included, remaining):
    result = run(steady(8), booked="booked", booked_in_activity=included)
    assert result.table.waiting.iloc[-1] == remaining


@pytest.mark.parametrize("included", [True, False])
def test_target_already_met_by_the_bookings_still_requires_those_treatments(included):
    result = run(steady(10), booked="booked", booked_in_activity=included, target=50, by=NOW + WEEK)
    assert result.headline["treatments per week needed"] == 10
    assert result.headline["already booked per week"] == 10
    assert result.headline["unbooked treatments per week needed"] == 0
    tried = result.details["activity needed"]
    assert (tried["treatments per week"] >= 10).all()


def test_booking_split_stops_at_the_deadline():
    p = steady(8)
    p.loc[p.index[-10:], "booked"] = NOW + 2 * WEEK
    result = run(p, booked="booked", target=52, by=NOW + WEEK, weeks=4)
    assert result.headline["treatments per week needed"] == 8
    assert result.headline["already booked per week"] == 8


def test_a_booking_before_availability_cannot_pass_silently():
    p = steady(8)
    result = run(p.assign(free=p.booked + 2 * WEEK), booked="booked", available_from="free")
    assert not result.ok
    assert any("booked before" in c.name and not c.passed for c in result.checks)
    assert result.headline["waiting now and not yet available"] == 8


def counts(people, end=NOW):
    table = pd.DataFrame({"week": pd.date_range(end=NOW - WEEK, periods=26, freq="7D"),
                          "added": 10, "treated": 10})
    snapshot = pd.DataFrame({"age": range(len(people)), "n": people})
    return ht.waiting_list_counts(table, when="week", additions="added", treatments="treated",
                                  snapshot=snapshot, weeks_waited="age", waiting="n",
                                  period_end=end, weeks=4, runs=50)


def test_matching_pathway_and_count_inputs_agree():
    result = counts([10] * 5)
    paths = run(steady(), order="longest first", weeks=4)
    assert result.ok
    pd.testing.assert_series_equal(result.table.waiting, paths.table.waiting)


@pytest.mark.parametrize("people", [[50], [10, 20, 10, 10]])
def test_recent_waits_must_fit_recent_additions(people):
    # Total list size still balances. In the second example it is the
    # two-week total that fails, even though the latest week fits.
    result = counts(people)
    assert not result.ok
    assert any("recent waits" in c.name and not c.passed for c in result.checks)


def test_a_midweek_snapshot_does_not_silently_shift_the_weekly_history():
    result = counts([10] * 5, end=NOW - pd.Timedelta(days=5))
    assert not result.ok
    assert any("complete final week" in c.name and not c.passed for c in result.checks)


# ---- added with the fixes -----------------------------------------------------------------------------------


def test_without_bookings_the_search_reports_what_it_did_before():
    result = run(steady(), target=130, by=NOW + 10 * WEEK, weeks=10)
    assert result.headline["treatments per week needed"] == 2 and result.headline["fewer than now"] == 8
    assert "already booked per week" not in result.headline and "unbooked treatments per week needed" not in result.headline
    assert list(result.details["activity needed"].columns) == ["treatments per week", "against now", "chance of meeting the target"]


def test_bookings_and_the_rest_add_up_at_every_level_tried():
    p = steady(4)
    result = run(p, booked="booked", target=45, by=NOW + 2 * WEEK, weeks=4)  # four booked in the first of two weeks: two a week
    tried = result.details["activity needed"]
    assert (tried["already booked per week"] == 2).all()
    assert ((tried["already booked per week"] + tried["unbooked treatments per week"] - tried["treatments per week"]).abs() < 1e-9).all()
    assert tried["treatments per week"].is_monotonic_increasing
    # 50 waiting, 20 join in two weeks, 45 allowed: 25 to treat, four of them booked already
    assert result.headline["treatments per week needed"] == pytest.approx(12.5, abs=0.5)
    assert result.headline["unbooked treatments per week needed"] == pytest.approx(result.headline["treatments per week needed"] - 2)
    assert result.headline["more than now"] == pytest.approx(result.headline["treatments per week needed"] - 10)
    on_top = run(p, booked="booked", booked_in_activity=False, target=45, by=NOW + 2 * WEEK, weeks=4)
    assert on_top.headline["treatments per week needed"] == pytest.approx(result.headline["treatments per week needed"], abs=0.5)
    assert any("beyond those already booked" in line for line in result.assumptions)


def test_someone_booked_and_unavailable_is_counted_once_in_each_headline():
    p = steady(8)
    result = run(p.assign(free=p.booked + 2 * WEEK), booked="booked", available_from="free")
    assert result.headline["waiting now"] == 50
    assert result.headline["waiting now with a date booked"] == 8 and result.headline["waiting now and not yet available"] == 8
    assert result.table.waiting.iloc[-1] == 50  # the booking is kept: eight booked and two others treated, ten join
    fine = run(p.assign(free=p.booked - WEEK), booked="booked", available_from="free")
    assert fine.ok


def test_the_profile_and_the_engine_use_the_same_people():
    p = steady()
    result = run(p.assign(free=p.start + 3 * WEEK), available_from="free")
    profile = result.details["treatment order"]
    assert "on the list and available in a week" in profile.columns and "on the list in a week" not in profile.columns
    assert profile["on the list and available in a week"].sum() == pytest.approx(30)  # ten at each of three, four and five weeks
    assert "on the list in a week" in result.details["removals"].columns  # anyone can leave untreated, available or not
    plain = run(p).details["treatment order"]
    assert "on the list in a week" in plain.columns and plain["on the list in a week"].sum() == pytest.approx(60)


def test_counts_checks_pass_when_the_snapshot_is_possible_and_say_what_is_wrong_when_not():
    result = counts([10] * 5)
    assert {c.name for c in result.checks} >= {"recent waits fit within recent additions", "the snapshot is at the end of a complete final week"}
    impossible = counts([50])
    detail = next(c.detail for c in impossible.checks if c.name == "recent waits fit within recent additions")
    assert "50 people in the snapshot have waited less than 1 week, and only 10 joined in that time" in detail
    second = next(c.detail for c in counts([10, 20, 10, 10]).checks if c.name == "recent waits fit within recent additions")
    assert "30 people in the snapshot have waited less than 2 weeks, and only 20 joined" in second
    older = counts([0] * 30 + [50])  # everyone has waited 30 weeks, longer than the counts go back: nothing to contradict
    assert older.ok
