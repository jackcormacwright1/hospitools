"""waiting_list_counts: the same engine, fed from weekly counts and one snapshot of the list."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools import ColumnError, Scenario

WEEK = pd.Timedelta(weeks=1)
NAMES = dict(when="week", additions="joined", treatments="treated", weeks_waited="weeks", waiting="people")


def weekly(joined=40, treated=38, gone=None, weeks=12):
    table = pd.DataFrame({"week": pd.date_range("2026-01-05", periods=weeks, freq="7D"), "joined": joined, "treated": treated})
    return table if gone is None else table.assign(gone=gone)


def snapshot():
    return pd.DataFrame({"weeks": range(30), "people": [40] * 10 + [20] * 20})


def by_hand(ages, joined, treated, weeks, thresholds):
    """One person at a time: everyone a week older, the newcomers join, the longest waiters are treated."""
    people = sorted(ages, reverse=True)
    rows = []
    for _ in range(weeks):
        people = sorted([age + 1 for age in people] + [0] * joined, reverse=True)[treated:]
        rows.append([len(people)] + [sum(age >= n for age in people) for n in thresholds])
    return np.array(rows)


def test_steady_counts_give_what_working_it_out_one_person_at_a_time_gives():
    result = ht.waiting_list_counts(weekly(), snapshot=snapshot(), **NAMES, weeks=20, runs=30, thresholds=[18, 26])
    ages = np.repeat(snapshot()["weeks"], snapshot()["people"]).tolist()
    expected = by_hand(ages, 40, 38, 20, [18, 26])
    ahead = result.table.tail(20)
    assert ahead["waiting"].tolist() == expected[:, 0].tolist()
    assert ahead["18 weeks or more"].tolist() == expected[:, 1].tolist()
    assert ahead["26 weeks or more"].tolist() == expected[:, 2].tolist()
    assert (ahead["waiting lower"] == ahead["waiting upper"]).all()  # every week of the history is the same, so every future is
    assert result.headline["waiting now"] == 800 and result.headline["waited 26 weeks or more now"] == 80


def test_the_list_of_past_weeks_is_worked_back_and_its_long_waits_are_left_empty():
    result = ht.waiting_list_counts(weekly(gone=1), snapshot=snapshot(), **NAMES, removals="gone", weeks=4, runs=30)
    seen = result.table[result.table["kind"] == "observed"]
    assert seen["waiting"].tolist() == [788 + k for k in range(13)]  # one more a week: 40 in, 38 treated, 1 removed
    assert seen["18 weeks or more"].iloc[:-1].isna().all() and seen["18 weeks or more"].iloc[-1] == 240
    flows = result.details["flows"]
    assert (flows["added"] == 40).all() and (flows["treated"] == 38).all() and (flows["removed"] == 1).all()
    assert result.headline["treatments per week that would hold the list level"] == 39
    assert "treatment order" not in result.details and "removals" not in result.details
    assert any("the fewest this activity could leave" in line for line in result.assumptions)


def test_without_a_removals_column_nobody_leaves_untreated():
    result = ht.waiting_list_counts(weekly(), snapshot=snapshot(), **NAMES, weeks=6, runs=30)
    assert result.headline["removed untreated per week"] == 0
    assert any("No removals were given" in line for line in result.assumptions)


def test_a_target_and_a_scenario_work_as_they_do_with_pathways():
    by = pd.Timestamp("2026-03-30") + 10 * WEEK
    result = ht.waiting_list_counts(weekly(), snapshot=snapshot(), **NAMES, runs=30, over=18, target=100, by=by,
                                    scenarios=[Scenario("more", treatments=1.25), Scenario("fewer join", admissions=0.5)])
    ages = np.repeat(snapshot()["weeks"], snapshot()["people"]).tolist()
    assert result.headline["chance of meeting the target as now"] == float(by_hand(ages, 40, 38, 10, [18])[-1, 1] <= 100)
    needed = result.headline["treatments per week needed"]
    assert by_hand(ages, 40, int(np.ceil(needed)), 10, [18])[-1, 1] <= 100 < by_hand(ages, 40, int(np.floor(needed)) - 1, 10, [18])[-1, 1]
    change = result.details["scenarios"].set_index("scenario")["change in waiting"]
    assert change["more"] < 0 and change["fewer join"] < 0
    exact = ht.waiting_list_counts(weekly(40, 40), snapshot=pd.DataFrame({"weeks": [2, 30], "people": [93, 7]}), **NAMES, runs=30,
                                   within=40, target=0.93, by=by)  # nobody reaches 40 weeks but the seven, who are treated first
    assert exact.headline["chance of meeting the target as now"] == 1


def test_the_tables_can_be_in_any_order_under_any_names_and_the_seed_decides_the_rest():
    flows = weekly(joined=[38, 45, 41, 36, 44, 40, 39, 47, 35, 42, 40, 43], treated=[36, 40, 39, 35, 41, 38, 40, 37, 39, 36, 41, 38], gone=[1, 0, 2, 1, 0, 1, 3, 0, 1, 1, 0, 2])
    a = ht.waiting_list_counts(flows, snapshot=snapshot(), **NAMES, removals="gone", weeks=13, runs=60)
    shuffled = flows.sample(frac=1, random_state=2).rename(columns={"week": "w", "joined": "a", "treated": "t", "gone": "r"})
    listed = snapshot().sample(frac=1, random_state=3).rename(columns={"weeks": "x", "people": "y"})
    b = ht.waiting_list_counts(shuffled, when="w", additions="a", treatments="t", removals="r", snapshot=listed, weeks_waited="x", waiting="y", weeks=13, runs=60)
    pd.testing.assert_frame_equal(a.table, b.table)
    other = ht.waiting_list_counts(flows, snapshot=snapshot(), **NAMES, removals="gone", weeks=13, runs=60, seed=1)
    assert not a.table.equals(other.table)
    longer = ht.waiting_list_counts(flows, snapshot=snapshot(), **NAMES, removals="gone", weeks=30, runs=60)
    pd.testing.assert_frame_equal(a.table, longer.table.iloc[: len(a.table)])
    ahead = a.table[a.table["kind"] == "forecast"]
    assert (ahead["waiting lower"] < ahead["waiting upper"]).all() and (ahead["waiting lower"] >= 0).all()
    split = pd.concat([snapshot(), pd.DataFrame({"weeks": [3, 3], "people": [5, 5]})])  # a length of wait given on more than one row is added up
    assert ht.waiting_list_counts(flows, snapshot=split, **NAMES, weeks=4, runs=20).headline["waiting now"] == 810


def test_counts_and_pathways_agree_about_the_size_of_the_same_list():
    made = ht.synthetic.make_waiting_list(seed=4, weeks=60, scale=0.3)
    p, end = made.pathways, made.end
    starts = pd.date_range(end=end - WEEK, periods=26, freq="7D")
    in_week = lambda column, extra=True: [int((p[column].between(day, day + WEEK, inclusive="left") & extra).sum()) for day in starts]
    flows = pd.DataFrame({"week": starts, "joined": in_week("joined"), "treated": in_week("ended", p["outcome"].eq("treated")), "gone": in_week("ended", p["outcome"].eq("removed"))})
    still = p[p["ended"].isna()]
    listed = ((end - still["clock_start"]).dt.days // 7).value_counts().rename_axis("weeks").reset_index(name="people")
    counts = ht.waiting_list_counts(flows, snapshot=listed, **NAMES, removals="gone", weeks=26, runs=100, period_end=end)
    paths = ht.waiting_list(p, start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated", weeks=26, runs=100, period_end=end)
    assert counts.headline["waiting now"] == paths.headline["waiting now"]
    assert counts.table[counts.table["kind"] == "observed"]["waiting"].tolist() == paths.table[paths.table["kind"] == "observed"]["waiting"].tolist()
    assert counts.headline["waited 52 weeks or more now"] == paths.headline["waited 52 weeks or more now"]
    last = f"waiting on {end + 26 * WEEK:%Y-%m-%d}"
    assert counts.headline[last] == pytest.approx(paths.headline[last], rel=0.03)
    key = f"waited 52 weeks or more on {end + 26 * WEEK:%Y-%m-%d}"
    assert counts.headline[key] <= paths.headline[key]  # longest first is the floor


def test_what_cannot_be_answered_is_refused_by_name():
    good, listed = weekly(), snapshot()
    with pytest.raises(ColumnError, match="one week apart"):
        ht.waiting_list_counts(good.drop(index=5), snapshot=listed, **NAMES)
    with pytest.raises(ColumnError, match="one week apart"):
        ht.waiting_list_counts(pd.concat([good, good.tail(1)]), snapshot=listed, **NAMES)
    with pytest.raises(ColumnError, match="at least 8"):
        ht.waiting_list_counts(good.head(5), snapshot=listed, **NAMES)
    with pytest.raises(ColumnError, match="whole numbers of 0 or more"):
        ht.waiting_list_counts(good.assign(joined=-1), snapshot=listed, **NAMES)
    with pytest.raises(ColumnError, match="whole numbers of 0 or more"):
        ht.waiting_list_counts(good.assign(treated=3.5), snapshot=listed, **NAMES)
    with pytest.raises(ColumnError, match="must be a count on every row"):
        ht.waiting_list_counts(good.assign(treated="many"), snapshot=listed, **NAMES)
    with pytest.raises(ColumnError, match="whole numbers of 0 or more"):
        ht.waiting_list_counts(good, snapshot=listed.assign(weeks=listed["weeks"] + 0.5), **NAMES)
    with pytest.raises(ColumnError, match="do not fit the snapshot"):
        ht.waiting_list_counts(weekly(joined=400), snapshot=listed, **NAMES)
    with pytest.raises(ColumnError, match="nobody is waiting"):
        ht.waiting_list_counts(good, snapshot=listed.assign(people=0), **NAMES)
    with pytest.raises(ColumnError, match="end of the last week"):
        ht.waiting_list_counts(good, snapshot=listed, **NAMES, period_end="2026-06-01")
    with pytest.raises(ColumnError, match="snapshot must be a table"):
        ht.waiting_list_counts(good, snapshot=[1, 2, 3], **NAMES)
    with pytest.raises(ColumnError):
        ht.waiting_list_counts(good, snapshot=listed, **(NAMES | {"waiting": "nobody"}))
    with pytest.raises(ValueError, match="cannot simulate"):
        ht.waiting_list_counts(good, snapshot=listed, **NAMES, scenarios=[Scenario("as it comes", order="as now")])
    with pytest.raises(ValueError, match="no group column"):
        ht.waiting_list_counts(good, snapshot=listed, **NAMES, scenarios=[Scenario("ortho", treatments=1.1, groups=["Orthopaedics"])])
    with pytest.raises(ValueError, match="go together"):
        ht.waiting_list_counts(good, snapshot=listed, **NAMES, target=5)
    with pytest.raises(ColumnError, match="not after the snapshot"):
        ht.waiting_list_counts(good, snapshot=listed, **NAMES, target=5, by="2026-01-01")


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_it_draws_writes_to_excel_and_records_how_it_was_made(backend, tmp_path):
    pytest.importorskip(backend)
    pytest.importorskip("openpyxl")
    result = ht.waiting_list_counts(weekly(gone=1), snapshot=snapshot(), **NAMES, removals="gone", weeks=6, runs=20)
    assert result.plot(backend=backend) is not None
    assert result.settings["tool"] == "waiting_list_counts" and result.settings["column used as additions"] == "joined"
    with pd.ExcelFile(result.to_excel(tmp_path / "counts.xlsx")) as book:
        assert "Flows" in book.sheet_names and "Parameters" in book.sheet_names
    assert not result.ok and [c.name for c in result.checks if not c.passed] == ["enough history to learn the rates from"]
    assert ht.waiting_list_counts(weekly(gone=1, weeks=20), snapshot=snapshot(), **NAMES, removals="gone", weeks=6, runs=20, period_end="2026-05-25").ok
