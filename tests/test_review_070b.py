"""A second review of 0.7.0, by reading the code: each fault it found that was real, held down by a test."""

import importlib
import math

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools import Scenario
from hospitools import _ahead, _stats
from hospitools.results import Check, Result, _shown

wl = importlib.import_module("hospitools.waiting_list")
forecast_module = importlib.import_module("hospitools.forecast")
queueing = importlib.import_module("hospitools.queueing")

COLUMNS = dict(start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated")


@pytest.fixture(scope="module")
def made():
    return ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2)


def pieces(made, history=26, weeks=20, runs=40):
    data = made.pathways.rename(columns={"joined": "start", "ended": "end", "clock_start": "clock", "specialty": "group"})
    data = data.assign(treated=data["outcome"].eq("treated"))
    past = wl._lay_out(data, made.end, history, [18, 52], weeks, labelled=True)
    weights = np.random.default_rng(0).multinomial(history, np.full(history, 1 / history), size=runs).astype(float)
    return past, wl._learn(past, weights), np.random.default_rng(1).integers(0, history, size=(runs, weeks))


# ---- waiting_list ---------------------------------------------------------------------------------


def test_a_check_of_one_groups_list_leaves_every_other_group_exactly_as_it_was(made):
    # the check drew from the same stream as ordinary removals, so removals everywhere else shifted
    past, rates, drawn = pieces(made)
    where = past.groups.index("Orthopaedics")
    checked = Scenario("check", validation=0.2, groups=["Orthopaedics"])
    base = wl._simulate(past, rates, drawn, wl.BASELINE, "as now", None, [18, 52], seed=0)
    after = wl._simulate(past, rates, drawn, checked, "as now", None, [18, 52], seed=0)
    others = [g for g in range(len(past.groups)) if g != where]
    assert (after.waiting[:, :, others] == base.waiting[:, :, others]).all()
    assert (after.waiting[:, 1:, where] < base.waiting[:, 1:, where]).all()


def test_a_check_that_removes_nobody_changes_nothing(made):
    past, rates, drawn = pieces(made)
    base = wl._simulate(past, rates, drawn, wl.BASELINE, "as now", None, [18, 52], seed=0)
    same = wl._simulate(past, rates, drawn, Scenario("later", validation=0.2, starts=made.end + pd.Timedelta(weeks=99)), "as now", None, [18, 52], seed=0)
    assert (same.waiting == base.waiting).all() and (same.over == base.over).all()


@pytest.mark.parametrize("treated", [np.int64(1), np.float64(1.0), np.array([1]), (1,), {1}])
def test_treated_takes_numpy_numbers_and_any_collection(made, treated):
    data = made.pathways.assign(code=made.pathways["outcome"].eq("treated").astype(int).where(made.pathways["ended"].notna()))
    plain = ht.waiting_list(data, start="joined", end="ended", outcome="code", treated=1, weeks=4, runs=20, period_end=made.end)
    other = ht.waiting_list(data, start="joined", end="ended", outcome="code", treated=treated, weeks=4, runs=20, period_end=made.end)
    pd.testing.assert_frame_equal(plain.to_frame(), other.to_frame())


def test_a_list_where_nobody_has_waited_long_passes_the_never_recorded_check(made):
    result = ht.waiting_list(made.pathways, **COLUMNS, weeks=1, runs=20, period_end=made.end)
    check = next(c for c in result.checks if c.name.startswith("nobody waiting has been on the list far longer"))
    assert check.passed and check.detail == "none"


# ---- Student's t: one copy ---------------------------------------------------------------------------


def test_forecast_uses_the_same_students_t_as_the_other_tools():
    assert forecast_module.t_quantile is _stats.t_quantile is _ahead.t_quantile
    assert not hasattr(forecast_module, "_t_quantile")
    # the approximation it replaces gave 5.57 and 2.88 for these
    assert _stats.t_quantile(0.95, 1) == pytest.approx(6.3138, abs=1e-3)
    assert _stats.t_quantile(0.95, 2) == pytest.approx(2.9200, abs=1e-3)
    assert _stats.t_quantile(0.975, 30) == pytest.approx(2.0423, abs=1e-3)


# ---- Scenario ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["admissions", "stay"])
def test_a_scenario_takes_numpy_numbers_and_refuses_what_is_not_a_finite_number(name):
    assert getattr(Scenario("x", **{name: np.float64(0.9)}), name) == 0.9
    assert getattr(Scenario("x", **{name: np.int64(1)}), name) == 1.0
    assert getattr(Scenario("x", **{name: (np.float32(0.5), np.float64(1.5))}), name) == (0.5, 1.5)
    assert Scenario("x", **{name: np.float64(0.9)}).key() == Scenario("x", **{name: 0.9}).key()
    for bad in (float("inf"), float("nan"), np.inf, True, np.True_, "1", (0.9, float("inf"))):
        with pytest.raises(ValueError):
            Scenario("x", **{name: bad})


def test_the_same_groups_named_in_another_order_are_the_same_change():
    assert Scenario("x", stay=0.9, groups=("A", "B")).key() == Scenario("y", stay=0.9, groups=["B", "A"]).key()
    assert Scenario("x", stay=0.9, groups=("A", "B")).key() != Scenario("x", stay=0.9, groups=("A", "C")).key()
    assert Scenario("z", stay=0.9).key() == 558659301  # and a key from before is what it was


# ---- data_quality ------------------------------------------------------------------------------------


def test_a_row_that_starts_while_an_open_row_for_the_same_person_is_running_is_an_overlap():
    table = pd.DataFrame({
        "who": ["a", "a", "b", "b", "c", "c"],
        "start": pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-01", "2026-01-05", "2026-01-01", "2026-01-05"]),
        "end": pd.to_datetime([None, "2026-01-07", None, None, "2026-01-03", None]),  # open then closed; open twice; closed then open
    })
    result = ht.data_quality(table, start="start", end="end", person="who")
    row = result.to_frame().set_index("check").loc["nobody is in two places at once"]
    assert not row["passed"] and row["rows"] == 2  # a's second and b's second; c's first had ended


def test_a_count_of_weeks_is_not_given_as_a_share_of_rows():
    days = pd.date_range("2026-01-05", periods=140, freq="D")
    rows = pd.DataFrame({"start": days.repeat(8)})
    rows = rows[~rows["start"].between("2026-03-02", "2026-03-08")]  # one week of data missing
    table = ht.data_quality(rows, start="start").to_frame().set_index("check")
    weeks = table.loc["every week has about the usual number of rows"]
    assert not weeks["passed"] and weeks["rows"] == 1 and math.isnan(weeks["share of rows"])
    assert table["share of rows"].drop("every week has about the usual number of rows").notna().all()


# ---- occupancy -----------------------------------------------------------------------------------------


def test_a_stay_that_ends_exactly_as_the_period_starts_is_not_in_progress():
    table = pd.DataFrame({"s": pd.to_datetime(["2026-01-01 08:00", "2026-01-02 09:00"]), "e": pd.to_datetime(["2026-01-03 00:00", "2026-01-05 00:00"])})
    result = ht.occupancy(table, start="s", end="e", freq="D", period_start="2026-01-03")
    assert result.to_frame()["occupied"].iloc[0] == 1
    assert any(line.startswith("1 stays were already in progress") for line in result.assumptions)


# ---- results -------------------------------------------------------------------------------------------


def test_a_very_small_number_is_not_printed_as_nothing():
    assert _shown(1e-10) == "1e-10" and _shown(-2.5e-7) == "-2.5e-07"
    assert _shown(0.00012345) == "0.000123" and _shown(0.0) == "0" and _shown(12.3456) == "12.35"


def test_details_whose_names_differ_only_in_case_each_get_a_sheet(tmp_path):
    pytest.importorskip("openpyxl")
    one = pd.DataFrame({"a": [1]})
    result = Result("demo", {"n": 1}, one, [], [Check("fine", True, "yes")], details={"Flows": one, "flows": one.assign(a=2), "FLOWS": one.assign(a=3)})
    path = result.to_excel(tmp_path / "case.xlsx")
    with pd.ExcelFile(path) as book:
        names = [n for n in book.sheet_names if n.lower().startswith("flows")]
        assert len(names) == 3 and len({n.lower() for n in names}) == 3
    assert sorted(int(pd.read_excel(path, sheet_name=n)["a"].iloc[0]) for n in names) == [1, 2, 3]


# ---- queue -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arrivals,service,within,target", [(6, 1 / 3, 0, 0.9), (40, 0.5, 0.25, 0.95), (3, 2.5, 1, 0.99), (900, 1.0, 0, 0.999), (0.2, 1.0, 0, 0.5)])
def test_the_search_for_servers_finds_what_trying_each_number_in_turn_finds(arrivals, service, within, target):
    least = int(math.floor(arrivals * service)) + 1
    slow = least
    while queueing._row(arrivals, service, slow, within)["share waiting no longer than the limit"] < target:
        slow += 1
    result = ht.queue(arrivals=arrivals, service=service, within=within, target=target)
    needed = result.to_frame().loc[lambda t: t["meets the target"], "servers"].min()
    assert needed == slow


def test_renaming_the_groups_so_that_their_order_changes_alters_no_number(made):
    renamed = made.pathways.assign(specialty=made.pathways["specialty"].map({"Orthopaedics": "A bones", "General surgery": "Z general", "Ophthalmology": "M eyes"}))
    full = COLUMNS | dict(priority="priority", group="specialty")
    scenario = lambda group: [Scenario("more", treatments=1.2, groups=[group])]
    a = ht.waiting_list(made.pathways, **full, weeks=20, runs=40, period_end=made.end, scenarios=scenario("Ophthalmology"))
    b = ht.waiting_list(renamed, **full, weeks=20, runs=40, period_end=made.end, scenarios=scenario("M eyes"))
    pd.testing.assert_frame_equal(a.to_frame(), b.to_frame())
    pd.testing.assert_frame_equal(a.details["scenarios"], b.details["scenarios"])
    one, other = a.details["by group"].set_index("group"), b.details["by group"].set_index("group")
    assert (one.loc["Orthopaedics"] == other.loc["A bones"]).all()
