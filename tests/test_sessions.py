"""sessions: theatre lists run on what their cases really took, tested on lists with answers known by arithmetic or by construction."""

import numpy as np
import pandas as pd
import pytest

import hospitools as ht
from hospitools import ColumnError, Scenario

NAMES = dict(session="session_id", start="case_start", end="case_end", session_start="session_start", session_end="session_end")
FULL = NAMES | dict(procedure="procedure", surgeon="surgeon", planned="planned_minutes")
MINUTE = pd.Timedelta(minutes=1)


@pytest.fixture(scope="module")
def made():
    return ht.synthetic.make_theatres(seed=1, weeks=40, scale=0.5)


@pytest.fixture(scope="module")
def result(made):
    return ht.sessions(made.cases, **FULL, runs=4000, needed=60)


def clockwork(sessions=30, cases=5, minutes=30, gap=10, late=0, length=240, procedure="A"):
    """Lists where every case takes exactly ``minutes``, every gap is ``gap``, and every session starts ``late`` minutes late."""
    rows = []
    for number in range(sessions):
        opens = pd.Timestamp("2026-01-05 08:30") + pd.Timedelta(days=number)
        clock = opens + late * MINUTE
        for _ in range(cases):
            rows.append((f"S{number:03d}", opens, opens + length * MINUTE, clock, clock + minutes * MINUTE, procedure))
            clock += (minutes + gap) * MINUTE
    return pd.DataFrame(rows, columns=["session_id", "session_start", "session_end", "case_start", "case_end", "procedure"])


# ---- the synthetic lists ---------------------------------------------------------------------------


def test_the_synthetic_lists_are_the_same_for_the_same_seed_and_sound(made):
    again = ht.synthetic.make_theatres(seed=1, weeks=40, scale=0.5)
    pd.testing.assert_frame_equal(made.cases, again.cases)
    cases = made.cases
    assert (cases["case_end"] > cases["case_start"]).all()
    assert cases.groupby("session_id")[["session_start", "session_end"]].nunique().eq(1).all().all()
    following = cases["case_start"] - cases.groupby("session_id")["case_end"].shift()
    assert (following.dropna() >= pd.Timedelta(0)).all()  # nobody starts before the case before them has ended
    assert (cases.groupby("session_id")["case_start"].min() >= cases.groupby("session_id")["session_start"].first()).all()
    assert not ht.synthetic.make_theatres(seed=2, weeks=40, scale=0.5).cases.equals(cases)


# ---- lists where the answer is arithmetic -----------------------------------------------------------


def test_clockwork_lists_give_the_arithmetic():
    # thirty-minute cases ten minutes apart in four hours: six fit (230 minutes), seven do not (270)
    result = ht.sessions(clockwork(), **NAMES, procedure="procedure", needed=60, runs=200)
    h = result.headline
    assert h["sessions"] == 30 and h["cases"] == 150 and h["cases per session"] == 5
    assert h["share of session time spent operating"] == 0.625 and h["share of sessions that overran"] == 0
    assert h["minutes late starting, on average"] == 0 and h["minutes between cases, on average"] == 10
    assert h["session length planned for (minutes)"] == 240
    assert h["minutes to leave free for a 20% chance of overrun"] == 0
    assert h["cases per session booked that way"] == 6 and h["chance of overrun booked that way"] == 0
    assert h["sessions per week needed, booked as now"] == 12 and h["sessions per week needed, booked to the rule"] == 10
    assert h["booked as now range"] == "12.0 to 12.0" and h["booked to the rule range"] == "10.0 to 10.0"
    guide = result.details["booking guide"]
    assert guide["cases"].tolist() == ["6 × A"] and guide["chance of overrun"].iloc[0] == 0
    assert guide["minutes operating"].iloc[0] == 180 and guide["minutes unused at the end"].iloc[0] == 10
    rule = result.details["booking rule"].set_index("minutes left free")
    assert rule.loc[10, "cases per session"] == 6 and rule.loc[15, "cases per session"] == 5  # 230 fits with ten free, not with fifteen
    assert [c.name for c in result.checks if not c.passed] == ["enough sessions to learn from"]  # thirty is few; nothing else is wrong


def test_a_list_that_ends_exactly_on_time_has_not_overrun():
    # eight thirty-minute cases with no gaps fill four hours to the minute
    result = ht.sessions(clockwork(cases=8, gap=0), **NAMES, runs=200)
    assert result.headline["share of sessions that overran"] == 0 and (result.table["minutes past the planned end"] == 0).all()
    assert result.headline["cases per session booked that way"] == 8
    late = ht.sessions(clockwork(cases=8, gap=0, late=1), **NAMES, runs=200)
    assert late.headline["share of sessions that overran"] == 1 and late.headline["minutes over, when a session overran"] == 1
    assert late.headline["cases per session booked that way"] == 7  # the minute's lateness is allowed for, and eight no longer fit


def test_scenarios_change_what_fits_by_the_arithmetic():
    result = ht.sessions(clockwork(late=20), **NAMES, runs=200, needed=42,
                         scenarios=[Scenario("half the gap", turnaround=0.5), Scenario("on time", late_start=0), Scenario("both", turnaround=0.5, late_start=0)])
    table = result.details["scenarios"].set_index("scenario")
    # twenty late: 20 + 30n + 10(n - 1) within 240 gives five; with five-minute gaps six; on time six; both seven (exactly 240)
    assert table["cases per session"].to_dict() == {"baseline": 5, "half the gap": 6, "on time": 6, "both": 7}
    assert table.loc["both", "sessions per week needed"] == 6 and table.loc["half the gap", "change in cases per session"] == 1
    assert (table["chance of overrun"] == 0).all()
    assert list(result.details["scenario definitions"]["scenario"]) == ["half the gap", "on time", "both"]


def test_two_procedures_fill_a_session_in_every_way_that_fits():
    table = pd.concat([clockwork(sessions=20, cases=4, minutes=45, gap=0, procedure="short"),
                       clockwork(sessions=20, cases=2, minutes=90, gap=0, procedure="long").assign(session_id=lambda t: "L" + t["session_id"])])
    result = ht.sessions(table, **NAMES, procedure="procedure", runs=200)
    guide = result.details["booking guide"].set_index("cases")
    # four hours with no gaps: 45s and 90s that add up to 240 or as near under as nothing more will fit
    assert set(guide.index) == {"5 × short", "3 × short, 1 × long", "1 × short, 2 × long"}
    assert guide["minutes operating"].to_dict() == {"5 × short": 225, "3 × short, 1 × long": 225, "1 × short, 2 × long": 225}
    assert (guide["chance of overrun"] == 0).all()


def test_sessions_needed_times_cases_per_session_is_the_activity(result):
    h = result.headline
    assert h["sessions per week needed, booked to the rule"] * result.details["booking rule"].set_index("minutes left free").loc[
        h["minutes to leave free for a 20% chance of overrun"], "cases per session"] == pytest.approx(60)
    assert h["sessions per week needed, booked as now"] * result.table["cases"].mean() == pytest.approx(60)
    low, high = (float(v) for v in h["booked to the rule range"].split(" to "))
    assert low <= h["sessions per week needed, booked to the rule"] <= high
    none = ht.sessions(clockwork(), **NAMES, needed=0, runs=200)
    assert none.headline["sessions per week needed, booked to the rule"] == 0


# ---- against lists made by other code --------------------------------------------------------------------


def test_what_each_procedure_takes_is_recovered(made, result):
    truth = made.truth
    durations = result.details["durations"].set_index("procedure")
    typical_surgeon = np.mean(list(truth["surgeons"].values()))
    for name, about in truth["procedures"].items():
        assert durations.loc[name, "minutes on average"] == pytest.approx(about["minutes"] * typical_surgeon, rel=0.08)
        assert durations.loc[name, "share of cases"] == pytest.approx(result.details["durations"].set_index("procedure").loc[name, "cases"] / len(made.cases))
    assert result.headline["minutes between cases, on average"] == pytest.approx(truth["turnaround_minutes"], rel=0.05)
    assert (durations["booked less taken"].abs() < 8).all()
    by_surgeon = result.details["durations by surgeon"].groupby("surgeon")["against the procedure as a whole"].mean()
    assert by_surgeon["A"] < 0 < by_surgeon["F"]  # the quickest and the slowest in the truth


def test_the_chance_a_given_list_overruns_matches_the_truth(made, result):
    truth, rng = made.truth, np.random.default_rng(0)

    def really(counts, n=40_000):
        late = np.where(rng.random(n) < truth["share_starting_on_time"], rng.uniform(0, 4, n), 4 + rng.exponential(truth["minutes_late_when_late"] - 4, n))
        factor = rng.choice(list(truth["surgeons"].values()), n)  # one surgeon to a session
        total, cases = late, 0
        for name, number in counts.items():
            about = truth["procedures"][name]
            sigma = np.sqrt(np.log(1 + about["spread"] ** 2))
            for _ in range(number):
                total = total + rng.lognormal(np.log(about["minutes"]) - sigma**2 / 2, sigma, n) * factor
                cases += 1
        total = total + rng.gamma(4.0, truth["turnaround_minutes"] / 4.0, (n, cases - 1)).sum(axis=1)
        return float((total > truth["session_minutes"]).mean())

    guide = result.details["booking guide"].set_index("cases")
    checked = 0
    for mix, row in guide.iterrows():
        counts = {part.split(" × ")[1]: int(part.split(" × ")[0]) for part in mix.split(", ")}
        assert row["chance of overrun"] == pytest.approx(really(counts), abs=0.05), mix
        checked += 1
    assert checked >= 5


def test_the_lists_as_booked_overran_about_as_often_as_expected(result):
    assert result.ok, result.diagnostics()
    replay = result.details["replay"]
    assert replay["sessions"].sum() == result.headline["sessions"]
    assert ((replay["share that overran"] - replay["share expected to overrun"]).abs() < 0.15).all()


# ---- what must always hold --------------------------------------------------------------------------------


def test_more_time_left_free_never_means_more_cases_or_more_overruns(result):
    rule = result.details["booking rule"]
    assert rule["minutes left free"].is_monotonic_increasing
    assert rule["cases per session"].is_monotonic_decreasing
    # the lists differ from one buffer to the next, so the chance can tick up by a hair where it should be level
    assert (rule["chance of overrun"].diff().dropna() <= 0.01).all() and rule["chance of overrun"].iloc[-1] < rule["chance of overrun"].iloc[0]
    assert rule["chance of overrun"].between(0, 1).all() and (rule["cases per session"] >= 0).all()
    assert result.details["booking guide"]["chance of overrun"].le(0.2).all()
    assert result.details["booking guide"]["share of the session used"].is_monotonic_decreasing


def test_accepting_more_risk_never_books_fewer_cases(made):
    careful = ht.sessions(made.cases, **FULL, runs=500, risk=0.05)
    relaxed = ht.sessions(made.cases, **FULL, runs=500, risk=0.4)
    assert careful.headline["cases per session booked that way"] <= relaxed.headline["cases per session booked that way"]
    assert careful.headline["minutes to leave free for a 5% chance of overrun"] >= relaxed.headline["minutes to leave free for a 40% chance of overrun"]
    assert careful.details["booking guide"]["chance of overrun"].le(0.05).all()
    assert careful.details["booking guide"]["number of cases"].max() <= relaxed.details["booking guide"]["number of cases"].max()


def test_the_same_cases_in_another_order_under_other_names_give_the_same_numbers(made):
    kept = made.cases
    a = ht.sessions(kept, **FULL, runs=400, needed=50)
    other = kept.sample(frac=1, random_state=4).rename(columns={"session_id": "s", "case_start": "a", "case_end": "b", "session_start": "c", "session_end": "d", "procedure": "p", "surgeon": "w", "planned_minutes": "m"})
    other["p"] = other["p"].map(lambda name: "zz " + name[::-1])  # every procedure renamed, and their order with it
    b = ht.sessions(other, session="s", start="a", end="b", session_start="c", session_end="d", procedure="p", surgeon="w", planned="m", runs=400, needed=50)
    assert a.headline == b.headline
    pd.testing.assert_frame_equal(a.table, b.table)
    pd.testing.assert_frame_equal(a.details["booking rule"], b.details["booking rule"])
    numbers = lambda guide: guide.drop(columns="cases").sort_values(["share of the session used", "chance of overrun"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(numbers(a.details["booking guide"]), numbers(b.details["booking guide"]))
    text = kept.assign(**{c: kept[c].dt.strftime("%Y-%m-%d %H:%M:%S") for c in ("case_start", "case_end", "session_start", "session_end")})
    assert ht.sessions(text, **FULL, runs=400, needed=50).headline == a.headline


def test_the_same_seed_gives_the_same_answer_and_another_seed_another(made):
    a, b = ht.sessions(made.cases, **FULL, runs=400), ht.sessions(made.cases, **FULL, runs=400)
    pd.testing.assert_frame_equal(a.details["booking guide"], b.details["booking guide"])
    assert a.headline == b.headline
    assert not ht.sessions(made.cases, **FULL, runs=400, seed=1).details["booking rule"].equals(a.details["booking rule"])


# ---- checks ---------------------------------------------------------------------------------------------------


def test_lists_whose_cases_run_slow_together_fail_the_replay():
    rng = np.random.default_rng(1)
    rows = []
    for number in range(200):
        opens = pd.Timestamp("2026-01-05 08:30") + pd.Timedelta(days=number)
        pace = 1.3 if rng.random() < 0.15 else 0.9  # one list in seven is slow from start to finish
        clock = opens
        for _ in range(5):
            minutes = 40 * pace * rng.uniform(0.9, 1.1)
            rows.append((f"S{number}", opens, opens + 240 * MINUTE, clock, clock + minutes * MINUTE))
            clock += (minutes + 5) * MINUTE
    table = pd.DataFrame(rows, columns=["session_id", "session_start", "session_end", "case_start", "case_end"])
    result = ht.sessions(table, **NAMES, runs=500)
    check = next(c for c in result.checks if c.name == "lists overran about as often as their cases' usual times say")
    assert not check.passed and "too low" in check.detail


def test_durations_that_shift_overlapping_cases_and_few_sessions_each_fail_a_check():
    table = clockwork(sessions=60, cases=4)
    later = table["session_id"] >= "S030"
    table.loc[later, "case_end"] = table.loc[later, "case_start"] + 39 * MINUTE  # cases take longer in the second half
    failed = {c.name for c in ht.sessions(table, **NAMES, procedure="procedure", runs=200).checks if not c.passed}
    assert "what cases take has not shifted" in failed
    overlap = clockwork(sessions=60, cases=4)
    overlap.loc[1, "case_start"] = overlap.loc[0, "case_start"] + 5 * MINUTE
    failed = {c.name for c in ht.sessions(overlap, **NAMES, runs=200).checks if not c.passed}
    assert "no case starts before the one before it has ended" in failed
    failed = {c.name for c in ht.sessions(clockwork(sessions=12), **NAMES, runs=200).checks if not c.passed}
    assert failed == {"enough sessions to learn from"}
    astray = clockwork(sessions=60, cases=4)
    astray.loc[astray.index[-1], ["case_start", "case_end"]] += pd.Timedelta(days=3)
    assert "cases fall on their session's day" in {c.name for c in ht.sessions(astray, **NAMES, runs=200).checks if not c.passed}


def test_a_risk_that_cannot_be_reached_and_a_session_nothing_fits_are_said():
    result = ht.sessions(clockwork(sessions=60, cases=1, minutes=300), **NAMES, runs=200)  # every case is longer than the session
    failed = {c.name for c in result.checks if not c.passed}
    assert {"some mix of cases fits the session", "every procedure fits in a session", "the risk accepted can be reached"} <= failed
    # each case is booked on its own and overruns, so there is no buffer to recommend and none is given
    assert isinstance(result.headline["minutes to leave free for a 20% chance of overrun"], str)
    assert result.headline["least chance of overrun any way of booking gives"] == 1 and "cases per session booked that way" not in result.headline
    assert result.details["booking rule"]["cases per session"].eq(1).all()
    asked = ht.sessions(clockwork(sessions=60, cases=1, minutes=300), **NAMES, runs=200, needed=10)
    assert isinstance(asked.headline["sessions per week needed, booked to the rule"], str)
    assert asked.headline["sessions per week needed, booked as now"] == 10


# ---- inputs ---------------------------------------------------------------------------------------------------


def test_rare_procedures_share_durations_and_no_procedure_column_is_one_pool(made):
    rare = made.cases.copy()
    rare.loc[rare.index[:6], "procedure"] = "Rare thing"
    rare.loc[rare.index[6:9], "procedure"] = "Rarer thing"
    result = ht.sessions(rare, **FULL, runs=300)
    assert "other procedures" in set(result.details["durations"]["procedure"])
    assert any("Rare thing" in line and "Rarer thing" in line for line in result.assumptions)
    plain = ht.sessions(made.cases, **NAMES, runs=300)
    assert "procedure" not in plain.details["durations"].columns and len(plain.details["durations"]) == 1
    assert plain.details["booking guide"]["cases"].str.contains("× all").all()


def test_session_length_and_mixed_lengths(made):
    longer = ht.sessions(made.cases, **FULL, runs=300, session_length=480)
    usual = ht.sessions(made.cases, **FULL, runs=300)
    assert longer.headline["cases per session booked that way"] > 1.8 * usual.headline["cases per session booked that way"]
    mixed = made.cases.copy()
    some = mixed["session_id"].isin(mixed["session_id"].unique()[:20])
    mixed.loc[some, "session_end"] += pd.Timedelta(hours=4)
    result = ht.sessions(mixed, **FULL, runs=300)
    assert result.headline["session length planned for (minutes)"] == 240
    assert any("2 different lengths" in line for line in result.assumptions)


def test_what_cannot_be_answered_is_refused_by_name(made):
    cases = made.cases
    with pytest.raises(ColumnError, match="no rows"):
        ht.sessions(cases.iloc[:0], **NAMES)
    with pytest.raises(ColumnError, match="at least 10"):
        ht.sessions(clockwork(sessions=6), **NAMES)
    with pytest.raises(ColumnError, match="not after 'case_start'"):
        ht.sessions(cases.assign(case_end=cases["case_start"]), **NAMES)
    with pytest.raises(ColumnError, match="not after 'session_start'"):
        ht.sessions(cases.assign(session_end=cases["session_start"]), **NAMES)
    with pytest.raises(ColumnError, match="more than one planned start or end"):
        ht.sessions(cases.assign(session_id="one"), **NAMES)
    with pytest.raises(ColumnError, match="is missing on"):
        ht.sessions(cases.assign(case_end=cases["case_end"].where(cases.index > 3)), **NAMES)
    with pytest.raises(ColumnError, match="must hold minutes"):
        ht.sessions(cases.assign(planned_minutes="about an hour"), **FULL)
    with pytest.raises(ColumnError):
        ht.sessions(cases, **(NAMES | {"start": "began"}))
    with pytest.raises(ValueError, match="risk=0.2"):
        ht.sessions(cases, **NAMES, risk=20)
    with pytest.raises(ValueError, match="session_length must be a number above 0"):
        ht.sessions(cases, **NAMES, session_length=0)
    with pytest.raises(ValueError, match="needed must be a number of 0 or more"):
        ht.sessions(cases, **NAMES, needed=-1)
    with pytest.raises(ValueError, match="cannot simulate"):
        ht.sessions(cases, **NAMES, scenarios=[Scenario("more", treatments=1.1)])
    with pytest.raises(ValueError, match="cannot simulate"):
        ht.sessions(cases, **NAMES, scenarios=[Scenario("later", turnaround=0.8, starts="2026-01-01")])
    with pytest.raises(ValueError, match="names groups"):
        ht.sessions(cases, **NAMES, scenarios=[Scenario("some", turnaround=0.8, groups=["Cataract"])])
    waiting = ht.synthetic.make_waiting_list(seed=3, weeks=40, scale=0.1)
    with pytest.raises(ValueError, match="cannot simulate"):
        ht.waiting_list(waiting.pathways, start="joined", end="ended", treated=True, scenarios=[Scenario("quick", turnaround=0.8)], period_end=waiting.end)
    for bad in (-0.1, float("inf"), "fast", True):
        with pytest.raises(ValueError):
            Scenario("x", turnaround=bad)
    assert Scenario("z", stay=0.9).key() == 558659301  # a key from before these settings existed is what it was


# ---- the result, and the way in from a waiting list ---------------------------------------------------------------


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_it_draws_writes_to_excel_and_records_how_it_was_made(result, backend, tmp_path):
    pytest.importorskip(backend)
    pytest.importorskip("openpyxl")
    assert result.plot(backend=backend) is not None
    assert result.settings["tool"] == "sessions" and result.settings["column used as procedure"] == "procedure"
    with pd.ExcelFile(result.to_excel(tmp_path / "sessions.xlsx")) as book:
        assert {"Booking guide", "Booking rule", "Durations", "Replay"} <= set(book.sheet_names)
    assert "sessions per week needed, booked to the rule" in str(result)


def test_the_treatments_a_waiting_list_needs_go_straight_in(made):
    waiting = ht.synthetic.make_waiting_list(seed=3, weeks=60, scale=0.2)
    goal = round(0.85 * waiting.pathways["ended"].isna().sum())
    plan = ht.waiting_list(waiting.pathways, start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated",
                           target=goal, by=waiting.end + pd.Timedelta(weeks=26), runs=60, period_end=waiting.end)
    theatre = ht.sessions(made.cases, **FULL, runs=300, needed=plan.headline["treatments per week needed"])
    assert theatre.headline["treatments per week to deliver"] == plan.headline["treatments per week needed"]
    assert theatre.headline["sessions per week needed, booked to the rule"] > 0
