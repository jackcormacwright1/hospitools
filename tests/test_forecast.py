import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import hospitools as ht

WEEKDAY_COUNTS = [10, 8, 7, 7, 9, 4, 3]  # Monday to Sunday


def patterned_events(weeks=12, start="2026-01-05"):  # 5 January 2026 is a Monday
    days = pd.date_range(start, periods=7 * weeks, freq="D")
    rows = [day + pd.Timedelta(hours=9) for day in days for _ in range(WEEKDAY_COUNTS[day.day_of_week])]
    return pd.DataFrame({"arrived": rows})


@pytest.fixture(scope="module")
def two_years():
    hospital = ht.synthetic.make_hospital(seed=1, days=758)
    cut = hospital.start + pd.Timedelta(days=730)
    result = ht.forecast(hospital.ed_attendances, when="arrived", period_start=hospital.start, period_end=cut)
    return hospital, cut, result


def test_rows_are_counted_per_day():
    result = ht.forecast(patterned_events(), when="arrived", horizon=7)
    observed = result.to_frame().query("kind == 'observed'")
    assert len(observed) == 84
    assert observed["value"].iloc[:7].tolist() == WEEKDAY_COUNTS
    assert observed["time"].iloc[0] == pd.Timestamp("2026-01-05")


def test_a_perfectly_regular_pattern_is_forecast_exactly():
    result = ht.forecast(patterned_events(), when="arrived", horizon=14)
    ahead = result.to_frame().query("kind == 'forecast'")
    assert ahead["time"].iloc[0] == pd.Timestamp("2026-03-30")  # the day after the history ends
    assert ahead["value"].tolist() == pytest.approx(WEEKDAY_COUNTS * 2)
    assert (ahead["upper"] - ahead["lower"]).max() == pytest.approx(0, abs=1e-6)
    assert result.headline["typical miss (mean absolute error)"] == pytest.approx(0, abs=1e-6)
    assert result.ok


def test_days_with_no_rows_count_as_zero_inside_the_period():
    events = patterned_events()
    events = events[events["arrived"].dt.day_of_week != 6]  # nothing ever happens on a Sunday
    result = ht.forecast(events, when="arrived", horizon=7, period_end="2026-03-30")
    observed = result.to_frame().query("kind == 'observed'")
    assert len(observed) == 84
    assert observed["value"].iloc[6] == 0
    assert result.to_frame().query("kind == 'forecast'")["value"].iloc[6] == pytest.approx(0, abs=1e-6)


def test_value_column_is_added_up():
    days = pd.date_range("2026-01-05", periods=56, freq="D")
    table = pd.DataFrame({"date": days.repeat(2), "beds": 5.0})
    result = ht.forecast(table, when="date", value="beds", horizon=7)
    assert result.to_frame().query("kind == 'observed'")["value"].eq(10.0).all()
    assert result.to_frame().query("kind == 'forecast'")["value"].tolist() == pytest.approx([10.0] * 7)
    assert any("added up" in line for line in result.assumptions)


def test_weekly_uses_whole_weeks_only():
    events = patterned_events(weeks=20, start="2026-01-07")  # starts on a Wednesday
    result = ht.forecast(events, when="arrived", freq="W", horizon=4)
    observed = result.to_frame().query("kind == 'observed'")
    assert (observed["time"].dt.day_of_week == 0).all()
    assert observed["time"].iloc[0] == pd.Timestamp("2026-01-12")
    assert observed["value"].eq(sum(WEEKDAY_COUNTS)).all()
    ahead = result.to_frame().query("kind == 'forecast'")
    assert len(ahead) == 4
    assert ahead["value"].tolist() == pytest.approx([sum(WEEKDAY_COUNTS)] * 4)


def test_recovers_the_synthetic_hospital(two_years):
    hospital, cut, result = two_years
    assert result.ok
    assert result.headline["method"] == "regression"  # two years of data: weekday, season and trend are all visible
    # attendances are Poisson with mean 300, so no method can miss by much less than 0.8 * sqrt(300) = 13.8 on average
    assert result.headline["typical miss (mean absolute error)"] < 1.15 * 0.8 * np.sqrt(300)
    assert result.headline["90% interval coverage in backtest"] == pytest.approx(0.9, abs=0.07)
    backtest = result.details["backtest"]
    assert backtest["chosen"].sum() == 1
    assert set(backtest["method"]) == {"recent average", "smoothing", "regression"}


def test_forecast_matches_what_happened_next(two_years):
    hospital, cut, result = two_years
    ed = hospital.ed_attendances
    actual = ed[ed["arrived"] >= cut].groupby(ed["arrived"].dt.normalize()).size().to_numpy()
    ahead = result.to_frame().query("kind == 'forecast'")
    assert len(actual) == len(ahead) == 28
    assert np.abs(actual - ahead["value"]).mean() < 18
    inside = np.mean((actual >= ahead["lower"]) & (actual <= ahead["upper"]))
    assert inside >= 0.75


def test_forecast_recovers_the_weekday_pattern(two_years):
    hospital, cut, result = two_years
    ahead = result.to_frame().query("kind == 'forecast'")
    by_weekday = ahead.groupby(ahead["time"].dt.day_of_week)["value"].mean()
    truth = hospital.truth["ed_weekday_multiplier"]
    mean_multiplier = np.mean(list(truth.values()))
    assert by_weekday[0] / by_weekday.mean() == pytest.approx(truth["Mon"] / mean_multiplier, abs=0.02)
    assert by_weekday[5] / by_weekday.mean() == pytest.approx(truth["Sat"] / mean_multiplier, abs=0.02)


def test_short_history_is_used_but_flagged():
    result = ht.forecast(patterned_events(weeks=6), when="arrived", horizon=28)
    assert result.headline["method"] == "recent average"
    assert not result.ok
    failed = result.diagnostics().query("not passed")
    assert failed["check"].tolist() == ["enough history to test the methods"]
    assert len(result.to_frame().query("kind == 'forecast'")) == 28


def test_a_gap_in_the_data_is_flagged():
    events = patterned_events(weeks=16)
    gap = (events["arrived"] >= "2026-03-02") & (events["arrived"] < "2026-03-14")
    result = ht.forecast(events[~gap], when="arrived", horizon=7)
    failed = result.diagnostics().query("not passed")["check"].tolist()
    assert "no long gaps in the data" in failed


def test_counts_are_never_forecast_below_zero():
    rng = np.random.default_rng(0)
    days = pd.date_range("2026-01-05", periods=140, freq="D")
    table = pd.DataFrame({"date": days, "n": rng.poisson(0.4, size=140).astype(float)})
    ahead = ht.forecast(table, when="date", value="n", horizon=14).to_frame().query("kind == 'forecast'")
    assert (ahead[["value", "lower", "upper"]] >= 0).all().all()


def test_result_interface(two_years):
    _, _, result = two_years
    assert isinstance(result, ht.Result)
    assert list(result.to_frame().columns) == ["time", "kind", "value", "lower", "upper"]
    assert "forecast" in repr(result)
    ax = result.plot()
    assert len(ax.lines) == 2


def test_errors():
    events = patterned_events()
    with pytest.raises(ValueError, match="freq"):
        ht.forecast(events, when="arrived", freq="M")
    with pytest.raises(ValueError, match="under_cost"):
        ht.forecast(events, when="arrived", under_cost=0)
    with pytest.raises(ValueError, match="needs a value column"):
        ht.forecast(events, when="arrived", how="mean")
    with pytest.raises(ValueError, match="unknown method"):
        ht.forecast(events, when="arrived", methods=["arima"])
    with pytest.raises(ValueError, match="holidays"):
        ht.forecast(events, when="arrived", holidays="narnia")
    with pytest.raises(ValueError, match="horizon"):
        ht.forecast(events, when="arrived", horizon=0)
    with pytest.raises(ValueError, match="level"):
        ht.forecast(events, when="arrived", level=1.5)
    with pytest.raises(ht.ColumnError, match="at least 28 days"):
        ht.forecast(patterned_events(weeks=2), when="arrived")
    with pytest.raises(ht.ColumnError, match="looked for column 'date'"):
        ht.forecast(events, when="date")
    with pytest.raises(ht.ColumnError, match="not numbers"):
        ht.forecast(events.assign(n="lots"), when="arrived", value="n")
    with pytest.raises(ht.ColumnError, match="period_end"):
        ht.forecast(events, when="arrived", period_start="2026-03-01", period_end="2026-02-01")


# ---- any series, not only counts ---------------------------------------------------------------


def test_a_level_is_averaged_not_added_up():
    days = pd.date_range("2026-01-05", periods=56, freq="D")
    table = pd.DataFrame({"at": days.repeat(2) + pd.Timedelta(hours=8), "beds": np.tile([500.0, 520.0], 56)})
    table = table[table["at"].dt.normalize() != "2026-01-20"]  # one day with no readings
    result = ht.forecast(table, when="at", value="beds", how="mean", horizon=7, name="beds occupied")
    observed = result.to_frame().query("kind == 'observed'")
    assert observed["value"].eq(510.0).all()  # the empty day is filled in, not counted as zero
    assert result.to_frame().query("kind == 'forecast'")["value"].tolist() == pytest.approx([510.0] * 7)
    assert "forecast total" not in result.headline  # a total of a level means nothing
    assert result.headline["series"] == "beds occupied (day by day)"
    assert any("1 days had no rows" in line for line in result.assumptions)


def test_last_takes_the_latest_reading():
    days = pd.date_range("2026-01-05", periods=56, freq="D")
    table = pd.DataFrame({"at": days.repeat(2) + pd.to_timedelta(np.tile([8, 20], 56), unit="h"), "list": np.tile([90.0, 100.0], 56)})
    observed = ht.forecast(table, when="at", value="list", how="last", horizon=7).to_frame().query("kind == 'observed'")
    assert observed["value"].eq(100.0).all()


def test_hourly_pattern_is_forecast_exactly():
    hours = pd.date_range("2026-01-05", periods=24 * 7 * 10, freq="h")
    per_hour = 2 + hours.hour % 5 + (hours.day_of_week == 0) * 3
    table = pd.DataFrame({"hour": hours, "arrivals": per_hour.astype(float)})
    result = ht.forecast(table, when="hour", value="arrivals", freq="h")
    ahead = result.to_frame().query("kind == 'forecast'")
    assert len(ahead) == 168
    assert ahead["time"].iloc[0] == pd.Timestamp("2026-03-16 00:00")
    assert ahead["value"].tolist() == pytest.approx(per_hour[:168].tolist(), abs=1e-6)
    assert "forecast mean per hour" in result.headline


def test_hourly_leaves_out_the_unfinished_hour():
    events = patterned_events(weeks=6)
    events = pd.concat([events, pd.DataFrame({"arrived": [pd.Timestamp("2026-02-16 00:20")]})])
    observed = ht.forecast(events, when="arrived", freq="h").to_frame().query("kind == 'observed'")
    assert observed["time"].iloc[-1] == pd.Timestamp("2026-02-15 23:00")


def test_an_unfinished_last_day_is_flagged():
    hospital = ht.synthetic.make_hospital(seed=2, days=120)
    ed = hospital.ed_attendances
    part = ed[ed["arrived"] < hospital.start + pd.Timedelta(days=100, hours=13)]
    failed = ht.forecast(part, when="arrived", horizon=14).diagnostics().query("not passed")
    assert failed["check"].tolist() == ["the last day is complete"]
    assert "period_end='2025-07-10'" in failed["detail"].iloc[0]
    whole = ed[ed["arrived"] < hospital.start + pd.Timedelta(days=100)]
    assert ht.forecast(whole, when="arrived", horizon=14).ok


# ---- holidays ---------------------------------------------------------------------------------


def test_bank_holiday_calendar():
    days = ht.calendars.bank_holidays(2026, 2028)
    got = {year: part.dt.strftime("%d %b").tolist() for year, part in days["date"].groupby(days["date"].dt.year)}
    assert got[2026] == ["01 Jan", "03 Apr", "06 Apr", "04 May", "25 May", "31 Aug", "25 Dec", "28 Dec"]
    assert got[2027] == ["01 Jan", "26 Mar", "29 Mar", "03 May", "31 May", "30 Aug", "27 Dec", "28 Dec"]
    assert got[2028] == ["03 Jan", "14 Apr", "17 Apr", "01 May", "29 May", "28 Aug", "25 Dec", "26 Dec"]
    one_offs = set(ht.calendars.bank_holidays(2020, 2023)["date"].dt.strftime("%Y-%m-%d"))
    assert {"2020-05-08", "2022-06-02", "2022-06-03", "2022-09-19", "2023-05-08"} <= one_offs
    assert "2020-05-04" not in one_offs and "2022-05-30" not in one_offs
    groups = ht.calendars.holiday_groups(2026, 2027)
    assert pd.Timestamp("2027-12-25") in groups["Christmas Day"]  # a Saturday: still Christmas in A&E
    assert len(groups["bank holiday"].intersection(groups["Christmas Day"])) == 0


def test_a_holiday_effect_is_learned_and_applied():
    events = patterned_events(weeks=16)  # 5 January to 26 April 2026
    past = pd.to_datetime(["2026-01-28", "2026-02-19", "2026-03-10", "2026-04-03"])
    coming = pd.Timestamp("2026-04-29")  # a Wednesday, usually 7
    on_holiday = events[events["arrived"].dt.normalize().isin(past)]
    halved = events.drop(on_holiday.groupby(on_holiday["arrived"].dt.normalize()).head(4).index)  # 8 becomes 4, 7 becomes 3...
    result = ht.forecast(halved, when="arrived", horizon=7, holidays=[*past, coming], methods=["recent average"])
    effects = result.details["holidays"]
    assert effects["days in history"].tolist() == [4] and effects["days in forecast"].tolist() == [1]
    assert effects["effect"].iloc[0] == pytest.approx(-48.0, abs=8)
    ahead = result.to_frame().query("kind == 'forecast'").set_index("time")["value"]
    assert ahead[coming] == pytest.approx(7 * (1 + effects["effect"].iloc[0] / 100), abs=0.01)
    assert ahead["2026-04-28"] == pytest.approx(8)  # the days around it are untouched
    assert "holidays" not in ht.forecast(halved, when="arrived", horizon=7).details


def test_recovers_the_bank_holiday_effect_in_the_synthetic_hospital():
    hospital = ht.synthetic.make_hospital(seed=4, days=1461)
    result = ht.forecast(hospital.ed_attendances, when="arrived", holidays="england", period_start=hospital.start, period_end=hospital.end)
    effects = result.details["holidays"].set_index("holiday")["effect"]
    assert effects["bank holiday"] == pytest.approx(100 * (hospital.truth["ed_bank_holiday_multiplier"] - 1), abs=3)
    assert effects["Christmas Day"] == pytest.approx(100 * (hospital.truth["ed_christmas_day_multiplier"] - 1), abs=6)
    elective = hospital.spells[hospital.spells["admission_method"] == "elective"]
    assert not elective["admitted"].dt.normalize().isin(ht.calendars.bank_holidays(2025, 2029)["date"]).any()


# ---- which method wins, and what to plan to -----------------------------------------------------


def test_under_cost_adds_a_figure_to_plan_to(two_years):
    hospital, cut, plain = two_years
    ed = hospital.ed_attendances
    result = ht.forecast(ed, when="arrived", period_start=hospital.start, period_end=cut, under_cost=3)
    ahead = result.to_frame().query("kind == 'forecast'")
    assert "plan" not in plain.to_frame().columns
    assert (ahead["plan"] > ahead["value"]).all() and (ahead["plan"] < ahead["upper"]).all()
    assert result.headline["plan-to total"] > result.headline["forecast total"]
    backtest = result.details["backtest"]
    assert backtest.loc[backtest["chosen"], "cost when planning"].iloc[0] == backtest["cost when planning"].min()
    actual = ed[ed["arrived"] >= cut].groupby(ed["arrived"].dt.normalize()).size().to_numpy()
    assert np.mean(actual > ahead["plan"]) < 0.5  # falling short should now be the rarer outcome
    cautious = ht.forecast(ed, when="arrived", period_start=hospital.start, period_end=cut, under_cost=1 / 3)
    below = cautious.to_frame().query("kind == 'forecast'")
    assert (below["plan"] < below["value"]).all()


def test_under_cost_can_change_the_winner():
    errors = {"steady": np.tile([4.0, -4.0], (4, 8)), "runs low": np.full((4, 16), 3.0)}
    # "runs low" has the smaller average miss, but all of it is shortfall
    from hospitools.forecast import _cost

    assert np.abs(errors["runs low"]).mean() < np.abs(errors["steady"]).mean()
    assert _cost(errors["runs low"], 3) > _cost(errors["steady"], 3)


def test_intervals_widen_only_when_the_misses_do(two_years):
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=900, freq="D")
    walk = pd.DataFrame({"day": days, "list": 500 + np.cumsum(rng.normal(0, 5, size=900))})
    ahead = ht.forecast(walk, when="day", value="list", how="last", methods="recent average").to_frame().query("kind == 'forecast'")
    width = (ahead["upper"] - ahead["lower"]).to_numpy()
    assert width[-1] > 1.3 * width[0]
    steady = two_years[2].to_frame().query("kind == 'forecast'")
    assert (steady["upper"] - steady["lower"]).round(6).nunique() == 1


def test_methods_can_be_named(two_years, monkeypatch):
    hospital, cut, _ = two_years
    one = ht.forecast(hospital.ed_attendances, when="arrived", period_end=cut, methods="smoothing")
    assert one.headline["method"] == "smoothing"
    assert one.details["backtest"]["method"].tolist() == ["smoothing"]
    import sys

    monkeypatch.setattr(sys.modules["hospitools.forecast"], "_installed", lambda name: False)
    with pytest.raises(ImportError, match=r"pip install 'hospitools\[prophet\]'"):
        ht.forecast(hospital.ed_attendances, when="arrived", methods=["prophet"])
    quiet = ht.forecast(patterned_events(), when="arrived", horizon=7, methods="all")
    assert quiet.details["backtest"]["method"].tolist() == ["recent average", "smoothing", "regression"]


def test_boosting(two_years):
    pytest.importorskip("sklearn")
    hospital, cut, _ = two_years
    result = ht.forecast(hospital.ed_attendances, when="arrived", period_start=hospital.start, period_end=cut, methods=["regression", "boosting"], holidays="england")
    backtest = result.details["backtest"].set_index("method")
    assert backtest.loc["boosting", "mean absolute error"] < 1.25 * 0.8 * np.sqrt(300)
    again = ht.forecast(hospital.ed_attendances, when="arrived", period_start=hospital.start, period_end=cut, methods="boosting")
    assert again.to_frame().equals(
        ht.forecast(hospital.ed_attendances, when="arrived", period_start=hospital.start, period_end=cut, methods="boosting").to_frame()
    )


def test_prophet(two_years):
    pytest.importorskip("prophet")
    hospital, cut, _ = two_years
    result = ht.forecast(hospital.ed_attendances, when="arrived", period_start=hospital.start, period_end=cut, methods="prophet", holidays="england")
    assert result.headline["method"] == "prophet"
    assert result.headline["typical miss (mean absolute error)"] < 1.25 * 0.8 * np.sqrt(300)
    assert result.ok


# ---- charts -----------------------------------------------------------------------------------


def test_chart_labels_can_be_replaced(two_years):
    hospital, cut, _ = two_years
    result = ht.forecast(hospital.ed_attendances, when="arrived", period_end=cut, name="ED attendances", under_cost=2)
    ax = result.plot()
    assert ax.get_ylabel() == "ED attendances per day"
    assert ax.get_title() == "Forecast of ED attendances per day (regression)"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["observed", "prediction interval", "forecast", "plan to"]
    ax = result.plot(title="A&E next month", xlabel="date", ylabel="patients", labels={"observed": "so far", "plan to": "staff for"})
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("A&E next month", "date", "patients")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["so far", "prediction interval", "forecast", "staff for"]
    with pytest.raises(ValueError, match="no legend entry"):
        result.plot(labels={"actuals": "so far"})


def test_a_simpler_method_is_preferred_when_the_best_is_within_noise(two_years, monkeypatch):
    import sys

    module = sys.modules["hospitools.forecast"]
    hospital, cut, plain = two_years
    assert plain.headline["method"] == "regression"  # a clear winner is still chosen
    regression = module._METHODS["regression"]
    # a stand-in for a simpler method that is very nearly as good as the regression
    monkeypatch.setitem(module._METHODS, "smoothing", lambda y, dates, future, ctx: regression(y, dates, future, ctx) + 2.0)
    result = ht.forecast(hospital.ed_attendances, when="arrived", period_start=hospital.start, period_end=cut, methods=["smoothing", "regression"])
    backtest = result.details["backtest"].set_index("method")
    assert backtest.loc["regression", "mean absolute error"] < backtest.loc["smoothing", "mean absolute error"]
    assert result.headline["method"] == "smoothing" and bool(backtest.loc["smoothing", "chosen"])
    assert any("within noise" in line for line in result.assumptions)


# ---- drivers: outside numbers with future values supplied -------------------------------------


@pytest.fixture(scope="module")
def driven():
    """500 days of a count that falls 1.5 for each degree and rises 4 for each member of staff."""
    rng = np.random.default_rng(3)
    days = pd.date_range("2025-01-01", periods=500, freq="D")
    temperature = 10 + 8 * np.cos(2 * np.pi * (np.asarray(days.day_of_year) - 200) / 365.25) + rng.normal(0, 3, 500)
    staff = rng.integers(4, 8, 500).astype(float)
    mean = 100 * np.where(np.asarray(days.day_of_week) >= 5, 0.85, 1.0) - 1.5 * (temperature - 10) + 4 * (staff - 5.5)
    history = pd.DataFrame({"day": days[:472], "n": rng.poisson(mean)[:472]})
    return history, pd.DataFrame({"day": days, "temperature": temperature, "staff": staff})


def test_driver_effects_are_recovered(driven):
    history, drivers = driven
    result = ht.forecast(history, "day", "n", horizon=28, drivers=drivers)
    effects = result.details["drivers"].set_index("driver")
    assert effects.loc["temperature", "effect per unit"] == pytest.approx(-1.5, abs=0.3)
    assert effects.loc["staff", "effect per unit"] == pytest.approx(4, abs=1)
    assert effects["typical miss with the drivers"].iloc[0] < effects["typical miss without them"].iloc[0]
    passed = {c.name: c.passed for c in result.checks}
    assert passed["the drivers improve the forecast"] is True and passed["the drivers can be told apart"] is True
    used = result.details["driver values used"]
    assert len(used) == 28 and used["staff"].tolist() == drivers["staff"].iloc[472:].tolist()
    assert result.settings["drivers"] == "temperature, staff"


def test_changing_a_future_driver_changes_the_forecast_by_its_effect(driven):
    history, drivers = driven
    base = ht.forecast(history, "day", "n", horizon=28, drivers=drivers, methods=["regression"])
    more = drivers.copy()
    more.loc[472:, "staff"] += 1
    changed = ht.forecast(history, "day", "n", horizon=28, drivers=more, methods=["regression"])
    effect = base.details["drivers"].set_index("driver").loc["staff", "effect per unit"]
    ahead = lambda r: r.to_frame().query("kind == 'forecast'")["value"].to_numpy()  # noqa: E731
    assert ahead(changed) - ahead(base) == pytest.approx(effect)
    # the history is untouched, and the result warns that this is what goes with staffing, not what it causes
    assert any("rostered when more patients are expected" in line for line in changed.assumptions)
    assert any("uncertainty is not in the interval" in line for line in changed.assumptions)


def test_every_method_can_use_drivers(driven):
    history, drivers = driven
    for method in ("recent average", "smoothing", "regression"):
        with_them = ht.forecast(history, "day", "n", horizon=28, drivers=drivers, methods=[method])
        without = ht.forecast(history, "day", "n", horizon=28, methods=[method])
        assert with_them.headline["typical miss (mean absolute error)"] < without.headline["typical miss (mean absolute error)"]


def test_a_driver_that_is_noise_fails_its_check(driven):
    history, drivers = driven
    noise = drivers[["day"]].assign(noise=np.random.default_rng(9).normal(size=len(drivers)))
    result = ht.forecast(history, "day", "n", horizon=28, drivers=noise)
    check = {c.name: c for c in result.checks}["the drivers improve the forecast"]
    assert check.passed is False and "Leave them out" in check.detail


def test_future_values_beyond_the_history_and_drivers_too_alike_are_flagged(driven):
    history, drivers = driven
    hot = drivers.copy()
    hot.loc[480:, "temperature"] = 45.0
    result = ht.forecast(history, "day", "n", horizon=28, drivers=hot)
    check = {c.name: c for c in result.checks}["future driver values are within what the history has seen"]
    assert check.passed is False and "temperature" in check.detail
    twins = drivers.assign(fahrenheit=drivers["temperature"] * 1.8 + 32)
    alike = {c.name: c for c in ht.forecast(history, "day", "n", horizon=28, drivers=twins).checks}["the drivers can be told apart"]
    assert alike.passed is False and "Keep one" in alike.detail


def test_drivers_at_a_finer_grain_are_averaged_and_their_date_column_can_be_named(driven):
    history, drivers = driven
    daily = ht.forecast(history, "day", "n", horizon=28, drivers=drivers[["day", "temperature"]], methods=["regression"])
    twice = pd.concat([drivers[["day", "temperature"]].assign(day=drivers["day"] + pd.Timedelta(hours=h), temperature=drivers["temperature"] + d)
                       for h, d in ((3, -2.0), (15, 2.0))]).rename(columns={"day": "measured"})
    finer = ht.forecast(history, "day", "n", horizon=28, drivers=twice, drivers_when="measured", methods=["regression"])
    pd.testing.assert_frame_equal(finer.to_frame(), daily.to_frame())


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.iloc[:480], "no value for 20 days.*in the forecast"),
        (lambda d: d.drop(index=range(100, 103)), "no value for 3 days.*in the history"),
        (lambda d: d.assign(staff=5.0), "same value throughout the history"),
        (lambda d: d.rename(columns={"day": "date"}), "Say which column holds its dates"),
        (lambda d: d.assign(temperature="warm"), "not numbers"),
        (lambda d: d[["day"]], "nothing else"),
        (lambda d: d.to_dict("list"), "must be a table"),
    ],
)
def test_drivers_that_cannot_be_used_are_refused_by_name(driven, change, message):
    history, drivers = driven
    with pytest.raises(ht.ColumnError, match=message):
        ht.forecast(history, "day", "n", horizon=28, drivers=change(drivers))


def test_forecasts_without_drivers_are_untouched(driven):
    history, _ = driven
    result = ht.forecast(history, "day", "n", horizon=28)
    assert "drivers" not in result.details and result.settings["drivers"] is None
    assert not [c for c in result.checks if "driver" in c.name]
    with pytest.raises(ValueError, match="no drivers table was given"):
        ht.forecast(history, "day", "n", horizon=28, drivers_when="day")


# ---- a range for the total, known changes, and groups -----------------------------------------


def daily(level, seed=5, weekend=0.8):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=len(level), freq="D")
    return days, rng.poisson(np.asarray(level) * np.where(np.asarray(days.day_of_week) >= 5, weekend, 1.0))


def test_the_total_has_a_range_narrower_than_the_steps_added_up():
    days, y = daily(np.full(430, 100.0))
    result = ht.forecast(pd.DataFrame({"day": days[:402], "n": y[:402]}), "day", "n", horizon=28, level=0.9)
    total = result.details["total"].iloc[0]
    ahead = result.to_frame().query("kind == 'forecast'")
    assert total["low"] < result.headline["forecast total"] < total["high"]
    assert total["high"] - total["low"] < 0.6 * (ahead["upper"].sum() - ahead["lower"].sum())
    assert total["low"] <= y[402:].sum() <= total["high"]
    assert result.headline["forecast total range"] == f"{total['low']:,.0f} to {total['high']:,.0f}"
    assert any("Misses on single steps partly cancel" in line for line in result.assumptions)


def test_the_range_for_a_total_holds_the_truth_about_as_often_as_it_says():
    held = []
    for seed in range(30):
        rng = np.random.default_rng(100 + seed)
        days, y = daily(100 * rng.gamma(200, 1 / 200, 400), seed=seed)
        total = ht.forecast(pd.DataFrame({"day": days[:372], "n": y[:372]}), "day", "n", horizon=28, level=0.9).details["total"].iloc[0]
        held.append(total["low"] <= y[372:].sum() <= total["high"])
    assert 0.75 <= np.mean(held) <= 1.0


def test_no_range_for_a_total_without_enough_backtests_or_for_a_level():
    days, y = daily(np.full(120, 100.0))
    short = ht.forecast(pd.DataFrame({"day": days[:60], "n": y[:60]}), "day", "n", horizon=28)
    assert "forecast total" in short.headline and "forecast total range" not in short.headline and "total" not in short.details
    level = ht.forecast(pd.DataFrame({"day": days, "n": y.astype(float)}), "day", "n", how="mean", horizon=14)
    assert "forecast total" not in level.headline


def test_a_known_step_is_learned_and_the_old_level_stops_pulling():
    days, y = daily(np.where(np.arange(430) >= 370, 130.0, 100.0))  # a step 32 days before the history ends
    history = pd.DataFrame({"day": days[:402], "n": y[:402]})
    told = ht.forecast(history, "day", "n", horizon=28, changes=[days[370]], methods=["regression"])
    untold = ht.forecast(history, "day", "n", horizon=28, methods=["regression"])
    truth = y[402:].sum()
    assert abs(told.headline["forecast total"] - truth) < 0.4 * abs(untold.headline["forecast total"] - truth)
    learned = told.details["changes"].iloc[0]
    assert learned["driver"] == "change on 2026-01-06" and learned["effect per unit"] == pytest.approx(30 * 0.943, abs=6)
    assert any("stepped on 2026-01-06" in line for line in told.assumptions)
    assert not [c for c in told.checks if "driver" in c.name] and "drivers" not in told.details
    assert told.settings["changes"] == "2026-01-06" and told.settings["drivers"] is None


def test_a_change_of_your_own_is_applied_as_stated():
    days, y = daily(np.full(430, 100.0))
    history = pd.DataFrame({"day": days[:402], "n": y[:402]})
    plain = ht.forecast(history, "day", "n", horizon=28, methods=["recent average"])
    stated = ht.forecast(history, "day", "n", horizon=28, methods=["recent average"], changes={days[416]: -30})
    ahead = lambda r: r.to_frame().query("kind == 'forecast'")["value"].to_numpy()  # noqa: E731
    assert ahead(stated)[:14] == pytest.approx(ahead(plain)[:14]) and ahead(stated)[14:] == pytest.approx(ahead(plain)[14:] - 30)
    assert any("-30 per day from 2026-02-21" in line and "only if you are" in line for line in stated.assumptions)
    # a stated change in the past is taken out of the history it covers, so the forecast carries it once, not twice
    days2, y2 = daily(np.where(np.arange(430) >= 300, 140.0, 100.0))
    past = ht.forecast(pd.DataFrame({"day": days2[:402], "n": y2[:402]}), "day", "n", horizon=28, methods=["regression"], changes={days2[300]: 40 * 0.943})
    assert past.headline["forecast mean per day"] == pytest.approx(140 * 0.943, rel=0.05)


@pytest.mark.parametrize(
    "changes, message",
    [
        (["2026-02-20"], "after the history ends.*State it yourself"),
        (["2025-01-05"], "fewer than 14 days of history on one side"),
        ({"2031-01-01": 5}, "would change nothing"),
        ({"2026-02-20": "lots"}, "must be a number"),
        (["soon"], "must be a date"),
    ],
)
def test_changes_that_cannot_be_used_are_refused_by_name(changes, message):
    days, y = daily(np.full(402, 100.0))
    with pytest.raises(ValueError, match=message):
        ht.forecast(pd.DataFrame({"day": days, "n": y}), "day", "n", horizon=28, changes=changes)


def test_each_group_is_forecast_on_its_own_alongside_the_whole():
    hospital = ht.synthetic.make_hospital(seed=1, days=300, scale=0.3)
    kwargs = dict(when="admitted", horizon=14, period_start=hospital.start, period_end=hospital.end)
    whole = ht.forecast(hospital.spells, **kwargs)
    result = ht.forecast(hospital.spells, group="ward_group", **kwargs)
    table = result.to_frame()
    assert list(dict.fromkeys(table["group"])) == ["Elderly care", "Medical", "Surgical", "all"]
    pd.testing.assert_frame_equal(table[table["group"] == "all"].drop(columns="group").reset_index(drop=True), whole.to_frame())
    alone = ht.forecast(hospital.spells[hospital.spells["ward_group"] == "Medical"], **kwargs)
    pd.testing.assert_frame_equal(table[table["group"] == "Medical"].drop(columns="group").reset_index(drop=True), alone.to_frame())
    by_group = result.details["by group"].set_index("group")
    assert by_group.loc["Medical", "forecast total"] == alone.headline["forecast total"]
    assert result.headline["groups"] == 3 and result.headline["forecast total"] == whole.headline["forecast total"]
    assert result.headline["sum of the groups' forecast totals"] == pytest.approx(by_group["forecast total"].sum())
    passed = {c.name: c.passed for c in result.checks}
    assert passed["the groups add up to about the whole"] is True and passed["every group could be forecast and passed its own checks"] is True
    assert any("not the groups added up" in line for line in result.assumptions)
    pytest.importorskip("matplotlib")
    result.plot()


def test_a_group_that_cannot_be_forecast_is_named_and_the_rest_still_are():
    hospital = ht.synthetic.make_hospital(seed=1, days=300, scale=0.3)
    stays = hospital.spells.copy()
    stays["ward"] = stays["ward_group"].astype(object)
    stays.loc[stays.index[:3], "ward"] = None
    result = ht.forecast(stays, when="admitted", value="age", how="mean", horizon=14, group="ward",
                         period_start=hospital.start, period_end=hospital.end)
    by_group = result.details["by group"].set_index("group")
    assert by_group.loc["(missing)", "method"] == "not forecast" and "nothing to forecast" in by_group.loc["(missing)", "why"]
    failed = {c.name: c for c in result.checks if not c.passed}
    assert "not forecast: (missing)" in failed["every group could be forecast and passed its own checks"].detail
    assert "every row has a group" in failed and set(result.to_frame()["group"]) == {"Elderly care", "Medical", "Surgical", "all"}
    with pytest.raises(ht.ColumnError, match="no column called 'nowhere'"):
        ht.forecast(stays, when="admitted", horizon=14, group="nowhere")
