"""The reviewer's four cases against 0.5.1, as given, and a few more beside them (0.5.2).

Four independent regression cases for hospitools 0.5.1.

Run with python -m pytest -q test_hospitools_051.py
Synthetic inputs only. Each test expresses desired behaviour and fails on 0.5.1.
"""
import numpy as np
import pandas as pd
import pytest

import hospitools as ht


def test_adjustment_cannot_silently_collapse_to_one_band():
    # Within every count of prior visits the sites have identical stays.
    # 85% of patients have zero prior visits, so all four internal quintiles are zero.
    def site(label, per_count):
        prior = np.r_[np.zeros(1000 - 10 * per_count, dtype=int),
                      np.repeat(np.arange(1, 11), per_count)]
        return pd.DataFrame({"site": label, "prior_visits": prior,
                             "days": np.where(prior > 0, 5.0, 1.0)})

    t = pd.concat([site("A", 5), site("B", 25)], ignore_index=True)
    means = t.groupby(["prior_visits", "site"]).days.mean().unstack()
    assert means.A.equals(means.B)
    try:
        r = ht.compare(t, outcome="days", group="site", reference="A", adjust="prior_visits")
    except (ValueError, ht.ColumnError) as exc:
        assert any(w in str(exc).lower() for w in ("band", "prior_visits", "adjust"))
        return
    adjusted = r.to_frame().query("measure == 'mean (adjusted)'").iloc[0]
    # An explicit failed diagnostic is acceptable if meaningful bands cannot be formed.
    assert not r.ok or adjusted["difference"] == pytest.approx(0), (
        adjusted.to_dict(), r.details.get("adjustment bands")
    )


def test_extra_demand_scenario_does_not_select_the_baseline_refits():
    d = ht.synthetic.make_ed(seed=2, days=28, scale=0.5)
    extra = ht.Scenario("extra clinician", staff=1)
    growth = ht.Scenario("growth", admissions=1.17)

    def run(changes):
        return ht.ed(d.attendances, staff=d.staff, minutes=36, weeks=8,
                     refits=20, seed=0, scenarios=changes)

    one = run([extra])
    two = run([extra, growth])
    key = "mean wait for a clinician, range"
    assert one.headline["mean wait for a clinician (minutes)"] == two.headline["mean wait for a clinician (minutes)"]
    assert one.headline[key] == two.headline[key], (one.headline[key], two.headline[key])
    cols = ["change in mean wait (minutes) low", "change in mean wait (minutes) high"]
    for result in (one, two):
        assert result.details["compared"].set_index("scenario").loc[extra.name, cols].notna().all()
    pd.testing.assert_series_equal(
        one.details["compared"].set_index("scenario").loc[extra.name, cols],
        two.details["compared"].set_index("scenario").loc[extra.name, cols],
    )


def test_no_completed_visits_for_a_stream_without_first_contact_data():
    # One stream has no usable departure timestamps. Its residual duration is unknown.
    d = ht.synthetic.make_ed(seed=1, days=28, scale=0.5)
    t = d.attendances.drop(columns="seen").copy()
    t["service"] = np.where(t.attendance_id % 40 == 0, "pilot", "usual")
    t.loc[t.service == "pilot", "departed"] = pd.NaT
    try:
        r = ht.ed(t, staff=d.staff, group="service", minutes=36, weeks=8, refits=0)
    except (ValueError, ht.ColumnError) as exc:
        assert any(w in str(exc).lower() for w in ("pilot", "depart", "finished", "stream", "group"))
        return
    assert not r.ok, r.details["by group"].to_string(index=False)


def test_weekly_bootstrap_can_omit_the_only_remaining_stream():
    # The pilot operates only in week 1. A whole-week resample may miss week 1.
    d = ht.synthetic.make_ed(seed=1, days=28, scale=0.5)
    t = d.attendances.copy()
    t["service"] = np.where(t.arrived < d.start + pd.Timedelta(days=7), "pilot", "usual")
    changes = [ht.Scenario("pilot only", admissions=0, groups="usual")]
    opts = dict(staff=d.staff, group="service", minutes=36, weeks=8, seed=0, scenarios=changes)
    main = ht.ed(t, refits=0, **opts)
    daily = main.details["compared"].set_index("scenario").at["pilot only", "attendances per day"]
    assert daily > 0
    try:
        repeated = ht.ed(t, refits=20, **opts)
    except (ValueError, ht.ColumnError) as exc:
        assert any(w in str(exc).lower() for w in ("refit", "arrival", "patient", "pilot", "week"))
        return
    # Unusable refits should not affect the point estimate.
    compared = repeated.details["compared"].set_index("scenario")
    assert compared.at["pilot only", "attendances per day"] == pytest.approx(daily)


# ---- beside the reviewer's cases ---------------------------------------------------------------------


def test_a_value_that_fills_a_band_gets_one_to_itself_and_ordinary_numbers_are_cut_as_before():
    from hospitools.compare import _bands

    rng = np.random.default_rng(1)
    zeros = pd.Series(np.r_[np.zeros(850), rng.integers(1, 30, 150)])
    labels, described = _bands(zeros)
    assert labels[zeros == 0].unique().tolist() == ["0"] and labels.nunique() == 5 and described.startswith("0, ")
    two_heavy = pd.Series(np.r_[np.zeros(400), np.ones(300), rng.integers(2, 40, 300)])
    labels, described = _bands(two_heavy)
    assert described.startswith("0, 1, ") and labels.nunique() == 5  # two values of their own, three bands for the rest
    ages = pd.Series(rng.integers(18, 95, 1000))
    labels, described = _bands(ages)
    assert labels.tolist() == pd.qcut(ages, 5).astype(str).tolist()  # nothing changes where no value fills a band


def test_many_zeros_are_adjusted_for_and_the_bands_are_shown():
    def site(label, per_count):
        prior = np.r_[np.zeros(1000 - 10 * per_count, dtype=int), np.repeat(np.arange(1, 11), per_count)]
        return pd.DataFrame({"site": label, "prior_visits": prior, "days": np.where(prior > 0, 5.0, 1.0)})

    t = pd.concat([site("A", 5), site("B", 25)], ignore_index=True)
    made = ht.compare(t, outcome="days", group="site", reference="A", adjust="prior_visits")
    frame = made.to_frame().set_index("measure")
    assert frame.loc["mean (adjusted)", "difference"] == pytest.approx(0) and frame.loc["mean", "difference"] == pytest.approx(0.8)
    assert made.details["adjustment bands"]["bands"].item().startswith("0, ")
    assert {c.name: c.passed for c in made.checks}["each number adjusted for is split into bands"] is True


def test_each_scenario_keeps_its_own_count_of_copies_and_a_swamped_one_fails_a_check():
    d = ht.synthetic.make_ed(seed=2, days=28, scale=0.5)
    made = ht.ed(d.attendances, staff=d.staff, minutes=36, weeks=8, refits=20, seed=0,
                 scenarios=[ht.Scenario("extra clinician", staff=1), ht.Scenario("growth", admissions=1.17)])
    compared = made.details["compared"].set_index("scenario")
    assert compared.loc["extra clinician", "refits its range comes from"] == made.settings["refits_usable"] == 20
    swamped = compared.loc["growth", "refits where the queue never settles"]
    assert swamped > 0 and compared.loc["growth", "refits its range comes from"] == 20 - swamped
    check = {c.name: c for c in made.checks}["the range for 'growth' covers every reshuffled copy"]
    assert check.passed is False and f"{int(swamped)} of 20 copies" in check.detail
    assert "the range for 'extra clinician' covers every reshuffled copy" not in {c.name for c in made.checks}
