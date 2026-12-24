"""The reviewer's two cases against 0.4.3, as given, which reached us after 0.5.0, and a few more beside them (0.5.1).

Proposed regression tests for hospitools 0.4.3. All examples are synthetic.

Run with python -m pytest -q test_hospitools_043.py
Both tests specify desired behaviour and are expected to fail on 0.4.3.
"""
import numpy as np
import pandas as pd
import pytest

import hospitools as ht


def test_age_adjustment_is_stable_when_an_unrelated_site_joins():
    """A paired estimate should use fixed bands or learn them on the pair.

    If population-wide quintiles are intentional, record their cut points
    and make the reference population explicit in the output instead.
    """
    ages = np.arange(20, 80)

    def site(name, frequencies):
        age = np.repeat(ages, frequencies)
        # At every single age B averages 0.6 days longer than A.
        days = 1.0 + 10.0 * (age >= 56) + 0.6 * (name == "B")
        return pd.DataFrame({"site": name, "age": age, "days": days})

    a = site("A", np.arange(1, 61))
    b = site("B", np.arange(60, 0, -1))
    c = site("C", np.where(ages < 32, 1100, 20))

    def difference(*sites):
        result = ht.compare(pd.concat(sites, ignore_index=True),
                            outcome="days", group="site", reference="A", adjust="age")
        out = result.to_frame()
        return out.loc[(out.group == "B") & (out.measure == "mean (adjusted)"),
                       "difference"].item()

    assert difference(a, b) == pytest.approx(0.6)
    assert difference(a, b, c) == pytest.approx(0.6)


def test_future_discharge_timestamps_do_not_affect_a_historical_run():
    """An extract frozen at a cut-off and its retrospectively censored copy agree."""
    h = ht.synthetic.make_hospital(seed=1, days=365)
    cutoff = h.start + pd.Timedelta(days=260)
    retrospective = h.spells.loc[h.spells.admitted < cutoff].copy()
    frozen = retrospective.copy()
    future = frozen.discharged >= cutoff
    assert future.any()
    frozen.loc[future, "discharged"] = pd.NaT

    def run(table):
        return ht.beds(table, period_start=h.start, period_end=cutoff,
                       runs=100, refits=0, horizon=28, seed=0)

    original, later = run(frozen), run(retrospective)
    assert original.headline == later.headline
    pd.testing.assert_frame_equal(original.to_frame(), later.to_frame())


# ---- beside the reviewer's cases ---------------------------------------------------------------------


def test_the_bands_used_are_reported_for_each_comparison_and_row_order_does_not_matter():
    rng = np.random.default_rng(2)
    n = 900
    table = pd.DataFrame({"site": rng.choice(["A", "B", "C"], n), "age": rng.integers(18, 95, n), "sex": rng.choice(["f", "m"], n)})
    table["days"] = 2 + 0.05 * table["age"] + (table["site"] == "B") * 1.0 + rng.normal(0, 1, n)
    made = ht.compare(table, outcome="days", group="site", reference="A", adjust=["age", "sex"])
    bands = made.details["adjustment bands"]
    assert list(bands["group"]) == ["B", "C"] and set(bands["adjusted for"]) == {"age"}  # sex is not a number, so has no bands
    assert bands["bands"].str.count(" to ").eq(5).all()
    assert any("each comparison has its own" in line for line in made.assumptions)
    shuffled = ht.compare(table.sample(frac=1, random_state=3), outcome="days", group="site", reference="A", adjust=["age", "sex"])
    pd.testing.assert_frame_equal(made.to_frame(), shuffled.to_frame())
    # B against A is the same whether or not C is in the table: estimate, range and bands
    pair = ht.compare(table[table["site"] != "C"], outcome="days", group="site", reference="A", adjust=["age", "sex"])
    columns = ["measure", "difference", "low", "high"]
    pd.testing.assert_frame_equal(
        made.to_frame().query("group == 'B'")[columns].reset_index(drop=True), pair.to_frame()[columns].reset_index(drop=True)
    )
    assert bands.loc[bands["group"] == "B", "bands"].item() == pair.details["adjustment bands"]["bands"].item()


def test_beds_says_how_many_discharges_after_the_end_of_the_period_it_set_aside():
    h = ht.synthetic.make_hospital(seed=1, days=200, scale=0.3)
    cutoff = h.start + pd.Timedelta(days=150)
    table = h.spells[h.spells["admitted"] < cutoff]
    later = int((table["discharged"] >= cutoff).sum())
    made = ht.beds(table, period_start=h.start, period_end=cutoff, runs=30, refits=3, horizon=28)
    assert later > 0 and any(f"{later} stays have a discharge on or after" in line for line in made.assumptions)
    frozen = table.assign(discharged=table["discharged"].where(table["discharged"] < cutoff))
    again = ht.beds(frozen, period_start=h.start, period_end=cutoff, runs=30, refits=3, horizon=28)
    assert made.headline == again.headline  # with refits too
    assert not any("discharge on or after" in line for line in again.assumptions)
