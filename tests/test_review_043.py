"""Three regression tests written by an independent reviewer against hospitools 0.4.2, kept as they were given.

All inputs are synthetic and only the public interface is used. Each failed on
0.4.2 and passes from 0.4.3.
"""
import numpy as np
import pandas as pd
import hospitools as ht


def _spells(counts, nights, minute=1):
    days = pd.date_range("2025-01-01", periods=280)
    table = pd.DataFrame({"admitted": np.repeat(days, counts)})
    table["admitted"] += pd.to_timedelta(table.groupby("admitted").cumcount() + minute, unit="m")
    table["discharged"] = table.admitted + pd.Timedelta(days=nights)
    table.loc[table.discharged >= "2025-10-08", "discharged"] = pd.NaT
    return table


def test_surge_paths_ignore_alphabetical_order_of_admission_methods():
    # Alternate between quiet and busy weeks, with enough history for surges.
    busy = _spells(np.where(np.arange(280) // 7 % 2, 35, 15), 5)
    steady = _spells(8, 2, minute=45)

    def result(label):
        data = pd.concat([busy.assign(method=label), steady.assign(method="elective")],
                         ignore_index=True)
        return ht.beds(data, split="method", period_start="2025-01-01", period_end="2025-10-08",
                       horizon=28, runs=100, refits=0, seed=0)

    original = result("emergency")
    assert original.headline == result("unplanned").headline  # preserves sort order
    renamed = result("acute")  # sorts before elective
    assert original.headline == renamed.headline
    pd.testing.assert_frame_equal(original.to_frame(), renamed.to_frame())


def test_matching_daily_histories_do_not_force_identical_ward_draws():
    # Different patient times. Same daily counts and nights in each ward.
    # These constant histories contain no surge to couple the two wards.
    a = _spells(10, 3, minute=1).assign(ward="A")
    b = _spells(10, 3, minute=61).assign(ward="B")
    data = pd.concat([a, b], ignore_index=True)
    options = dict(period_start="2025-01-01", period_end="2025-10-08",
                   horizon=90, runs=400, refits=0, seed=0)
    grouped = ht.beds(data, group="ward", **options)
    pooled = ht.beds(data, **options)
    frame = grouped.to_frame().pivot(index="time", columns="group", values="mean")
    assert not frame.A.equals(frame.B), "Ward means match exactly on all 90 days"
    # With identical rates and fixed stays, the sums of independent Poisson
    # arrivals have the same distribution as the pooled Poisson process.
    for key in ("core beds", "escalation beds"):
        def total(result):
            return result.details["beds"].set_index("group").at["all", key]
        assert abs(total(grouped) - total(pooled)) <= 1


def test_unrelated_group_does_not_change_a_borderline_comparison():
    # A synthetic continuous outcome near a decision boundary. The small shift
    # deliberately places the lower end of the A/B interval close to zero.
    table = pd.DataFrame({
        "group": np.repeat(["A", "B", "C"], [500, 500, 20000]),
        "change": np.random.default_rng(42).exponential(size=21000),
    })
    table.loc[table.group == "A", "change"] -= 0.1055

    def compare(frame):
        result = ht.compare(frame, group="group", outcome="change", reference="A", seed=0)
        return result.to_frame().query("group == 'B' and measure == 'mean'").iloc[0]

    before = compare(table.iloc[:1000])
    after = compare(table)
    assert before["difference"] == after["difference"]
    assert before["clear difference"] == after["clear difference"]
    np.testing.assert_allclose(before[["low", "high"]].astype(float),
                               after[["low", "high"]].astype(float), rtol=0, atol=0)
