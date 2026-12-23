import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import hospitools as ht


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=1, days=365)


def test_recovers_the_difference_in_length_of_stay(hospital):
    spells = hospital.spells.dropna(subset=["discharged"])
    spells = spells[(spells["admitted"] >= hospital.start) & (spells["admitted"] < hospital.end - pd.Timedelta(days=90))]
    spells = spells[spells["admission_method"] == "emergency"]
    spells = spells.assign(days=ht.length_of_stay(spells, "admitted", "discharged"))
    result = ht.compare(spells, outcome="days", group="ward_group", reference="Medical", resamples=400)
    table = result.to_frame().set_index(["group", "measure"])
    medians = hospital.truth["los_median_days"]
    truth = medians[("emergency", "Elderly care")] - medians[("emergency", "Medical")]
    row = table.loc[("Elderly care", "median")]
    assert row["difference"] == pytest.approx(truth, abs=0.4)
    assert row["low"] < row["difference"] < row["high"] and row["clear difference"]
    assert table.loc[("Surgical", "median"), "difference"] < 0
    assert result.headline["clear differences"] == 2
    assert result.details["groups"]["rows"].sum() == len(spells)
    assert result.ok


def test_recovers_a_difference_in_shares(hospital):
    ed = hospital.ed_attendances
    result = ht.compare(ed[ed["acuity"].isin([2, 3])], outcome="admitted", group="acuity", reference=3)
    truth = hospital.truth["ed_admit_probability_by_acuity"]
    row = result.to_frame().iloc[0]
    assert row["measure"] == "share"
    assert row["difference"] == pytest.approx(truth[2] - truth[3], abs=0.02)
    assert row["low"] < truth[2] - truth[3] < row["high"]
    assert result.headline["clear difference"] is True
    assert "difference (2 minus 3)" in result.headline


def test_no_real_difference_is_rarely_called_clear():
    rng = np.random.default_rng(0)
    clear_means, clear_shares = 0, 0
    for i in range(120):
        table = pd.DataFrame({"ward": np.repeat(["A", "B"], 150), "nights": rng.lognormal(1.0, 1.0, 300), "readmitted": rng.random(300) < 0.15})
        clear_means += ht.compare(table, "nights", "ward", resamples=300, seed=i).to_frame().iloc[0]["clear difference"]
        clear_shares += ht.compare(table, "readmitted", "ward").to_frame().iloc[0]["clear difference"]
    assert clear_means <= 14 and clear_shares <= 14  # about 6 in 120 expected at 95%


def test_adjusting_removes_a_difference_that_is_only_casemix():
    rng = np.random.default_rng(3)
    n = 4000
    old = rng.random(n) < np.repeat([0.7, 0.3], n // 2)  # ward A has more older patients
    age = np.where(old, rng.normal(82, 5, n), rng.normal(50, 12, n))
    table = pd.DataFrame({"ward": np.repeat(["A", "B"], n // 2), "age": age, "nights": rng.gamma(2.0, np.where(old, 4.0, 1.5))})
    crude = ht.compare(table, "nights", "ward", reference="B", resamples=300).to_frame().set_index("measure")
    assert crude.loc["mean", "clear difference"] and crude.loc["mean", "difference"] > 1.5
    result = ht.compare(table, "nights", "ward", reference="B", adjust="age", resamples=300)
    adjusted = result.to_frame().iloc[0]
    assert adjusted["measure"] == "mean (adjusted)"
    assert abs(adjusted["difference"]) < 0.5 and not adjusted["clear difference"]
    assert result.headline["clear difference"] is False  # the adjusted figure is the headline
    assert result.ok
    # when one ward has nearly all the older patients, most rows have nobody to be compared with
    lopsided = table[((table["ward"] == "A") == (table["age"] > 70)) | (rng.random(n) < 0.03)]
    failed = ht.compare(lopsided.assign(older=lopsided["age"] > 70), "nights", "ward", adjust="older", resamples=200)
    assert failed.ok  # both strata are still shared, so every row has a counterpart
    none_shared = table.assign(bed=np.arange(n))
    with pytest.raises(ht.ColumnError, match="nothing in common"):
        ht.compare(none_shared.astype({"bed": str}), "nights", "ward", adjust="bed", resamples=200)


def test_checks_flag_small_groups_and_many_comparisons():
    rng = np.random.default_rng(1)
    table = pd.DataFrame({"ward": rng.choice(list("ABCDEFGH"), 800), "nights": rng.lognormal(1, 1, 800)})
    table = pd.concat([table, pd.DataFrame({"ward": ["Z"] * 6, "nights": [1.0, 2, 3, 4, 5, 6]})])
    failed = ht.compare(table, "nights", "ward", resamples=200).diagnostics().query("not passed")
    assert failed["check"].tolist() == ["every group has enough rows", "few enough comparisons to read one by one"]
    assert "Z" in failed["detail"].iloc[0] and "by chance alone" in failed["detail"].iloc[1]
    rare = pd.DataFrame({"ward": np.repeat(["A", "B"], 100), "died": [True] + [False] * 199})
    assert "both answers occur in every group" in ht.compare(rare, "died", "ward").diagnostics().query("not passed")["check"].tolist()


def test_chart_and_errors(hospital):
    ed = hospital.ed_attendances
    result = ht.compare(ed, outcome="admitted", group="acuity", reference=3)
    ax = result.plot()
    assert ax.get_title() == "Difference in share of admitted from 3"
    assert len(ax.containers) == 1 and len(ax.lines) >= 2  # the points with their ranges, and the zero line
    pytest.importorskip("plotly")
    figure = result.plot(backend="plotly")
    assert list(figure.data[0].x) == ["1", "2", "4", "5"] and figure.data[0].error_y.array is not None
    with pytest.raises(ValueError, match="reference"):
        ht.compare(ed, "admitted", "acuity", reference=9)
    with pytest.raises(ht.ColumnError, match="only one group"):
        ht.compare(ed[ed["acuity"] == 3], "admitted", "acuity")
    with pytest.raises(ht.ColumnError, match="neither yes/no nor numbers"):
        ht.compare(ed.assign(note=ed["acuity"].map({1: "a", 2: "b", 3: "c", 4: "d", 5: "e"})), "note", "admitted")
    with pytest.raises(ValueError, match="resamples"):
        ht.compare(ed, "admitted", "acuity", resamples=10)
