import sys

import pandas as pd
import pytest

import hospitools as ht

openpyxl = pytest.importorskip("openpyxl")


@pytest.fixture(scope="module")
def hospital():
    return ht.synthetic.make_hospital(seed=1, days=200, scale=0.3)


def test_a_result_is_saved_with_everything_it_rests_on(hospital, tmp_path):
    result = ht.beds(
        hospital.spells, group="ward_group", split="admission_method", period_start=hospital.start, period_end=hospital.end,
        runs=30, refits=3, scenarios=[ht.Scenario("stays 10% shorter", stay=0.9)],
    )
    path = result.to_excel(tmp_path / "beds.xlsx")
    sheets = pd.read_excel(path, sheet_name=None)
    assert list(sheets) == [
        "Summary", "Results", "Assumptions", "Checks", "Parameters", "Beds", "Streams", "Scenarios", "Scenario definitions", "Ranges",
    ]
    summary = sheets["Summary"].set_index("item")["value"]
    assert summary["tool"] == "beds"
    assert summary["core beds (enough on 85% of nights)"] == result.headline["core beds (enough on 85% of nights)"]
    assert summary["checks passed"] == f"{sum(c.passed for c in result.checks)} of {len(result.checks)}"
    saved = sheets["Results"]
    assert len(saved) == len(result.to_frame()) and saved["mean"].tolist() == pytest.approx(result.to_frame()["mean"].tolist())
    assert pd.api.types.is_datetime64_any_dtype(saved["time"])  # dates stay dates, not text
    assert sheets["Assumptions"]["assumption"].tolist() == result.assumptions
    assert sheets["Checks"]["check"].tolist() == result.diagnostics()["check"].tolist()
    assert sheets["Scenarios"]["scenario"].tolist() == result.details["scenarios"]["scenario"].tolist()
    # someone handed only the workbook can see what was run, and what each scenario was
    parameters = sheets["Parameters"].set_index("setting")["value"]
    assert parameters["hospitools version"] == ht.__version__ and parameters["tool"] == "beds"
    assert parameters["column used as start"] == "admitted" and parameters["column used as split"] == "admission_method"
    assert (parameters["runs"], parameters["refits"], parameters["seed"], parameters["horizon"]) == (30, 3, 0, 365)
    assert parameters["cover"] == "0.85, 0.95" and parameters["scenarios"] == "stays 10% shorter"
    assert pd.Timestamp(parameters["period_end"]) == hospital.end
    assert abs(pd.Timestamp(parameters["run at"]) - pd.Timestamp.now()) < pd.Timedelta(minutes=10)
    definition = sheets["Scenario definitions"].iloc[0]
    assert definition["scenario"] == "stays 10% shorter" and definition["stays multiplied by"] == 0.9
    assert definition["groups"] == "all" and definition["starts"] == "from the beginning"
    book = openpyxl.load_workbook(path)
    assert book["Results"].freeze_panes == "A2" and book["Results"]["A1"].font.bold
    assert book["Assumptions"].column_dimensions["A"].width == 100  # long sentences are wrapped, not run off the page


def test_every_tool_can_be_saved(hospital, tmp_path):
    spells = hospital.spells
    results = {
        "occupancy": ht.occupancy(spells, group="ward_group", period_start=hospital.start),  # its headline holds a date
        "forecast": ht.forecast(hospital.ed_attendances, when="arrived", holidays="england", under_cost=2, period_end=hospital.end),
        "compare": ht.compare(spells, outcome="age", group="ward_group", resamples=200),
    }
    for name, result in results.items():
        sheets = pd.read_excel(result.to_excel(tmp_path / f"{name}.xlsx"), sheet_name=None)
        assert {"Summary", "Results", "Assumptions", "Checks"} <= set(sheets)
        assert len(sheets["Results"]) == len(result.to_frame())
        assert len(sheets) == 5 + len(result.details)
    saved = pd.read_excel(tmp_path / "occupancy.xlsx", sheet_name="Summary").set_index("item")["value"]
    assert pd.Timestamp(saved["peak time"]) == results["occupancy"].headline["peak time"]
    # saving again replaces the file
    again = results["compare"].to_excel(tmp_path / "occupancy.xlsx")
    assert pd.read_excel(again, sheet_name="Summary").set_index("item")["value"]["tool"] == "compare"


def test_saving_is_refused_clearly_when_it_cannot_work(hospital, tmp_path, monkeypatch):
    result = ht.occupancy(hospital.spells, period_start=hospital.start)
    with pytest.raises(ValueError, match="must end in .xlsx"):
        result.to_excel(tmp_path / "occupancy.csv")
    monkeypatch.setitem(sys.modules, "openpyxl", None)  # as if it were not installed
    with pytest.raises(ImportError, match=r"pip install 'hospitools\[excel\]'"):
        result.to_excel(tmp_path / "occupancy.xlsx")
