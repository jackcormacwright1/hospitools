import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest
from matplotlib.colors import to_hex

import hospitools as ht


@pytest.fixture(scope="module")
def results():
    hospital = ht.synthetic.make_hospital(seed=1, days=200)
    forecast = ht.forecast(hospital.ed_attendances, when="arrived", name="ED attendances", under_cost=2, period_end=hospital.end)
    occupancy = ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start)
    return forecast, occupancy


@pytest.fixture(autouse=True)
def restore_style():
    yield
    ht.set_style(backend="matplotlib", colours="default")


def test_still_chart_uses_the_colour_scheme_in_order(results):
    _, occupancy = results
    ax = occupancy.plot()
    assert [to_hex(line.get_color()) for line in ax.lines] == ["#257de0", "#f47230", "#00b894"]
    ax = occupancy.plot(colours=["#005eb8", "#41b6e6", "#330072"])
    assert [to_hex(line.get_color()) for line in ax.lines] == ["#005eb8", "#41b6e6", "#330072"]


def test_interactive_chart(results):
    go = pytest.importorskip("plotly.graph_objects")
    forecast, occupancy = results
    figure = forecast.plot(backend="plotly", title="A&E next month", labels={"plan to": "staff for"})
    assert isinstance(figure, go.Figure)
    assert figure.layout.title.text == "A&E next month"
    assert figure.layout.yaxis.title.text == "ED attendances per day"
    shown = [trace.name for trace in figure.data if trace.showlegend is not False]
    assert shown == ["observed", "prediction interval", "forecast", "staff for"]
    band = [trace for trace in figure.data if trace.legendgroup == "prediction interval"]
    assert len(band) == 2 and band[1].fill == "tonexty"  # one click on the legend hides both edges
    ahead = forecast.to_frame().query("kind == 'forecast'")
    line = next(trace for trace in figure.data if trace.name == "forecast")
    assert list(line.y) == pytest.approx(ahead["value"].tolist())
    assert line.line.color == "#257de0"
    assert len(occupancy.plot(backend="plotly").data) == 3


def test_set_style_changes_every_chart(results):
    pytest.importorskip("plotly")
    forecast, occupancy = results
    ht.set_style(backend="plotly", colours=["#005eb8", "#ed8b00"])
    assert ht.get_style() == {"backend": "plotly", "colours": ("#005eb8", "#ed8b00"), "neutral": "#595959"}
    figure = forecast.plot()
    assert next(t for t in figure.data if t.name == "forecast").line.color == "#005eb8"
    assert next(t for t in figure.data if t.name == "plan to").line.color == "#ed8b00"
    assert hasattr(forecast.plot(backend="matplotlib"), "lines")  # one chart can still go the other way
    _, ax = matplotlib.pyplot.subplots()
    assert forecast.plot(ax=ax) is ax  # being handed a matplotlib axes settles it
    ht.set_style(colours="default")
    assert ht.get_style()["colours"][0] == "#257de0"


def test_style_errors(results):
    forecast, _ = results
    with pytest.raises(ValueError, match="backend"):
        ht.set_style(backend="excel")
    with pytest.raises(ValueError, match="colours"):
        ht.set_style(colours=[])
    with pytest.raises(ValueError, match="backend"):
        forecast.plot(backend="bokeh")
    _, ax = matplotlib.pyplot.subplots()
    with pytest.raises(ValueError, match="cannot be used"):
        forecast.plot(ax=ax, backend="plotly")


def test_brand_colours(results):
    forecast, occupancy = results
    ht.set_style(primary="#005eb8", secondary="#ed8b00", neutral="#231f20")
    ax = forecast.plot()
    colours = {line.get_label(): to_hex(line.get_color()) for line in ax.lines}
    assert colours == {"observed": "#231f20", "forecast": "#005eb8", "plan to": "#ed8b00"}
    wards = [to_hex(line.get_color()) for line in occupancy.plot().lines]
    assert wards == ["#005eb8", "#ed8b00", "#00b894"]  # the third group keeps the built-in scheme
    ht.set_style(colours="default")
    assert to_hex(forecast.plot().lines[0].get_color()) == "#595959"
