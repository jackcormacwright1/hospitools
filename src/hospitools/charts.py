"""Charts: each tool describes its chart once, and it is drawn with matplotlib or plotly.

matplotlib gives a still picture for a report or a slide. plotly gives a chart
you can zoom, hover over, and switch lines off in by clicking the legend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# eight colours chosen to stay distinguishable for colour-blind readers when used in this order
DEFAULT_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
NEUTRAL = "#595959"  # what has already happened
_BACKENDS = ("matplotlib", "plotly")
_style: dict[str, Any] = {"backend": "matplotlib", "colours": DEFAULT_COLOURS, "neutral": NEUTRAL}


@dataclass
class Layer:
    """One thing drawn on a chart: a line, a shaded band between ``lower`` and ``upper``, or points with ranges."""

    kind: str  # "line", "band" or "points" (a dot at y with a bar from lower to upper)
    label: str
    x: Any
    y: Any = None
    lower: Any = None
    upper: Any = None
    colour: int | None = None  # position in the colour scheme; None for the neutral grey
    dashed: bool = False


@dataclass
class Chart:
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    layers: list[Layer] = field(default_factory=list)
    zero_line: bool = False
    whole_x: bool = False  # the x axis counts things, so it has no halves
    x_end: float | None = None  # where to stop the x axis, when the data run on far past anything worth seeing


def _check_colours(colours) -> tuple[str, ...]:
    colours = tuple(colours)
    if not colours or not all(isinstance(c, str) for c in colours):
        raise ValueError("colours must be a list of colour names or hex codes, such as ['#005eb8', '#41b6e6']")
    return colours


def set_style(backend: str | None = None, colours=None, primary=None, secondary=None, neutral=None) -> None:
    """Set how every chart is drawn from now on.

    Parameters
    ----------
    backend
        ``"matplotlib"`` for still pictures or ``"plotly"`` for interactive charts.
    primary, secondary
        Your organisation's main and second brand colours, as hex codes or
        colour names. The primary colour draws the main line on every chart
        (the forecast, the first group); the secondary draws the next (the
        figure to plan to, the second group). Further lines keep the rest of
        the scheme.
    neutral
        The colour for what has already happened. A grey by default.
    colours
        The whole scheme in order, if you want to set more than two.
        ``"default"`` goes back to the built-in scheme and grey.

    Examples
    --------
    >>> import hospitools as ht
    >>> ht.set_style(primary="#005eb8", secondary="#ed8b00")
    >>> ht.get_style()["colours"][:2]
    ('#005eb8', '#ed8b00')
    >>> ht.set_style(colours="default")
    """
    if backend is not None:
        if backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {list(_BACKENDS)}")
        _style["backend"] = backend
    if colours is not None:
        if isinstance(colours, str) and colours == "default":
            _style["colours"], _style["neutral"] = DEFAULT_COLOURS, NEUTRAL
        else:
            _style["colours"] = _check_colours(colours)
    for slot, colour in enumerate((primary, secondary)):
        if colour is not None:
            scheme = list(_style["colours"]) + list(DEFAULT_COLOURS[len(_style["colours"]) : slot + 1])
            scheme[slot] = _check_colours([colour])[0]
            _style["colours"] = tuple(scheme)
    if neutral is not None:
        _style["neutral"] = _check_colours([neutral])[0]


def get_style() -> dict[str, Any]:
    """The current chart settings."""
    return dict(_style)


def _colour(layer: Layer, colours) -> str:
    return _style["neutral"] if layer.colour is None else colours[layer.colour % len(colours)]


def _draw_matplotlib(chart: Chart, colours, ax):
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("still charts need matplotlib: pip install 'hospitools[plot]'") from err
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for layer in chart.layers:
        colour = _colour(layer, colours)
        if layer.kind == "band":
            ax.fill_between(layer.x, layer.lower, layer.upper, color=colour, alpha=0.2, linewidth=0, label=layer.label)
        elif layer.kind == "points":
            y, low, high = (np.asarray(v, dtype=float) for v in (layer.y, layer.lower, layer.upper))
            # one table of two rows, not a list of two arrays: with a single point, older matplotlib reads the list's
            # first item as a number and NumPy warns that it will stop allowing that
            ax.errorbar(list(layer.x), y, yerr=np.vstack([y - low, high - y]), fmt="o", color=colour, markersize=7, linewidth=2,
                        capsize=4, label=layer.label)
            if all(other.kind == "points" for other in chart.layers):  # room either side of a few dots; lines set their own span
                ax.margins(x=0.5 / max(len(y), 1) + 0.1)
        else:
            ax.plot(layer.x, layer.y, color=colour, linewidth=2 if layer.colour is not None else 1.5,
                    linestyle="--" if layer.dashed else "-", label=layer.label)
    if chart.zero_line:
        ax.axhline(0, color="0.4", linewidth=1)
    if len(chart.layers) > 1:
        # under the plot, so it can never sit on top of the data; as many to a row as fit in the width
        longest = max(len(str(layer.label)) for layer in chart.layers)
        across = max(1, min(len(chart.layers), 4, 80 // (longest + 6)))
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22 if chart.xlabel else -0.1), ncol=across)
    if chart.whole_x:
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if chart.x_end is not None:
        ax.set_xlim(left=0, right=chart.x_end)
    ax.set_title(chart.title)
    ax.set_xlabel(chart.xlabel)
    ax.set_ylabel(chart.ylabel)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def _rgba(colour: str, alpha: float) -> str:
    from matplotlib.colors import to_rgb  # only reached for colour names; hex codes are handled below

    red, green, blue = (round(255 * v) for v in to_rgb(colour))
    return f"rgba({red},{green},{blue},{alpha})"


def _fill(colour: str, alpha: float) -> str:
    if colour.startswith("#") and len(colour) == 7:
        return f"rgba({int(colour[1:3], 16)},{int(colour[3:5], 16)},{int(colour[5:7], 16)},{alpha})"
    return _rgba(colour, alpha)


def _draw_plotly(chart: Chart, colours):
    try:
        import plotly.graph_objects as go
    except ImportError as err:
        raise ImportError("interactive charts need plotly: pip install 'hospitools[interactive]'") from err
    figure = go.Figure()
    for layer in chart.layers:
        colour = _colour(layer, colours)
        if layer.kind == "band":
            # two edges with the gap between them filled; one legend entry switches both off
            figure.add_trace(go.Scatter(x=layer.x, y=layer.lower, mode="lines", line={"width": 0}, legendgroup=layer.label,
                                        showlegend=False, name=f"{layer.label} (low)", hovertemplate="%{y:,.1f}"))
            figure.add_trace(go.Scatter(x=layer.x, y=layer.upper, mode="lines", line={"width": 0}, fill="tonexty",
                                        fillcolor=_fill(colour, 0.2), legendgroup=layer.label, name=layer.label,
                                        hovertemplate="%{y:,.1f}"))
        elif layer.kind == "points":
            y, low, high = (np.asarray(v, dtype=float) for v in (layer.y, layer.lower, layer.upper))
            figure.add_trace(go.Scatter(x=list(layer.x), y=y, mode="markers", name=layer.label, marker={"color": colour, "size": 10},
                                        error_y={"type": "data", "symmetric": False, "array": high - y, "arrayminus": y - low,
                                                 "color": colour, "thickness": 2, "width": 6},
                                        hovertemplate="%{y:,.3g}"))
        else:
            figure.add_trace(go.Scatter(x=layer.x, y=layer.y, mode="lines", name=layer.label, hovertemplate="%{y:,.1f}",
                                        line={"color": colour, "width": 2, "dash": "dash" if layer.dashed else "solid"}))
    figure.update_layout(
        title=chart.title,
        xaxis_title=chart.xlabel,
        yaxis_title=chart.ylabel,
        template="plotly_white",
        hovermode="x unified",
        showlegend=len(chart.layers) > 1,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0},
        margin={"l": 60, "r": 20, "t": 70, "b": 40},
    )
    if chart.zero_line:
        figure.add_hline(y=0, line_width=1, line_color="#666666")
    if chart.whole_x:
        figure.update_xaxes(tickformat=",d", dtick=1)
    if chart.x_end is not None:
        figure.update_xaxes(range=[0, chart.x_end])
    return figure


def draw(chart: Chart, backend=None, colours=None, ax=None):
    """Draw a chart description. Returns matplotlib axes or a plotly figure."""
    backend = backend or ("matplotlib" if ax is not None else _style["backend"])
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {list(_BACKENDS)}")
    if backend == "plotly" and ax is not None:
        raise ValueError("ax is a matplotlib axes, so it cannot be used with backend='plotly'")
    colours = _style["colours"] if colours is None else _check_colours(colours)
    return _draw_plotly(chart, colours) if backend == "plotly" else _draw_matplotlib(chart, colours, ax)
