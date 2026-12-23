"""The result object every hospitools tool returns.

One shape for every tool, so that whatever you ran, you read the answer the
same way: ``.summary()``, ``.to_frame()``, ``.assumptions``, ``.diagnostics()``
and ``.plot()``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from hospitools.charts import draw


@dataclass(frozen=True)
class Check:
    """One thing a tool checked about the data or about its own output."""

    name: str
    passed: bool
    detail: str = ""


@dataclass
class Result:
    """What a tool returns.

    Attributes
    ----------
    tool
        Name of the tool that produced this result.
    headline
        The few numbers that answer the question, by name.
    table
        The full output as a tidy table (one row per observation).
    assumptions
        What the tool assumed, in plain words.
    checks
        What the tool checked, and whether each check passed.
    details
        Extra tables some tools provide, by name (for example a forecaster's
        comparison of the models it tried).
    """

    tool: str
    headline: dict[str, Any]
    table: pd.DataFrame
    assumptions: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    details: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _plotter: Callable[..., Any] | None = field(default=None, repr=False)

    def summary(self) -> pd.DataFrame:
        """The headline numbers as a two-column table."""
        return pd.DataFrame({"measure": list(self.headline), "value": list(self.headline.values())})

    def to_frame(self) -> pd.DataFrame:
        """A copy of the full output table, ready to export."""
        return self.table.copy()

    def diagnostics(self) -> pd.DataFrame:
        """The checks the tool ran, one row each."""
        return pd.DataFrame(
            {
                "check": [c.name for c in self.checks],
                "passed": [c.passed for c in self.checks],
                "detail": [c.detail for c in self.checks],
            }
        )

    @property
    def ok(self) -> bool:
        """True if every check passed."""
        return all(c.passed for c in self.checks)

    def plot(self, ax=None, title=None, xlabel=None, ylabel=None, labels=None, backend=None, colours=None):
        """Draw the standard chart for this result.

        Parameters
        ----------
        ax
            A matplotlib axes to draw on. Leave out and a new figure is made.
        title, xlabel, ylabel
            Replace the chart's own title and axis labels.
        labels
            Rename entries in the legend: ``{"observed": "Attendances so far"}``.
        backend
            ``"matplotlib"`` for a still picture, ``"plotly"`` for an
            interactive chart you can zoom and switch lines off in. Leave out
            to use the setting from ``hospitools.set_style``.
        colours
            A colour scheme for this chart only: a list of hex codes or colour
            names, used in order.

        Returns the matplotlib axes or the plotly figure, so anything else
        about the chart can be changed afterwards in the usual way.
        """
        if self._plotter is None:
            raise NotImplementedError(f"{self.tool} has no standard chart")
        chart = self._plotter(self)
        if labels:
            names = [layer.label for layer in chart.layers]
            unknown = sorted(set(labels) - set(names))
            if unknown:
                raise ValueError(f"no legend entry called {unknown}; this chart has {names}")
            for layer in chart.layers:
                layer.label = labels.get(layer.label, layer.label)
        chart.title = chart.title if title is None else title
        chart.xlabel = chart.xlabel if xlabel is None else xlabel
        chart.ylabel = chart.ylabel if ylabel is None else ylabel
        return draw(chart, backend=backend, colours=colours, ax=ax)

    def __repr__(self) -> str:
        lines = [f"<hospitools result: {self.tool}>"]
        lines += [f"  {name}: {value}" for name, value in self.headline.items()]
        failed = [c.name for c in self.checks if not c.passed]
        lines.append(f"  checks: {len(self.checks) - len(failed)} of {len(self.checks)} passed")
        lines += [f"  FAILED: {name}" for name in failed]
        return "\n".join(lines)
