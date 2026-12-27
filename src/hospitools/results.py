"""The result object every hospitools tool returns.

One shape for every tool, so that whatever you ran, you read the answer the
same way: ``.summary()``, ``.to_frame()``, ``.assumptions``, ``.diagnostics()``
and ``.plot()``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from hospitools.charts import draw


def _shown(value) -> str:
    """A headline value as it is printed: a decimal number to about four figures, anything else as it is.

    Only the printing is rounded. ``.headline`` and ``.summary()`` keep every digit.
    """
    if isinstance(value, bool) or not isinstance(value, (float, np.floating)) or not math.isfinite(value) or value == int(value):
        return str(int(value)) if isinstance(value, (float, np.floating)) and math.isfinite(value) else str(value)
    if abs(value) < 1e-4:
        return f"{value:.3g}"  # too small to show in decimal places without it reading as nothing
    places = min(max(3 - math.floor(math.log10(abs(value))), 1), 6)
    return f"{value:.{places}f}".rstrip("0").rstrip(".")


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
    settings
        How the result was produced: the package version, when it was run,
        every argument the tool was given, and which of the caller's columns
        were used. Enough for someone else to see what was run and repeat it.
    """

    tool: str
    headline: dict[str, Any]
    table: pd.DataFrame
    assumptions: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    details: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    settings: dict[str, Any] = field(default_factory=dict, repr=False)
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

    def to_excel(self, path) -> str:
        """Save the whole result as an Excel workbook, replacing any file already at ``path``.

        The workbook has a sheet for each part of the result, so the numbers
        never travel without what they rest on:

        - **Summary**: the headline figures and how many checks passed.
        - **Results**: the full table, as ``.to_frame()``.
        - **Assumptions**: what the tool assumed, one per row.
        - **Checks**: what was checked, whether it passed, and what to do if not.
        - **Parameters**: how the result was produced (package version, when,
          every argument, which of your columns were used), so that someone
          handed the workbook can see what was run without asking.
        - one sheet for each table in ``.details``. For ``beds`` that includes
          what each scenario consisted of.

        Needs openpyxl: ``pip install "hospitools[excel]"``. Returns the path.

        Examples
        --------
        >>> import hospitools as ht, tempfile, os
        >>> hospital = ht.synthetic.make_hospital(seed=1, days=60, scale=0.3)
        >>> result = ht.occupancy(hospital.spells, period_start=hospital.start)
        >>> path = result.to_excel(os.path.join(tempfile.mkdtemp(), "occupancy.xlsx"))  # doctest: +SKIP
        """
        try:
            import openpyxl  # noqa: F401
            from openpyxl.styles import Alignment, Font
        except ImportError as err:
            raise ImportError("saving to Excel needs openpyxl: pip install 'hospitools[excel]'") from err
        path = str(path)
        if not path.lower().endswith(".xlsx"):
            raise ValueError(f"the file name must end in .xlsx, got {path!r}")

        def plain(value):
            """A value Excel can hold: numpy numbers as ordinary numbers, anything unusual as text."""
            if hasattr(value, "item") and not isinstance(value, (pd.Timestamp, pd.Timedelta)):
                value = value.item()
            if isinstance(value, (bool, int, float, str)) or value is None:
                return value
            if isinstance(value, pd.Timestamp):
                return value.to_pydatetime()
            return str(value)

        passed = sum(check.passed for check in self.checks)
        summary = pd.DataFrame(
            [("tool", self.tool)]
            + [(key, plain(value)) for key, value in self.headline.items()]
            + [("checks passed", f"{passed} of {len(self.checks)}")],
            columns=["item", "value"],
        )
        assumptions = pd.DataFrame({"assumption": list(self.assumptions)})
        sheets = {"Summary": summary, "Results": self.table, "Assumptions": assumptions, "Checks": self.diagnostics()}
        if self.settings:
            sheets["Parameters"] = pd.DataFrame(
                [(key, plain(value)) for key, value in self.settings.items()], columns=["setting", "value"]
            )
        for name, table in self.details.items():
            title = "".join(c for c in str(name) if c not in "[]:*?/\\")[:31].strip() or "Detail"
            title = title[0].upper() + title[1:]
            while title.lower() in {used.lower() for used in sheets}:  # two names that shorten to the same thing, or differ only in case: one sheet to Excel
                title = title[:28] + f" {len(sheets)}"
            sheets[title] = table

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for title, table in sheets.items():
                table = table.copy()
                for column in table.columns:
                    if pd.api.types.is_datetime64_any_dtype(table[column]) and getattr(table[column].dt, "tz", None) is not None:
                        table[column] = table[column].dt.tz_localize(None)  # Excel has no time zones
                table.to_excel(writer, sheet_name=title, index=False)
                sheet = writer.sheets[title]
                sheet.freeze_panes = "A2"
                for cell in sheet[1]:
                    cell.font = Font(bold=True)
                for position, column in enumerate(table.columns, start=1):
                    longest = max([len(str(column))] + [len(str(v)) for v in table[column].head(200)])
                    letter = sheet.cell(row=1, column=position).column_letter
                    sheet.column_dimensions[letter].width = min(max(longest + 2, 10), 100)
                    if longest > 100:
                        for row in sheet.iter_rows(min_row=2, min_col=position, max_col=position):
                            row[0].alignment = Alignment(wrap_text=True, vertical="top")
        return path

    def __repr__(self) -> str:
        lines = [f"<hospitools result: {self.tool}>"]
        lines += [f"  {name}: {_shown(value)}" for name, value in self.headline.items()]
        failed = [c.name for c in self.checks if not c.passed]
        lines.append(f"  checks: {len(self.checks) - len(failed)} of {len(self.checks)} passed")
        lines += [f"  FAILED: {name}" for name in failed]
        if failed:
            lines.append("  see .diagnostics() for why, and .assumptions for what was assumed")
        return "\n".join(lines)
