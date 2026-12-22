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
    """

    tool: str
    headline: dict[str, Any]
    table: pd.DataFrame
    assumptions: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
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

    def plot(self, ax=None):
        """Draw the standard chart for this result. Needs matplotlib."""
        if self._plotter is None:
            raise NotImplementedError(f"{self.tool} has no standard chart")
        try:
            import matplotlib.pyplot as plt
        except ImportError as err:  # pragma: no cover - depends on the environment
            raise ImportError("plotting needs matplotlib: pip install 'hospitools[plot]'") from err
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 4))
        self._plotter(self, ax)
        return ax

    def __repr__(self) -> str:
        lines = [f"<hospitools result: {self.tool}>"]
        lines += [f"  {name}: {value}" for name, value in self.headline.items()]
        failed = [c.name for c in self.checks if not c.passed]
        lines.append(f"  checks: {len(self.checks) - len(failed)} of {len(self.checks)} passed")
        lines += [f"  FAILED: {name}" for name in failed]
        return "\n".join(lines)
