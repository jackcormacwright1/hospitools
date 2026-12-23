"""hospitools: analysis and simulation tools for hospital operations."""

from hospitools import calendars, synthetic
from hospitools.beds import beds
from hospitools.charts import get_style, set_style
from hospitools.compare import compare
from hospitools.columns import ColumnError, check_interval, length_of_stay, resolve_columns
from hospitools.forecast import forecast
from hospitools.occupancy import occupancy
from hospitools.scenarios import Scenario
from hospitools.results import Check, Result

__version__ = "0.3.1.dev0"

__all__ = [
    "Check",
    "ColumnError",
    "calendars",
    "Result",
    "Scenario",
    "beds",
    "check_interval",
    "compare",
    "forecast",
    "get_style",
    "length_of_stay",
    "occupancy",
    "resolve_columns",
    "set_style",
    "synthetic",
    "__version__",
]
