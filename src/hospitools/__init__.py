"""hospitools: analysis and simulation tools for hospital operations."""

from hospitools import synthetic
from hospitools.columns import ColumnError, check_interval, length_of_stay, resolve_columns
from hospitools.occupancy import occupancy
from hospitools.results import Check, Result

__version__ = "0.1.0.dev0"

__all__ = [
    "Check",
    "ColumnError",
    "Result",
    "check_interval",
    "length_of_stay",
    "occupancy",
    "resolve_columns",
    "synthetic",
    "__version__",
]
