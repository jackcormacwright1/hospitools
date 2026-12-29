"""hospitools: analysis and simulation tools for hospital operations."""

from hospitools import calendars, synthetic
from hospitools.beds import beds
from hospitools.charts import get_style, set_style
from hospitools.compare import compare
from hospitools.data_quality import data_quality
from hospitools.ed import ed
from hospitools.columns import ColumnError, check_interval, length_of_stay, resolve_columns
from hospitools.event_times import event_times
from hospitools.forecast import forecast
from hospitools.impact import impact
from hospitools.guide import demo, help  # noqa: A004 - ht.help() is the name a user will try first
from hospitools.occupancy import occupancy
from hospitools.queueing import queue
from hospitools.scenarios import Scenario
from hospitools.sessions import sessions
from hospitools.results import Check, Result
from hospitools.spc import spc
from hospitools.trajectory import trajectory
from hospitools.waiting_list import waiting_list, waiting_list_counts

__version__ = "0.8.4.dev0"

__all__ = [
    "Check",
    "ColumnError",
    "calendars",
    "Result",
    "Scenario",
    "beds",
    "check_interval",
    "compare",
    "data_quality",
    "demo",
    "ed",
    "event_times",
    "forecast",
    "get_style",
    "help",
    "impact",
    "length_of_stay",
    "occupancy",
    "queue",
    "resolve_columns",
    "sessions",
    "set_style",
    "spc",
    "synthetic",
    "trajectory",
    "waiting_list",
    "waiting_list_counts",
    "__version__",
]
