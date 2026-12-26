"""What queueing theory says, before simulating anything."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hospitools._core import record_settings
from hospitools.charts import Chart, Layer
from hospitools.columns import whole_number
from hospitools.results import Check, Result

_MAX_SERVERS = 100_000


def erlang_b(load: float, servers: int) -> float:
    """Chance an arrival finds every server busy when nobody can wait (Erlang B).

    Worked up one server at a time, which stays accurate where the textbook
    formula with factorials overflows.

    >>> round(erlang_b(10, 10), 4)
    0.2146
    """
    blocked = 1.0
    for n in range(1, servers + 1):
        blocked = load * blocked / (n + load * blocked)
    return blocked


def erlang_c(load: float, servers: int) -> float:
    """Chance an arrival has to wait when everyone waits their turn (Erlang C). 1 when the queue cannot keep up.

    >>> round(erlang_c(8, 10), 4)
    0.4092
    """
    if load >= servers:
        return 1.0
    blocked = erlang_b(load, servers)
    return blocked / (1 - (load / servers) * (1 - blocked))


def _positive(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return float(value)


def _row(arrivals: float, service: float, servers: int, within: float) -> dict:
    load = arrivals * service
    wait = erlang_c(load, servers)
    stable = load < servers
    spare = (servers - load) / service  # how fast the queue drains when everyone is busy
    return {
        "servers": servers,
        "share of time busy": min(load / servers, 1.0),
        "chance of waiting": wait,
        "mean wait": wait / spare if stable else np.inf,
        "mean wait of those who wait": 1 / spare if stable else np.inf,
        "share waiting no longer than the limit": 1 - wait * math.exp(-spare * within) if stable else 0.0,
        "mean number waiting": wait * load / (servers - load) if stable else np.inf,
        "chance of being turned away if nobody can wait": erlang_b(load, servers),
    }


def _plot(result: Result) -> Chart:
    table = result.table
    table = table[np.isfinite(table["mean wait"])]
    chart = Chart(title="Waiting, by number of servers", xlabel="servers", ylabel="share", whole_x=True)
    chart.layers = [
        Layer("line", "chance of waiting", table["servers"], table["chance of waiting"], colour=0),
        Layer("line", "served within the limit", table["servers"], table["share waiting no longer than the limit"], colour=1),
        Layer("line", "share of time busy", table["servers"], table["share of time busy"], colour=None, dashed=True),
    ]
    return chart


def queue(
    arrivals: float,
    service: float,
    servers: int | None = None,
    within: float = 0.0,
    target: float = 0.9,
) -> Result:
    """Waits and the servers needed for a simple queue, from Erlang's formulas.

    Use it for a quick answer, and as a check on anything more elaborate: a
    simulation of a simple queue that disagrees with this is wrong.

    Parameters
    ----------
    arrivals
        How many arrive per unit of time, on average: 6 an hour, 40 a day.
    service
        How long one takes, on average, **in the same unit of time**: 0.5 for
        half an hour when arrivals are per hour; 4.2 for a stay of 4.2 days
        when arrivals are per day.
    servers
        How many can be served at once: clinicians, cubicles, beds, theatres.
        Leave out to be told how many the target needs.
    within
        A wait that is acceptable, in the same unit of time. 0 means not
        waiting at all.
    target
        The share of arrivals who should wait no longer than ``within``.

    Returns
    -------
    Result
        ``.to_frame()`` has one row per number of servers around the answer.

    Examples
    --------
    Six patients an hour, twenty minutes each, three clinicians:

    >>> import hospitools as ht
    >>> result = ht.queue(arrivals=6, service=1 / 3, servers=3)
    >>> round(result.headline["chance of waiting"], 3)
    0.444

    How many beds for 40 admissions a day staying 4.2 days, if 95% should get one straight away?

    >>> ht.queue(arrivals=40, service=4.2, target=0.95).headline["servers needed"]
    192
    """
    arrivals, service = _positive(arrivals, "arrivals"), _positive(service, "service")
    if isinstance(within, bool) or not isinstance(within, (int, float)) or not math.isfinite(within) or within < 0:
        raise ValueError(f"within must be 0 or a positive length of time, got {within!r}")
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not 0 < target < 1:
        raise ValueError(f"target must be a share between 0 and 1, such as 0.9, got {target!r}")
    if servers is not None:
        servers = whole_number(servers, "servers", minimum=1)
    load = arrivals * service
    least = int(math.floor(load)) + 1  # the fewest that can keep up at all
    if least > _MAX_SERVERS:
        raise ValueError(
            f"arrivals x service is {load:,.0f}: that many would be busy at once on average. Check that both are in the "
            "same unit of time"
        )

    # Erlang B is worked up one server at a time, so the search carries it along and does not start again at each step
    needed, blocked = least, erlang_b(load, least)
    while True:
        wait = blocked / (1 - (load / needed) * (1 - blocked))
        if 1 - wait * math.exp(-((needed - load) / service) * within) >= target:
            break
        needed += 1
        blocked = load * blocked / (needed + load * blocked)
    low = max(1, min(least, servers or least) - 2)
    high = max(needed, servers or needed) + 3
    table = pd.DataFrame([_row(arrivals, service, n, within) for n in range(low, high + 1)])
    table["meets the target"] = table["share waiting no longer than the limit"] >= target

    limit = "without waiting" if within == 0 else f"within {within:g}"
    headline = {"servers needed": needed, "busy at once on average": round(load, 2)}
    if servers is not None:
        mine = table[table["servers"] == servers].iloc[0]
        headline = {
            "servers": servers,
            "share of time busy": float(mine["share of time busy"]),
            "chance of waiting": float(mine["chance of waiting"]),
            "mean wait": float(mine["mean wait"]),
            "mean wait of those who wait": float(mine["mean wait of those who wait"]),
            f"share served {limit}": float(mine["share waiting no longer than the limit"]),
            "chance of being turned away if nobody can wait": float(mine["chance of being turned away if nobody can wait"]),
        } | headline

    assumptions = [
        f"On average {arrivals:g} arrive per unit of time and each takes {service:g} of the same unit, so {load:.2f} "
        "would be busy at once if nobody ever waited.",
        "Arrivals come at random at a steady rate: no rush hour, no quiet night, no appointments. Where the rate "
        "moves through the day, the busy hours are worse than this says and the quiet ones better. Use the rate of "
        "the period that matters, or a simulator.",
        "Waits assume everyone waits their turn, nobody gives up, and the time one takes varies as widely as its "
        "average (some very short, a few very long). Times that vary less give shorter waits than these; times "
        "that vary more, longer ones.",
        "The chance of being turned away is for a service with no queue, such as a ward that diverts when full. It "
        "holds whatever the spread of the times taken.",
        f"The target is {target:.0%} served {limit}.",
    ]
    checks = []
    if servers is not None:
        checks.append(
            Check(
                "the servers can keep up",
                load < servers,
                f"{load:.2f} busy at once on average against {servers} servers"
                if load < servers
                else f"{load:.2f} would be busy at once on average, and there are {servers}: the queue grows without end. "
                f"At least {least} are needed to keep up at all",
            )
        )
        checks.append(
            Check(
                "the target is met",
                bool(servers >= needed),
                f"{headline[f'share served {limit}']:.1%} served {limit}"
                + ("" if servers >= needed else f", short of {target:.0%}: {needed} servers are needed"),
            )
        )
    settings = record_settings("queue", [], {}, arrivals=arrivals, service=service, servers=servers, within=within, target=target)
    settings.pop("rows in table")
    return Result("queue", headline, table, assumptions, checks, settings=settings, _plotter=_plot)
