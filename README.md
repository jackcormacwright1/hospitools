# hospitools

Analysis and simulation tools for hospital operations, in Python.

**Status: early development.** The foundations are in place: flexible column
mapping, a shared result object, a synthetic hospital to test against, and three
tools so far (bed occupancy, forecasting and a bed simulator). The interface may still change.

## Quick start

```python
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1)      # a fake hospital: no patient data needed
result = ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start)

print(result)              # the headline numbers
result.summary()           # the same, as a table
result.to_frame()          # the full output, ready to export
result.assumptions         # what the tool assumed, in plain words
result.diagnostics()       # what it checked, and whether each check passed
result.plot()              # the standard chart (needs matplotlib)
```

Every tool returns the same kind of result object, so you read every answer the
same way.

## Tools so far

| Tool | Question it answers |
|---|---|
| `ht.occupancy` | How many beds were occupied, hour by hour or day by day? |
| `ht.forecast` | How many admissions, attendances or referrals should we expect next? |
| `ht.beds` | How many beds do we need, and what would change that? |

### Forecasting

```python
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1, days=730)
result = ht.forecast(
    hospital.ed_attendances,
    when="arrived",
    name="ED attendances",
    holidays="england",
    period_end=hospital.end,
)

print(result)
result.details["backtest"]     # how each method did when tested on held-back history
result.details["holidays"]     # what a bank holiday does to demand
result.plot(title="ED attendances, next four weeks")
```

It forecasts any series that can be laid out by hour, day or week
(`freq="h"`, `"D"` or `"W"`):

| Your table | Call |
|---|---|
| One row per event (admissions, attendances, referrals) | `ht.forecast(table, when="arrived")` |
| Amounts to add up (bed days, cost) | `value="bed_days"` |
| A level to average (beds occupied, a waiting time) | `value="occupied", how="mean"` |
| A balance where the latest reading counts (waiting list size) | `value="list_size", how="last"` |

Several methods are tried. Each is tested by forecasting stretches of history
it was not shown, and the one that did best is used. The prediction interval
comes from the size of those misses, and the result reports how often it held.

| Method | What it is | Needs |
|---|---|---|
| `recent average` | Average of the last four values at the same point in the week | nothing |
| `smoothing` | Exponential smoothing with a weekly pattern | nothing |
| `regression` | Least squares on weekly pattern, season and trend | nothing |
| `boosting` | Gradient-boosted trees | `pip install "hospitools[boosting]"` |
| `prophet` | Prophet | `pip install "hospitools[prophet]"` |

`methods="all"` tries every method that is installed; `methods=["prophet"]`
uses one without a contest.

If running short costs more than having spare, say so. With `under_cost=3`
(one too few is three times as bad as one too many) methods are judged on that
cost, and the output gains a `plan` column: the figure to plan to.

### Beds

```python
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1, scale=0.5)
result = ht.beds(
    hospital.spells,
    group="ward_group",                # size beds for each of these
    split="admission_method",          # emergency and elective patients arrive differently
    period_start=hospital.start,
    period_end=hospital.end,
    scenarios=[
        ht.Scenario("3% more admissions", admissions=1.03),
        ht.Scenario("elderly care stays 10% shorter", stay=0.9, groups="Elderly care"),
    ],
)

print(result)
result.details["beds"]         # core and escalation beds for each group
result.details["scenarios"]    # beds saved by each scenario
```

Give it one row per inpatient stay, with the discharge left empty for patients
still in hospital. It learns admissions (rate, weekly pattern, season, surges)
and resamples the stays themselves, simulates midnight occupancy hundreds of
times, and reports **core beds** (enough on 85% of nights) and **escalation
beds** (enough on 95%) as whole numbers.

- `start_from="current"` starts from the patients in hospital now, for the
  next few weeks, instead of a planning year.
- A `Scenario` changes admissions, shortens stays, diverts flagged patients or
  caps long stays, for every group or some. Every scenario sees the same
  simulated arrivals, so the difference is the scenario and not chance.
- `refits=30` refits the model to reshuffled copies of the data to show how
  far the bed numbers could move. It is slower, and worth it before a decision.

## Charts

Every result draws its own chart with `result.plot()`.

```python
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1)
result = ht.forecast(hospital.ed_attendances, when="arrived", name="ED attendances", period_end=hospital.end)

result.plot()                      # a still picture (matplotlib), for a report or a slide
result.plot(backend="plotly")      # interactive: zoom, hover, click the legend to hide a line
result.plot(title="A&E next month", ylabel="patients", labels={"observed": "so far"})

# set it once for every chart, with your organisation's colours
ht.set_style(backend="plotly", primary="#005eb8", secondary="#ed8b00")
```

`plot()` hands back the matplotlib axes or the plotly figure, so anything else
can be changed in the usual way. Interactive charts need
`pip install "hospitools[interactive]"`.

## Use your own table

Every hospital names its columns differently, so tools ask for columns by name
and need only the few they use. Nothing else about your table matters.

```python
import pandas as pd
import hospitools as ht

stays = pd.DataFrame({
    "AdmDate": ["2026-01-01 09:00", "2026-01-02 14:30"],
    "DischDate": ["2026-01-03 11:00", None],          # empty = still in hospital
    "WardType": ["Surgical", "Medical"],
})

result = ht.occupancy(stays, start="AdmDate", end="DischDate", group="WardType", freq="h")
```

If your table should cover a set period, say when it starts with `period_start=`.
The tool then checks that patients already in a bed at that moment are in the
table. An extract selected on admission date leaves them out, which makes early
counts too low; the result tells you when that has happened and what to select
instead.

Problems are reported early and by name: a missing column, a value that is not a
date, or a discharge before its admission raises a `ColumnError` saying which
column and which rows.

## The synthetic hospital

`ht.synthetic.make_hospital()` returns linked tables generated from known
parameters:

- `hospital.ed_attendances`: one row per emergency department attendance.
- `hospital.spells`: one row per inpatient stay. Every emergency stay follows an
  attendance that ended in admission. The hospital is full from day one: stays
  already in progress at the start are included, with their earlier admission
  times, and patients still in hospital at the end have no discharge time.
- `hospital.truth`: the parameters everything was drawn from (demand, weekday
  and seasonal patterns, admission rates, length-of-stay distributions).

Because the truth is known, each tool is tested by checking that it recovers it.
Nothing in it is real patient data.

## Planned

Analysers (forecasting, association, classification, group comparison,
time-to-event) and simulators (beds, emergency department, theatre sessions,
waiting lists, clinics), all built on these foundations.

## Install

```
pip install hospitools            # core
pip install "hospitools[plot]"    # with charts
```

The version on PyPI is the first release (column mapping only). To use what is
described above before the next release, install from this repository:

```
pip install "git+https://github.com/jackcormacwright1/hospitools"
```

## Licence

MIT.
