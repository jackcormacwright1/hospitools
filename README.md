# hospitools

Analysis and simulation tools for hospital operations, in Python.

Give it your own table, say which columns to use, and get an answer with its
assumptions and checks attached. Four tools so far: bed occupancy, forecasting,
a bed simulator and group comparison.

**Status: alpha (0.3).** The tools work and are tested against a synthetic
hospital whose true numbers are known. The interface may still change.

A worked tour is in [examples/first_look.ipynb](examples/first_look.ipynb).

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
result.plot()              # the standard chart
result.to_excel("occupancy.xlsx")   # all of the above in one workbook
result.settings            # how it was run: version, date, arguments, columns used
```

Every tool returns the same kind of result object, so you read every answer the
same way.

## Tools so far

| Tool | Question it answers |
|---|---|
| `ht.occupancy` | How many beds were occupied, hour by hour or day by day? |
| `ht.forecast` | How many admissions, attendances or referrals should we expect next? |
| `ht.beds` | How many beds do we need, and what would change that? |
| `ht.compare` | Is this group different from that one, and by how much? |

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
  caps long stays, for every group or some, for good or between two dates
  (`starts=`, `ends=`). `Scenario.combine` puts several together. Every
  scenario keeps the baseline's simulated patients, adding or leaving out only
  the ones it changes, so the difference is the scenario and not chance.
- Each bed number comes with a range, from refitting the model to reshuffled
  copies of the data. It shows how far the answer could move because the data
  are one sample of what the hospital can do. `refits=0` skips it.
- So does each scenario's saving: "22 beds saved (21 to 23)", with the share
  of refits in which it saved at least `target_saving` beds, both as a plain
  count and centred on the main estimate. That range is for the saving
  itself, worked out by simulating each refit with and without the scenario
  on the same patients.

### Comparing groups

```python
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1)
spells = hospital.spells.dropna(subset=["discharged"])
spells = spells.assign(days=ht.length_of_stay(spells, "admitted", "discharged"))

result = ht.compare(spells, outcome="days", group="ward_group", reference="Medical")
print(result)
result.to_frame()      # each difference with its range
```

The answer is a size and a range ("4.8 days longer, somewhere between 4.5 and
5.2"), never a bare p-value. Numbers are compared by mean and median, with
ranges found by redrawing the data, which suits skewed amounts such as lengths
of stay. Yes/no columns are compared as shares. `adjust=["age",
"admission_method"]` gives both groups the same mix of patients first, which
removes much of a difference that is only casemix. It cannot remove all of it:
numbers are adjusted in five bands, and only for the columns you list.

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

Dates can be real dates, or text that leaves nothing to guess: `2026-04-03`,
`3 Apr 2026`, or `03/04/2026` when some other row in the column shows which
number is the day. If nothing does, the tool stops and tells you the one line
that converts it, instead of deciding for you whether that was 3 April or
4 March.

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

Simulators for the emergency department, theatre sessions, waiting lists and
clinics, and analysers for time-to-event and association. The plans are in
[dev/](dev/README.md), and changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Install

```
pip install hospitools                   # the tools (needs only numpy and pandas)
pip install "hospitools[plot]"           # with still charts (matplotlib)
pip install "hospitools[interactive]"    # with interactive charts (plotly)
pip install "hospitools[excel]"          # to save results as Excel workbooks
pip install "hospitools[forecast]"       # with the gradient boosting and Prophet forecast methods
```

For the newest code between releases:

```
pip install "git+https://github.com/jackcormacwright1/hospitools"
```

## Licence

MIT.
