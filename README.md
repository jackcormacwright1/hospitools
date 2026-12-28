# hospitools

Analysis and simulation tools for hospital operations, in Python.

Give it your own table, say which columns to use, and get an answer with its
assumptions and checks attached. Fourteen tools so far: bed occupancy,
forecasting, a bed simulator, group comparison, control charts, time-to-event
summaries, queueing formulas, an emergency department simulator, the effect of
a change, the chance of meeting a target, a report on whether a table is fit
to use, waiting lists from pathways or from counts, and theatre sessions.

**Status: alpha (0.8).** The tools work and are tested against a synthetic
hospital whose true numbers are known. The interface may still change.

A worked tour is in [examples/first_look.ipynb](examples/first_look.ipynb).
Once installed, the package can show you round itself:

```python
import hospitools as ht

ht.help()                      # one minute: what it answers, what table you need, when it will not work
ht.help("guide")               # each tool in detail; ht.help("beds") for one
ht.demo("hospitools-demo")     # writes both guides, seven tutorial notebooks and example data into a new folder
```

or, from a terminal, `python -m hospitools` and `python -m hospitools demo hospitools-demo`.

**Deciding whether it is for you?** Read
[START_HERE.md](src/hospitools/tutorials/START_HERE.md): the questions it
answers, the table you need to bring, and when it will not work. Then
[GUIDE.md](src/hospitools/tutorials/GUIDE.md) for each tool's inputs, outputs
and limits.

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
| `ht.spc` | Has anything really changed, or is this ordinary variation? |
| `ht.event_times` | How long does it take, counting the ones not finished yet? |
| `ht.queue` | What does queueing theory say about waits and the servers needed? |
| `ht.ed` | What would a change in staffing or demand do to time in the emergency department? |
| `ht.impact` | Did the change work, or would the number have moved anyway? |
| `ht.trajectory` | Will we hit the target by the date, and what would it take? |
| `ht.data_quality` | Is this table fit to use? |
| `ht.waiting_list` | Where will the waiting list be, who will have waited too long, and what activity reaches a target? |
| `ht.waiting_list_counts` | The same, from weekly counts and a snapshot of the list |
| `ht.sessions` | How many theatre sessions does the activity need, how likely are they to overrun, and which mixes of cases use the time best? |

### Occupancy against the beds there are

```python
result = ht.occupancy(hospital.spells, period_start=hospital.start, capacity=560, full_at=0.92)
result.headline["share of counts above 92%"]
```

`capacity` is one number, a number for each group (`{"Medical": 120, ...}`), or
a table with `from` dates for beds that open and close. The result adds the
percentage occupied, how much of the time occupancy was above `full_at`, the
longest run above it, and a check that fails if more patients were counted
than there were beds. `result.details` also holds the usual shape of a week:
the mean count by weekday, and by hour of each weekday with `freq="h"`.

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

#### Totals, known changes and groups

```python
result = ht.forecast(attendances, when="arrived", horizon=28,
                     changes=["2026-09-01"],     # the level stepped here: learn by how much
                     group="site")               # forecast each site as well as the whole
result.headline["forecast total range"]          # a range for the four weeks as a whole
result.details["by group"]
```

- The **total** over the period gets its own range, from how far the total
  was out in each backtest. It is far narrower than the daily ranges added up.
- **`changes`** as a list of past dates learns each step's size, so the old
  level stops pulling the forecast towards it. As a dictionary it states a
  change the history cannot show: `changes={"2027-02-01": -12}` is twelve
  fewer a day from February, applied as given and labelled as your assumption.
- **`group`** forecasts each value of a column over the same span, each by
  the method that did best for it, and checks that they add up to about the
  whole. The whole is forecast directly and is the figure to use for it.

#### Outside drivers

A forecast can use outside numbers that move the series, when you can supply
their future values: a temperature forecast, a planned number of clinics.

```python
# one row per day with a date column and one column per driver,
# covering the whole history and every day of the forecast
result = ht.forecast(attendances, when="arrived", horizon=14, drivers=weather, drivers_when="date")
result.details["drivers"]              # what each driver adds per unit, and whether it helped
result.details["driver values used"]   # the future values the forecast rests on
```

- The forecast is for the future values you gave, so changing them answers
  "what would we expect if...". If those values are themselves forecasts, their
  uncertainty is not in the interval.
- A driver has to earn its place: a check compares the backtest with and
  without the drivers, and fails if they did not help by a clear margin.
- Other checks fail when future values go beyond anything in the history, and
  when two drivers move together too closely to be told apart.
- **An effect is what has gone with a driver, not what changing it would
  cause.** That is a fair guide for weather. It is not for anything the
  hospital sets in response to demand, such as staffing: more staff are
  rostered when more patients are expected. Questions about what an
  intervention would do belong to a simulator.

hospitools does not fetch data. Where the driver values come from is up to
you. For weather, [Open-Meteo](https://open-meteo.com/) provides past weather
and forecasts in one format; its free service is for non-commercial use and
its data need attribution, so check its terms for your own use.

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
  of refits in which it saved at least `target_saving` beds. That range is for the saving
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

#### The daytime peak, and scenarios of uncertain size

```python
result = ht.beds(hospital.spells, group="ward_group", split="admission_method",
                 period_start=hospital.start, period_end=hospital.end, daytime=True,
                 scenarios=[ht.Scenario("shorter stays", stay=(0.85, 0.95))])
result.headline["core beds at the daytime peak"]
```

- **`daytime=True`** adds the beds needed at the busiest hour. The simulation
  still runs at midnight; the rise to each day's peak is taken from the
  admission and discharge times in the data and added. It needs real times:
  dates alone are refused, and discharge times that pile into one hour fail a
  check. Scenario savings are still counted at midnight.
- **A size given as a range** is drawn afresh in each refit, so the range for
  the saving includes not knowing how big the change will be. The main
  estimate uses the middle of the range.

### Has anything really changed?

```python
result = ht.spc(falls, when="fell_at", freq="W", better="lower")
result.plot()
```

`spc` draws an XmR control chart: the average, limits at 2.66 times the average
gap between neighbouring points, and four standard signals (a point outside the
limits, a shift, a trend, two of three close to a limit). It counts rows or
takes a value column, by day, whole week or whole month.

- `baseline=20` sets the limits from the first 20 points and judges the rest
  against them. `changes=["2026-04-01"]` gives each side of a known change its
  own average and limits.
- `better="lower"` or `"higher"` labels each signal an improvement or a concern.
- `denominator="bed_days", per=1000` charts a rate. `chart="changes"` charts
  the movement since the point before, for a number that drifts by nature.
- Checks fail when the limits rest on too few points, when daily points carry
  a weekly pattern, when counts are too small for this kind of chart, and when
  neighbouring points are too alike (a number that drifts, such as a waiting
  list size, needs `chart="changes"`).

### How long does it take?

```python
result = ht.event_times(referrals, start="referred", end="first_seen", group="specialty",
                        unit="weeks", at=[18, 52], period_end="2026-12-01")
result.details["summary"]      # median, quartiles and the share waiting longer than 18 and 52 weeks
```

The usual shortcut is to drop the rows with no end and average the rest. That
is too short, because the ones still waiting are mostly the long ones.
`event_times` uses every row (the Kaplan-Meier method), gives ranges, and says
so when fewer than half have finished and no median can honestly be given.

### What does queueing theory say?

```python
ht.queue(arrivals=6, service=1/3, servers=3, within=0.25, target=0.9)   # per hour, hours
ht.queue(arrivals=40, service=4.2, target=0.95)                          # per day, days: how many beds?
```

Erlang's formulas: the chance of waiting, the mean wait, the share served
within a limit, the chance of being turned away where nobody can wait, and the
fewest servers that meet a target. It assumes a steady arrival rate, which is
rarely true of a hospital, and says so. Use it for a first answer and as a
check on anything more elaborate.

### What would one more clinician do?

```python
result = ht.ed(
    attendances, start="arrived", end="departed", seen="first_seen",
    staff=[4] * 8 + [8] * 4 + [10] * 8 + [7] * 4,      # clinicians on duty, by hour from midnight
    scenarios=[ht.Scenario("one more clinician", staff=1),
               ht.Scenario("one more, 4pm to midnight", staff=[0] * 16 + [1] * 8),
               ht.Scenario("5 to 10% more arrivals", admissions=(1.05, 1.10))],
)
result.details["compared"]     # each scenario beside the baseline, with ranges
result.details["capacity"]     # patients an hour the department can see, learned hour by hour
result.details["fit"]          # the simulated times beside the ones in your table
```

A patient-by-patient simulation. Patients arrive as they did in your table,
wait in order for a clinician on duty, are seen, and then spend whatever time
is left in your table's figures on things that need no clinician. The
baseline therefore matches your department, and a scenario changes only the
queue for a clinician.

**Capacity is learned from the first-seen time.** While patients are
waiting, every clinician is busy, so the rate at which patients are picked up
then is the department's capacity. With your rota that gives how many
patients an hour one clinician sees, and so what one more adds. With no rota,
give rough `minutes` instead, or use `Scenario(capacity=1.1)` for a tenth
more capacity. Checks compare the simulated wait to be seen with the recorded
one, the rota with the capacity measured hour by hour, and the two ways of
measuring capacity with each other.

**Without a first-seen time** you give both the rota and the clinician
`minutes` per patient, and the answer leans on both;
`.details["if the minutes were different"]` shows how far. A wait for a
cubicle, a scan or a bed is not shortened by more clinicians either way, and
a new clinician is taken to work at the same rate as those already there.

`ht.synthetic.make_ed()` makes a department whose waits come from a real
queue, simulated by different code, so the simulator is tested against the
true effect of a change in staffing.

### Did the change work?

```python
two_years = ht.synthetic.make_hospital(seed=1, days=730)
result = ht.impact(two_years.ed_attendances, when="arrived", change="2026-11-02", period_end=two_years.end)
result.headline["difference per week"], result.headline["difference range"]
result.details["placebo tests"]      # the same sum at earlier dates, where the answer should be nothing
```

One model is fitted to the whole series: its weekly pattern, its season, a
trend where there are two years to show one, and a single step at the date.
The step is the answer. The level is also allowed to wander, by an amount
learned from the data, so a series that drifts of its own accord (a list size,
a slowly shifting demand) gets the wide range it deserves and is not read as a
change. `drivers=` takes a comparator the change did not reach, such as the
same measure at another site. The difference is everything that was different
after the date; nothing can separate two things that began together.

### Will we hit the target?

```python
seen = hospital.ed_attendances.assign(in_time=lambda t: (t["departed"] - t["arrived"]).dt.total_seconds() <= 4 * 3600)
result = ht.trajectory(seen, when="arrived", value="in_time", how="mean", window=4,
                       target=0.56, by="2026-06-14", direction="at least", period_end=hospital.end)
result.headline["chance of meeting the target"]
result.headline["change needed per week"]
```

The series is forecast to the date. How sure that forecast is comes from
forecasts of the same length made from earlier dates and compared with what
then happened, so the chance is as cautious as the history warrants. Beside it:
the gap from the recent level, the change needed each week, and the biggest
move of that kind the history has shown over the same length of time. The
forecast is the present course. It is not the chance of success if a plan is
delivered.

### Is this table fit to use?

```python
report = ht.data_quality(hospital.spells, start="admitted", end="discharged", id="spell_id",
                         group="ward_group", period_end=hospital.end)
report.to_frame()      # one row per check: passed, rows affected, what it would do to an answer
```

Each tool stops at the first thing it cannot work with, so a table with five
faults is met one refusal at a time. This looks for all of them at once and
refuses nothing: unreadable dates, ends before starts, ends never recorded,
dates with no time mixed in with real times, copied rows, one person in two
places at once, thin weeks, and a group spelt two ways or renamed part-way.

### Where will the waiting list be?

```python
made = ht.synthetic.make_waiting_list(seed=1)        # a list made patient by patient, with known rates
result = ht.waiting_list(made.pathways, start="joined", clock_start="clock_start", end="ended",
                         outcome="outcome", treated="treated", priority="priority", group="specialty",
                         over=52, target=0, by="2028-03-31", period_end=made.end)
result.headline["waited 52 weeks or more now"]
result.headline["chance of meeting the target as now"]
result.headline["treatments per week needed"]        # to have nobody over 52 weeks by the date, 8 times in 10
result.details["treatment order"]                    # how likely someone is to be treated at each length of wait
result.details["approaching thresholds"]             # already over, and crossing within 4 and 13 weeks
```

One row per pathway: when it joined this list, when it left (empty if still
waiting), how it ended, and when the wait began if that was before it joined.
The list is rolled forward a week at a time by weeks waited. How many are
treated in a week and who is picked are kept apart. Who is picked is learned
from the history as the chance of treatment at each length of wait, among
those then waiting, so a list that has changed shape is still read correctly;
and a change in who is picked never changes how many are treated.

```python
from hospitools import Scenario

result = ht.waiting_list(made.pathways, start="joined", clock_start="clock_start", end="ended",
                         outcome="outcome", treated="treated", priority="priority", period_end=made.end,
                         scenarios=[Scenario("a tenth more", treatments=1.1),
                                    Scenario("longest first", order="longest first"),
                                    Scenario("check the list", validation=0.05)])
result.details["scenarios"]
```

Two more columns, if the extract has them. `booked="tci_date"`: someone
waiting with a date still to come is treated in the week it falls in, uses
one of that week's treatments, and is in nobody else's draw
(`booked_in_activity=False` treats them on top of the week's activity
instead). `available_from="earliest_date"`: until the week that date falls
in, the pathway waits and is counted but cannot be treated.

With no row per pathway, weekly counts and the list as it stands will do:

```python
weekly = pd.DataFrame({"week": pd.date_range("2026-01-05", periods=26, freq="7D"), "joined": 40, "treated": 38})
now = pd.DataFrame({"weeks": range(30), "people": [40] * 10 + [20] * 20})   # how many have waited each number of weeks
result = ht.waiting_list_counts(weekly, when="week", additions="joined", treatments="treated",
                                snapshot=now, weeks_waited="weeks", waiting="people",
                                over=26, target=0, by="2026-12-31")
```

Counts cannot show who was treated, so treatment is taken to be longest
first, and the forecast of long waits is the fewest that activity could
leave: a floor, not an expectation. The size of the list does not depend on
the order.

Thresholds are whatever you ask for (`thresholds=[18, 52]` by default): no
national standard is built in, and a clock that pauses or restarts has to be
worked out in your dates first. The forecast carries on the level of the weeks
it learned from, with no season in it. See `ht.help("waiting_list")` for what
it will not do.

### From a waiting list to a theatre plan

Six questions an analyst is asked in a row, each answer feeding the next:
how many will be waiting, how many treatments that needs, how many are
already booked, how many sessions the rest takes, how likely those are to
overrun, and which mixes of cases use the time best. The first three are
`waiting_list`; the last three are `sessions`.

```python
plan = ht.waiting_list(pathways, start="joined", end="ended", outcome="outcome", treated="treated",
                       booked="tci_date", target=900, by="2027-10-04", period_end="2027-04-05")
plan.headline["treatments per week needed"]            # 2. in total
plan.headline["already booked per week"]               # 3. of which already in the diary
remaining = plan.headline["unbooked treatments per week needed"]

theatres = ht.synthetic.make_theatres(seed=1)          # one row per case, made up, with known durations
theatre = ht.sessions(theatres.cases, session="session_id", start="case_start", end="case_end",
                      session_start="session_start", session_end="session_end", procedure="procedure",
                      needed=remaining, risk=0.2)
theatre.headline["sessions per week needed, booked to the rule"]   # 4.
theatre.details["booking rule"]                        # 5. the chance of overrun for each amount of time left free
theatre.details["booking guide"]                       # 6. the mixes of cases that fill a session at that risk
```

One row per case: which session it was on, when it started and ended, and
when the session was planned to start and end. A booked list is run many
times on what cases of each procedure really took, the gaps that really
passed between cases and how late lists really started; the share of runs
that end late is its chance of overrun. `details["replay"]` runs the lists
as they were really booked and puts the share expected to overrun beside the
share that did, which is the test of whether those chances can be believed.

With one row per booking and a column saying what became of it
(`outcome="outcome", completed="done", absent="did not attend"`), how often
a booking does not go ahead is learned and booked for. Each way of booking,
with or without an extra case, is then shown with the cases it books and
completes, its chance of overrun, and the minutes over and unused.
`late_finish=False` applies a stopping rule: a case put off is booked first into the next session, so the same work is done in more sessions;
`overrun_cost`, `unused_cost` and `session_cost` price each way of booking,
and nothing is priced unless you give them. A table of completed cases alone
cannot show absences: every booked case is then taken to happen, unless you
give `absent_rate` as an assumption.

It says which mixes of procedures fit, not which patients to book.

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

By default the hospital is tidy: demand follows its pattern with nothing but
chance on top, and every row is recorded properly. Two options make it less
so, for seeing how a tool copes and for practice on something closer to a real
extract:

```python
rough = ht.synthetic.make_hospital(seed=1, noise=0.5)    # demand wanders, two outbreaks, one step in the level
untidy = ht.synthetic.make_hospital(seed=1, mess=0.5)    # copied rows, lost discharges, a ward renamed, a thin week
rough.truth["noise"]       # what was added, day by day
untidy.faults              # what was planted, and in how many rows
```

Leave both at 0 to test whether a tool finds the right answer: only then is
the right answer known.

## Planned

Cancellations on the day and clinics next, then a written report
from any result and a local app for people who do not use Python. The plans are in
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
