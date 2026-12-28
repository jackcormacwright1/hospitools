"""Build the tutorial notebooks.

Run from the top of the repository after changing a tool:

    python dev/build_notebooks.py

Tutorials are written without their outputs to ``src/hospitools/tutorials``,
which is what ``hospitools.demo()`` copies out for a user. The first one is
also run and saved, with its charts, to ``examples/first_look.ipynb`` so that
it can be read on GitHub.
"""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
notebooks = {}


def start(name):
    global nb
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebooks[name] = nb


def md(text):
    nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    nb.cells.append(nbf.v4.new_code_cell(text.strip()))


# ---- 1. a first look --------------------------------------------------------------------------

start("01_first_look.ipynb")
md("""
# A first look at hospitools

Four questions an analyst gets asked, answered on a synthetic hospital:

1. How full were we?
2. What is coming through the front door?
3. How many beds do we need, and what would change that?
4. Is this group different from that one?

Nothing here is real patient data. The hospital is generated from known numbers
(`hospital.truth`), so every answer can be checked against what is true.
""")
code("""
%matplotlib inline
import pandas as pd
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1, days=730)
hospital
""")
md("""
The hospital comes as two tables. To use your own data, pass your own table and
say which columns to use: `ht.occupancy(my_table, start="AdmissionDate", end="DischargeDate")`.
""")
code("hospital.spells.head()")
code("hospital.ed_attendances.head()")
md("""
## Every tool answers in the same shape

Whatever you run, you get a result with the same parts:

| Part | What it holds |
|---|---|
| `print(result)` | the headline numbers and whether the checks passed |
| `result.to_frame()` | the full output as a table |
| `result.assumptions` | what the tool assumed, in plain words |
| `result.diagnostics()` | what it checked, and what to do about anything that failed |
| `result.details` | extra tables |
| `result.plot()` | the standard chart |
""")
md("## 1. How full were we?")
code("""
occupancy = ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start)
print(occupancy)
occupancy.plot();
""")
md("""
The table holds stays that were already in progress on the first day, so the
hospital is full from day one. `period_start` tells the tool that. Without it,
the tool cannot know whether the early days are quiet or just missing their
long-stay patients, and it says so:
""")
code("""
only_new = hospital.spells[hospital.spells["admitted"] >= hospital.start]
ht.occupancy(only_new, period_start=hospital.start).diagnostics()
""")
md("""
## 2. What is coming through the front door?

`forecast` tries several methods, tests each on stretches of history it was not
shown, and uses the one that did best (or a simpler one that did nearly as well).
""")
code("""
attendances = ht.forecast(
    hospital.ed_attendances,
    when="arrived",
    name="ED attendances",
    holidays="england",
    period_end=hospital.end,
)
print(attendances)
attendances.plot();
""")
code("attendances.details['backtest'].round(2)")
code("attendances.details['holidays']")
md("The assumptions are part of the answer. They are written to be pasted into a report:")
code("""
for line in attendances.assumptions:
    print("-", line)
""")
md("""
### When running short costs more than having spare

Staffing to the central forecast means being short half the time. `under_cost=3`
says one too few is three times as bad as one too many, and adds a `plan` column
set high enough that falling short happens about a quarter of the time.
""")
code("""
planning = ht.forecast(
    hospital.ed_attendances, when="arrived", name="ED attendances",
    holidays="england", under_cost=3, period_end=hospital.end,
)
planning.plot(labels={"plan to": "staff for"});
""")
md("""
### Not only counts

Anything that can be laid out by hour, day or week can be forecast. Beds
occupied are a level, so they are averaged within the day, not added up:
""")
code("""
daily_beds = ht.occupancy(hospital.spells, period_start=hospital.start).to_frame()
ht.forecast(daily_beds, when="time", value="occupied", how="mean", name="beds occupied", horizon=14)
""")
md("""
## 3. How many beds do we need?

`beds` learns how patients arrive and how long they stay, simulates the year
ahead a few hundred times, and reads the bed numbers off the result: **core**
beds are enough on 85% of nights, **escalation** beds on 95%.
""")
code("""
beds = ht.beds(
    hospital.spells,
    group="ward_group",
    split="admission_method",
    period_start=hospital.start,
    period_end=hospital.end,
    target_saving=10,
    scenarios=[
        ht.Scenario("3% more admissions", admissions=1.03),
        ht.Scenario("stays 10% shorter", stay=0.9),
        ht.Scenario("elderly care stays 10% shorter", stay=0.9, groups="Elderly care"),
        ht.Scenario("stays of 21+ nights cut to 21", long_stay=(21, 21, 1.0)),
        ht.Scenario.combine(
            "growth, then shorter stays from October",
            ht.Scenario("growth", admissions=1.03),
            ht.Scenario("shorter stays", stay=0.9, starts="2027-10-01"),
        ),
    ],
)
print(beds)
beds.plot();
""")
md("""
The two ranges come from refitting the whole model to reshuffled copies of the
data. They show how far the answer could move because one year of data is one
sample of what the hospital can do, which usually matters more than simulation
noise. `refits=0` turns them off and is faster.
""")
code("beds.details['ranges']")
md("""
Beds for each group. The groups' own numbers add up to more than the hospital
needs as a whole, because the groups are not all busy on the same night.
""")
code("beds.details['beds']")
md("""
What each scenario saves, for the hospital as a whole. Each saving has a range
of its own: on every refit the hospital is simulated with and without the
scenario on the same random numbers, so the range is for the saving itself.
The last column says in what share of the refits the scenario saved at least
ten beds (`target_saving=10`), which is the figure to take to an investment
decision.
""")
code("""
saved = beds.details["scenarios"]
saved[saved["group"] == "all"][["scenario", "core beds", "core beds saved", "core beds saved low", "core beds saved high", "refits saving at least 10 core beds"]]
""")
md("""
### The next four weeks

`start_from="current"` begins with the patients in hospital when the data end,
instead of a typical day. The first nights are nearly known, and the range opens
out from there.
""")
code("""
next_month = ht.beds(
    hospital.spells, split="admission_method", start_from="current", horizon=28,
    period_start=hospital.start, period_end=hospital.end,
)
next_month.plot(title="Beds occupied over the next four weeks");
""")
md("""
## 4. Is this group different from that one?

`compare` gives the size of a difference and a range for it. A difference is
called clear when the range does not include zero.
""")
code("""
emergency = hospital.spells.dropna(subset=["discharged"])
emergency = emergency[emergency["admission_method"] == "emergency"]
emergency = emergency.assign(days=ht.length_of_stay(emergency, "admitted", "discharged"))

stays = ht.compare(emergency, outcome="days", group="ward_group", reference="Medical")
print(stays)
stays.to_frame().round(2)
""")
code("stays.plot();")
md("A yes/no outcome is compared as a share. Here, how often each acuity level is admitted, against acuity 3:")
code("""
admitted = ht.compare(hospital.ed_attendances, outcome="admitted", group="acuity", reference=3)
admitted.to_frame().round(3)
""")
md("""
## Did the tools get it right?

Because the hospital is synthetic, the true numbers are known:
""")
code("""
truth = hospital.truth
medians = truth["los_median_days"]
found = stays.to_frame().set_index(["group", "measure"])
pd.DataFrame({
    "what": ["Elderly care stays longer than Medical (median days)", "Acuity 2 admitted more often than acuity 3", "A bank holiday changes ED attendances by (%)"],
    "true": [medians[("emergency", "Elderly care")] - medians[("emergency", "Medical")],
             truth["ed_admit_probability_by_acuity"][2] - truth["ed_admit_probability_by_acuity"][3],
             100 * (truth["ed_bank_holiday_multiplier"] - 1)],
    "found": [found.loc[("Elderly care", "median"), "difference"],
              admitted.to_frame().set_index("group").loc[2, "difference"],
              attendances.details["holidays"].set_index("holiday").loc["bank holiday", "effect"]],
}).round(2)
""")
md("""
## Taking a result elsewhere

`result.to_excel("beds.xlsx")` saves the whole result as a workbook: the
headline, the full table, the assumptions, the checks, how it was run and
every detail table, each on its own sheet, so the numbers never travel without
what they rest on. The same record of how a result was run is in
`result.settings`:
""")
code("pd.Series(beds.settings)")
md("""
## Charts your way

```python
result.plot(backend="plotly")                                  # interactive: zoom, hover, hide lines
result.plot(title="...", ylabel="...", labels={"observed": "so far"})
ht.set_style(backend="plotly", primary="#005eb8", secondary="#ed8b00")   # once, for every chart
```
""")
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

# ---- 2. your own table ------------------------------------------------------------------------

start("02_your_own_table.ipynb")
md("""
# Using your own table

Every tool takes an ordinary table and asks which columns to use. Nothing has
to be renamed or reshaped first. This notebook uses the two CSV files in the
`data` folder next to it, which were written by `hospitools.demo()`. They are
synthetic: no real patient is in them.

Swap in a file of your own at any point.
""")
code("""
%matplotlib inline
import pandas as pd
import hospitools as ht

stays = pd.read_csv("data/stays.csv")
stays.head()
""")
md("""
## Say which columns to use

The table has its own column names. Pass them by what they are used as:
""")
code("""
full = ht.occupancy(stays, start="admitted", end="discharged", group="ward_group", period_start="2025-01-01")
full
""")
md("""
Dates read from a CSV arrive as text. The tools read them, and are strict about
it: a column that could be day-first or month-first is refused, not guessed.
The message says what to do.
""")
code("""
unclear = pd.DataFrame({"admitted": ["03/04/2026", "05/06/2026"], "discharged": ["04/04/2026", "07/06/2026"]})
try:
    ht.occupancy(unclear, start="admitted", end="discharged")
except ht.ColumnError as problem:
    print(problem)
""")
md("""
## What a table needs

| Tool | One row per | Columns it asks for |
|---|---|---|
| `occupancy` | stay | start, end (empty if still in), optionally a group |
| `beds` | stay | start, end, optionally a group and a split such as emergency or elective |
| `forecast` | event, or measurement | a date, optionally a value |
| `spc` | event, or measurement | a date, optionally a value |
| `event_times` | stay, wait or pathway | start, end (empty if not finished) |
| `compare` | anything | an outcome and a group |
| `queue` | (no table) | an arrival rate and a time taken |

Two things matter more than any other:

- **Keep the rows that have not finished.** Patients still in hospital, and
  waits still going on, are mostly the long ones. Leave their end empty.
- **Say when the extract was taken** (`period_end=`) and, for occupancy, when
  it starts (`period_start=`). Select stays that *overlap* the period, not
  stays that were admitted in it, or the first weeks will look empty.
""")
md("""
## Read the checks before the answer

Every result says what it checked. A failed check is the tool telling you the
answer may be wrong, and why.
""")
code("""
admitted_in_period = stays[pd.to_datetime(stays["admitted"]) >= "2025-03-01"]
short = ht.occupancy(admitted_in_period, start="admitted", end="discharged", period_start="2025-03-01")
short.diagnostics()
""")
md("""
## Take it away

A result is a table, a chart and a workbook:
""")
code("""
full.to_frame().head()
""")
code("""
full.plot();
""")
md("""
```python
full.to_excel("occupancy.xlsx")     # every part of the result, one sheet each, with how it was made
pd.Series(full.settings)            # the arguments, versions and columns used
```

Run `ht.help()` for the list of tools, and `help(ht.beds)` for any one of them.
""")

# ---- 3. the rest of the kit -------------------------------------------------------------------

start("03_more_tools.ipynb")
md("""
# The rest of the kit

Five more questions, each answered in a few lines.
""")
code("""
%matplotlib inline
import numpy as np
import pandas as pd
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1, days=365, scale=0.5)
stays = hospital.spells
""")
md("""
## Has anything really changed?

Every number moves from week to week. `spc` works out how far this one usually
moves and marks the weeks that ordinary variation does not explain.
""")
code("""
weekly = ht.spc(hospital.ed_attendances, when="arrived", freq="W", period_end=hospital.end, name="ED attendances a week")
weekly.plot();
weekly
""")
md("""
The seasonal wave in this hospital shows up as shifts: weeks in a row above
or below the year's average. That is the chart working, and one of its checks
fails to say the same thing another way: neighbouring weeks are too alike for
the limits to mean much. Whether a shift is news depends on whether you
expected it.

If you know the date something changed, pass it in `changes=` and each side
gets its own average and limits. `better="lower"` labels each signal as an
improvement or a concern.
""")
md("""
## How long does it take, counting the ones not finished yet?

The shortcut is to average the finished stays. That is too short, because the
patients still in hospital are mostly the long stayers. `event_times` uses
every row.
""")
code("""
lengths = ht.event_times(stays, start="admitted", end="discharged", group="ward_group", at=[7, 21], period_end=hospital.end)
lengths.details["summary"].round(2)
""")
code("lengths.plot();")
md("""
## How full were we, against the beds we have?

Give `occupancy` the beds there are and it adds percentages and how much of
the time the hospital was full. Capacity can be one number, a number for each
group, or a table with dates for beds that open and close.
""")
code("""
beds_we_have = pd.DataFrame({
    "from": [None, "2025-10-01"],      # 280 beds, then 300 from October
    "capacity": [280, 300],
})
full = ht.occupancy(stays, period_start=hospital.start, capacity=beds_we_have, full_at=0.92)
full
""")
md("""
## What does queueing theory say?

Before simulating anything, `queue` gives the textbook answer: six patients an
hour, twenty minutes each, three clinicians.
""")
code("""
ht.queue(arrivals=6, service=1/3, servers=3, within=0.25, target=0.9)
""")
md("""
Leave `servers` out to be told how many the target needs. Read its
assumptions: it assumes a steady arrival rate, which no emergency department
has. It is a first answer and a check on anything more elaborate.
""")
md("""
## What would we expect if...?

`forecast` can take outside numbers that move the series, as long as you can
supply their future values: a temperature forecast, a planned number of
clinics. Here the temperature is made up, to show the shape of the table.
""")
code("""
days = pd.date_range(hospital.start, periods=365 + 28, freq="D")
rng = np.random.default_rng(1)
weather = pd.DataFrame({"arrived": days, "temperature": 11 - 7 * np.cos(2 * np.pi * days.day_of_year / 365) + rng.normal(0, 3, len(days))})

with_weather = ht.forecast(hospital.ed_attendances, when="arrived", horizon=28, period_end=hospital.end,
                           drivers=weather, name="ED attendances")
with_weather.details["drivers"].T
""")
code("with_weather.diagnostics()")
md("""
The made-up temperature has nothing to do with these attendances, yet it may
pass the check "the drivers improve the forecast". It follows the time of
year, and so do attendances, so with one year of history it stands in for the
season. The result's assumptions say exactly this. The check makes a driver
earn its place in a backtest; it cannot tell you why it earned it.

The drivers table needs one row per day covering the whole history **and**
every day of the forecast. Where the future values come from is up to you.
For weather, [Open-Meteo](https://open-meteo.com/) offers past weather and
forecasts in the same format; its free service is for non-commercial use and
asks for attribution, so check its terms for your use.

A driver's effect is what has gone with it in the past. For weather that is a
fair guide. For something the hospital sets in response to demand, such as
staffing, it is not: read the result's assumptions before using it to ask
"what if we add a member of staff".
""")


# ---- 4. the emergency department ----------------------------------------------------------------

start("04_emergency_department.ipynb")
md("""
# What would one more clinician do?

`ed` simulates an emergency department patient by patient: they arrive, wait
for a clinician, are seen, and then spend more time in the department. It
answers what a change in staffing or in demand would do to time in the
department.

The example department is made up, and its waits come from a real queue, so
the true effect of a change is known.
""")
code("""
%matplotlib inline
import pandas as pd
import hospitools as ht

department = ht.synthetic.make_ed(seed=1, days=84, scale=0.5)
attendances = department.attendances
attendances.head()
""")
md("""
## Capacity is learned from when patients were first seen

While patients are waiting, every clinician is busy. So the rate at which
patients are picked up then is what the department can manage: its capacity,
in patients an hour. That needs the time each patient was first seen, which
most departments record.

With the rota as well, capacity becomes one number: how many patients an hour
one clinician sees. That is what tells you what one more would add.
""")
code("""
print("on duty, by hour from midnight:", department.staff)

result = ht.ed(
    attendances, start="arrived", end="departed", seen="seen", group="stream",
    staff=department.staff,
    scenarios=[
        ht.Scenario("one more clinician", staff=1),
        ht.Scenario("one more, 4pm to midnight", staff=[0] * 16 + [1] * 8),
        ht.Scenario("5 to 10% more arrivals", admissions=(1.05, 1.10)),
    ],
)
result
""")
md("""
The department was made with clinicians taking about 36 minutes a patient.
Nobody told the tool that: compare `clinician minutes for each patient, from
the rota` above.
""")
code("""
result.details["capacity"][["hour", "patients an hour when busy", "hours of queue it rests on",
                            "clinicians", "patients an hour", "clinician minutes for each patient"]].round(1)
""")
md("""
## Check it before believing it

The simulated wait to be seen should match the recorded one, hour by hour;
the rota should fit the capacity measured; and the simulated department
should be the one in the table.
""")
code("result.diagnostics()")
code("result.details['fit'].round(2)")
md("""
## What each change does

Every scenario is run on the same simulated patients as the baseline, so the
difference is the scenario's doing and not chance. The ranges come from
repeating everything on reshuffled copies of the table.
""")
code("""
columns = ["scenario", "share leaving within 4 hours", "change in share leaving within 4 hours",
           "change in share leaving within 4 hours low", "change in share leaving within 4 hours high",
           "mean wait (minutes)", "change in mean wait (minutes)"]
result.details["compared"][columns].round(3)
""")
code("result.plot();")
md("""
## If you have no rota

Give rough clinician minutes per patient instead. Capacity is then used hour
by hour as measured, and the minutes only set how many clinicians it is
shared among. Or ask about capacity directly: `Scenario(capacity=1.1)` is a
tenth more patients seen an hour, whoever provides it.
""")
code("""
no_rota = ht.ed(
    attendances, seen="seen", minutes=35, refits=0,
    scenarios=[ht.Scenario("one more clinician", staff=1), ht.Scenario("a tenth more capacity", capacity=1.1)],
)
no_rota.details["compared"][["scenario", "mean wait (minutes)", "change in mean wait (minutes)"]].round(1)
""")
code("no_rota.details['if the headcount were different'].round(3)")
md("""
## If you have no first-seen time

Then both the rota and the minutes are needed, and the answer leans on the
minutes: `.details["if the minutes were different"]` shows how far.
""")
code("""
without = ht.ed(
    attendances, group="stream", staff=department.staff, minutes=department.minutes, refits=0,
    scenarios=[ht.Scenario("one more clinician", staff=1)],
)
without.details["if the minutes were different"].round(3)
""")
md("""
## What it does not do

Read `result.assumptions`. The ones that matter most: patients are seen in
order of arrival; everything after first being seen stays the same in every
scenario, so a wait for a scan or a bed is not shortened by more clinicians;
a new clinician is taken to work at the same rate as those already there;
and the department is simulated as it was over the days in the table, with
no growth and no winter added.
""")
code("""
for line in result.assumptions:
    print("-", line)
""")


# ---- 5. did it work, will we get there, and is the table any good ------------------------------

start("05_change_and_targets.ipynb")
md("""
# Did it work, will we get there, and is the table any good?

Three questions that come round every month. Each takes one call.
""")
code("""
%matplotlib inline
import numpy as np
import pandas as pd
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1, days=730, scale=0.5)
attendances = hospital.ed_attendances
""")
md("""
## Is this table fit to use?

Start here with any new extract. Each tool stops at the first thing it cannot
work with, so a table with five faults is met one refusal at a time.
`data_quality` looks for all of them at once. It refuses nothing and changes
nothing.

The synthetic hospital is tidy, so to have something to find, ask for an
untidy one. `mess` plants the faults real extracts have and lists what it
planted.
""")
code("""
untidy = ht.synthetic.make_hospital(seed=1, days=365, scale=0.5, mess=0.5)
untidy.faults
""")
code("""
report = ht.data_quality(untidy.spells, start="admitted", end="discharged", id="spell_id",
                         group="ward_group", period_end=untidy.end)
report
""")
md("""
Every planted fault is there. The table says how many rows each one touches
and what it would do to an answer.
""")
code("""
pd.set_option("display.max_colwidth", 200)
report.to_frame().query("not passed")[["check", "rows", "what it means"]]
""")
md("""
A missing week shows best as a picture. This is the attendance table, where
most of one week was dropped.
""")
code("""
ht.data_quality(untidy.ed_attendances, start="arrived", period_end=untidy.end).plot();
""")
md("""
## Did the change work?

Suppose a same-day unit opened on 2 November 2026 and took one in ten of the
patients who would have come to the emergency department. Here that is done
by removing one attendance in ten from that date, so the true answer is known:
ten per cent fewer.
""")
code("""
opened = pd.Timestamp("2026-11-02")
rng = np.random.default_rng(0)
after_opening = attendances[(attendances["arrived"] < opened) | (rng.random(len(attendances)) < 0.9)]

result = ht.impact(after_opening, when="arrived", change=opened, holidays="england",
                   period_end=hospital.end, name="ED attendances")
result
""")
code("result.plot();")
md("""
One model is fitted to the whole series: its weekly pattern, its season, and
one step at the date. The step is the answer, about ten per cent fewer, with a
range.

Two things in the result are worth reading every time.

**How much the level wanders.** A series that keeps to its pattern says a lot
about where it would have been. One that drifts of its own accord, as a
waiting list or a slowly shifting demand does, says much less, because it
would have moved anyway. The tool learns which kind it has and widens the
range to suit. This hospital is close to the first kind. Ask for a less
regular one and the range grows.
""")
code("""
rough = ht.synthetic.make_hospital(seed=1, days=730, scale=0.5, noise=0.6)
keep = (rough.ed_attendances["arrived"] < opened) | (rng.random(len(rough.ed_attendances)) < 0.9)
wandering = ht.impact(rough.ed_attendances[keep], when="arrived", change=opened, holidays="england",
                      period_end=rough.end, name="ED attendances")
rows = ["difference per week", "difference range", "difference as % of expected", "level wanders each week by"]
pd.DataFrame({"tidy hospital": result.headline, "irregular hospital": wandering.headline}).loc[rows]
""")
md("""
**The placebo tests.** The same sum is run at earlier dates, on the history
before the change, where the answer should be nothing. If those come out as
clear differences, the method finds changes that were not there on this
series, and a check fails.
""")
code("""
result.details["placebo tests"].round({"difference per week": 1, "lower": 1, "upper": 1})
""")
md("""
What the tool cannot do is say why. The difference is everything that was
different after the date. If something else began the same month, it is in
the figure too. `result.assumptions` says this in full.

## Will we hit the target?

Take the share of attendances that leave within four hours, and a target of
56% over the four weeks to 13 June 2027, about ten weeks after the data end.
""")
code("""
in_time = attendances.assign(in_time=lambda t: ((t["departed"] - t["arrived"]).dt.total_seconds() <= 4 * 3600).astype(int))
course = ht.trajectory(in_time, when="arrived", value="in_time", how="mean", window=4,
                       target=0.56, by="2027-06-13", direction="at least",
                       period_end=hospital.end, name="seen within four hours")
course
""")
code("course.plot();")
md("""
The chance is for the present course: the level the series is at, with its
weekly pattern and season, and nothing in it that has not started. It comes
from forecasts of the same length made at earlier dates and compared with what
then happened, so with little history it stays close to evens.

The other figures are for the conversation that follows. The gap is what has
to be found. The change needed per week is the pace. The biggest move of that
kind in the history says whether the service has ever improved that fast.

`direction` has no default. For a share seen in time, good is `"at least"`.
For a list size or a count of long waits, it is `"at most"`.
""")
code("""
for line in course.assumptions[:4]:
    print("-", line)
""")


# ---- 6. waiting lists -----------------------------------------------------------------------------

start("06_waiting_lists.ipynb")
md("""
# Waiting lists

Where will the list be, who on it will have waited too long, and what
activity would bring it to a target?

The table is one row per pathway: everyone waiting now, and everyone who left
in the weeks to learn from. This one is made up, patient by patient, from
known rates.
""")
code("""
%matplotlib inline
import pandas as pd
import hospitools as ht
from hospitools import Scenario

made = ht.synthetic.make_waiting_list(seed=1, scale=0.5)
made.pathways.tail()
""")
md("""
Four columns do the work.

| Column here | What it is |
|---|---|
| `joined` | when the pathway joined this list |
| `clock_start` | when the wait began, if that was earlier. Time waited is counted from here |
| `ended` | when it left the list. Empty means still waiting |
| `outcome` | how it ended. You say which values mean treated; any other ending is a removal |

`period_end` is the date of the extract. Give it: everyone with no end is
counted as waiting on that day.
""")
code("""
columns = dict(start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated",
               priority="priority", group="specialty", period_end=made.end)

result = ht.waiting_list(made.pathways, **columns)
print(result)
result.plot();
""")
md("""
## Who is about to cross a threshold

Everyone already over, and everyone who will cross in the next 4 and 13 weeks
if they are not treated first. `thresholds=[18, 52]` is only the default: ask
for whichever lengths of wait you report.
""")
code("""
result.details["approaching thresholds"]
""")
md("""
## The order patients are really treated in

Nobody is told the order. It is read from the history: of the people waiting
at each length of wait, what share were treated in a week? Urgent patients
are picked several times as often as the list as a whole, and routine
patients more often the longer they have waited.

The forecast keeps two things apart: **how many** are treated in a week, and
**who** is picked. Changing who is picked never changes how many are treated.
""")
code("""
order = result.details["treatment order"]
order[order["group"] == "Orthopaedics"].round(3)
""")
md("""
## What would change it

A `Scenario` changes treatments, additions (`admissions`), removals, or the
order, from a date and for some groups if you say so. `validation` is a
one-off check of the list that removes a share of it.
""")
code("""
scenarios = [
    Scenario("a tenth more treatments", treatments=1.1),
    Scenario("longest first", order="longest first"),
    Scenario("check the list", validation=0.05),
    Scenario("more orthopaedics from October", treatments=1.2, groups=["Orthopaedics"], starts="2027-10-01"),
]
changed = ht.waiting_list(made.pathways, **columns, scenarios=scenarios)
changed.details["scenarios"].set_index("scenario").T
""")
md("""
Treating the longest waiters first leaves the size of the list where it was
and takes the long waits away. It is the same number of treatments, given to
different people.

## What activity reaches a target

Say what must be true, by when, and how sure you want to be. Here: nobody
waiting 52 weeks or more by the end of March, eight times in ten.
""")
code("""
plan = ht.waiting_list(made.pathways, **columns, over=52, target=0, by="2028-03-31", confidence=0.8)
for name in ("target", "chance of meeting the target as now", "treatments per week needed", "more than now",
             "chance with that many", "treatments per week that would hold the list level",
             "net additions per week approaching the target date"):
    print(f"{name}: {plan.headline.get(name)}")
""")
md("""
Two figures that are often confused: the treatments a week that stop the
list growing at recent rates, and the number that clears the backlog by the
date. The last line is additions less removals in the weeks before the date.
It can be below nothing, and it is not the activity that keeps the target
met afterwards: that takes a forecast of its own, from the list as it will
then be. The table behind them is the chance of meeting the target at each
level of activity tried, from no treatments at all upwards.
""")
code("""
plan.details["activity needed"].round(2)
""")
md("""
With the order the history shows, a good deal of extra activity goes to
people who have not waited long. Ask the same question with the longest
waiters treated first.
""")
code("""
longest = ht.waiting_list(made.pathways, **columns, over=52, target=0, by="2028-03-31", order="longest first")
print("as now:       ", plan.headline["treatments per week needed"])
print("longest first:", longest.headline["treatments per week needed"])
""")
md("""
## Booked dates, and patients who cannot come yet

Two more columns, if your extract has them. Here some of those waiting are
given a date in the next six weeks, and some are marked as not available for
a while.

- `booked`: someone with a date still to come is treated in the week it
  falls in. They use one of that week's treatments, so the week treats as
  many as it usually does, and they are in nobody else's draw.
- `available_from`: until the week this date falls in, the pathway waits and
  is counted, but cannot be treated.
""")
code("""
import numpy as np

rng = np.random.default_rng(0)
dated = made.pathways.copy()
still = dated["ended"].isna()
dated["tci_date"] = (made.end + pd.to_timedelta(rng.integers(1, 42, len(dated)), unit="D")).where(still & (rng.random(len(dated)) < 0.15))
dated["earliest_date"] = (dated["joined"] + pd.to_timedelta(rng.integers(7, 56, len(dated)), unit="D")).where(rng.random(len(dated)) < 0.2)

with_dates = ht.waiting_list(dated, **columns, booked="tci_date", available_from="earliest_date", weeks=26)
print("with a date booked:", with_dates.headline["waiting now with a date booked"])
print("not yet available: ", with_dates.headline["waiting now and not yet available"])
with_dates.details["bookings"]
""")
md("""
## If you only have counts

No row per pathway: only how many joined and were treated each week, and the
list as it stands by weeks waited. `waiting_list_counts` runs the same
forecast from that.

Counts cannot say who was treated, so it takes treatment to be longest
first. That leaves the fewest long waits any order could, so read its long
waits as a floor. The size of the list does not depend on the order.
""")
code("""
p = made.pathways
weeks_back = pd.date_range(end=made.end - pd.Timedelta(weeks=1), periods=26, freq="7D")
def in_week(column, which=True):
    return [int((p[column].between(day, day + pd.Timedelta(weeks=1), inclusive="left") & which).sum()) for day in weeks_back]

weekly = pd.DataFrame({"week": weeks_back, "joined": in_week("joined"),
                       "treated": in_week("ended", p["outcome"].eq("treated")), "removed": in_week("ended", p["outcome"].eq("removed"))})
waiting_now = p[p["ended"].isna()]
snapshot = ((made.end - waiting_now["clock_start"]).dt.days // 7).value_counts().rename_axis("weeks_waited").reset_index(name="waiting")

from_counts = ht.waiting_list_counts(weekly, when="week", additions="joined", treatments="treated", removals="removed",
                                     snapshot=snapshot, weeks_waited="weeks_waited", waiting="waiting", period_end=made.end)
last = [key for key in result.headline if key.startswith("waiting on")][0]
over = [key for key in result.headline if key.startswith("waited 52 weeks or more on")][0]
pd.DataFrame({"from pathways": [result.headline[last], result.headline[over]],
              "from counts": [from_counts.headline[last], from_counts.headline[over]]}, index=["waiting in a year", "of them, 52 weeks or more"])
""")
md("""
## What it assumed

Read these before quoting a figure. The one that matters most: the forecast
carries on the level of the weeks it learned from. It has no season in it,
and nothing that is planned but has not started.
""")
code("""
for line in plan.assumptions:
    print("-", line)
plan.diagnostics()
""")


# ---- 7. theatre sessions: six questions in a row ---------------------------------------------------

start("07_theatre_sessions.ipynb")
md("""
# From a waiting list to a theatre plan

Six questions, each one's answer feeding the next.

1. How many patients will be waiting in six months?
2. How many treatments do we need to deliver?
3. How many of those are already booked?
4. How many theatre sessions will the remaining activity require?
5. What is the chance of those sessions overrunning?
6. Which combinations of procedures make the best use of the time?

The first three are `waiting_list`. The last three are `sessions`. Both
tables here are made up, from known rates.
""")
code("""
%matplotlib inline
import numpy as np
import pandas as pd
import hospitools as ht
from hospitools import Scenario

waiting = ht.synthetic.make_waiting_list(seed=1, scale=0.2)   # about sixty joining a week
theatres = ht.synthetic.make_theatres(seed=1, weeks=40)
theatres.cases.head()
""")
md("""
## 1 to 3: the list, the treatments, and what is already booked

Some of those waiting are given a date in the next eight weeks, as a real
extract would have. The target: no more than 900 waiting in six months,
eight times in ten.
""")
code("""
rng = np.random.default_rng(0)
pathways = waiting.pathways.copy()
still = pathways["ended"].isna()
pathways["tci_date"] = (waiting.end + pd.to_timedelta(rng.integers(1, 56, len(pathways)), unit="D")).where(still & (rng.random(len(pathways)) < 0.25))

by = waiting.end + pd.Timedelta(weeks=26)
plan = ht.waiting_list(pathways, start="joined", clock_start="clock_start", end="ended", outcome="outcome", treated="treated",
                       priority="priority", booked="tci_date", target=900, by=by, confidence=0.8, period_end=waiting.end)

for name in ("waiting now", "chance of meeting the target as now", "treatments per week needed",
             "already booked per week", "unbooked treatments per week needed"):
    print(f"{name}: {plan.headline[name]:,.2f}")
plan.plot();
""")
md("""
Read those three figures together. The total is what has to be delivered.
Some of it is already in the diary. The rest is what theatres still have to
find room for, and that is the number to take forward.

## 4: how many sessions that takes

`sessions` learns from cases as they ran: what each procedure takes, the gap
between cases, and how late lists start. Give it the activity and it says
how many sessions a week that is.
""")
code("""
columns = dict(session="session_id", start="case_start", end="case_end", session_start="session_start", session_end="session_end",
               procedure="procedure", surgeon="surgeon", planned="planned_minutes")

theatre = ht.sessions(theatres.cases, **columns, needed=plan.headline["unbooked treatments per week needed"], risk=0.2)
for name in ("cases per session", "cases per session booked that way", "sessions per week needed, booked as now", "booked as now range",
             "sessions per week needed, booked to the rule", "booked to the rule range"):
    print(f"{name}: {theatre.headline[name]}")
""")
md("""
Two answers, because it depends how the lists are booked: as they are now,
or to a rule. The rule takes the work as it comes, books each procedure at
the time it takes on average with the usual gap after it, and when the next
case would leave less than a set number of minutes free, closes the session
and starts the next one with that case. Nothing is left out for being
awkward to fit, so the cases done are in the proportions of the work.

Here the two answers are close. These lists are already booked about as
full as a one-in-five chance of overrun allows, so a different rule buys
little: the gain has to come from somewhere else, such as shorter gaps.

## 5: the chance of overrunning

How often lists overran, and what that chance would be at each amount of
time left free. Leaving more free costs cases.
""")
code("""
print("share of sessions that overran:", theatre.headline["share of sessions that overran"])
theatre.plot()
theatre.details["booking rule"].head(8).round(3)
""")
md("""
Can those chances be trusted? The lists as they were really booked are run
on what their cases usually take, and the share expected to overrun is put
beside the share that did. If lists overran more than their cases' times
say they should, cases on a list are not independent, and a check fails.
""")
code("""
theatre.details["replay"].round(3)
""")
md("""
## 6: which mixes of cases use the time best

Every mix of the commonest procedures that fits a session at the risk
accepted, where one more case of anything would not. Fullest first.
""")
code("""
theatre.details["booking guide"].head(10).round(3)
""")
md("""
What each procedure takes is where the guide comes from. The last columns
compare what is booked now with what cases took.
""")
code("""
theatre.details["durations"].round(1)
""")
md("""
## What would change it

Shorter gaps between cases, or lists that start on time, fit more cases in
at the same risk, and so need fewer sessions. That is the list booked afresh
by someone who knows of the change. The last row is the other way to take
the gain: the lists booked exactly as they are now, with only the day going
better, overrun less often.
""")
code("""
changed = ht.sessions(theatres.cases, **columns, needed=plan.headline["unbooked treatments per week needed"],
                      scenarios=[Scenario("gaps a quarter shorter", turnaround=0.75), Scenario("every list starts on time", late_start=0)])
changed.details["scenarios"].set_index("scenario").T.round(2)
""")
md("""
## When some patients do not come

The table so far held only the cases that were done, so it could not show
how often a booking does not go ahead. With one row per booking and a column
saying what became of it, that is learned and booked for.

A small example first, where the answer can be worked out by hand: four-hour
lists, hour-long cases, and one booking in ten not going ahead.
""")
code("""
minute = pd.Timedelta(minutes=1)
rows, booking = [], 0
for day in range(200):
    opens = pd.Timestamp("2026-01-05 08:00") + pd.Timedelta(days=day)
    clock = opens
    for _ in range(4):
        booking += 1
        if booking % 10 == 0:
            rows.append((day, opens, opens + 240 * minute, pd.NaT, pd.NaT, "did not attend"))
        else:
            rows.append((day, opens, opens + 240 * minute, clock, clock + 60 * minute, "completed"))
            clock += 60 * minute
by_hand = pd.DataFrame(rows, columns=["list", "opens", "closes", "started", "ended", "outcome"])

example = ht.sessions(by_hand, session="list", start="started", end="ended", session_start="opens", session_end="closes",
                      outcome="outcome", completed="completed", absent="did not attend", risk=0.2, runs=20000)
rule = example.details["booking rule"]
rule[rule["minutes left free"] == 0].set_index("extra cases booked")[
    ["cases per session", "completed per session", "chance of overrun", "mean minutes over per session", "minutes unused at the end"]].round(3)
""")
md("""
Four booked: 3.6 completed, never over, 24 minutes unused. Five booked: 4.5
completed, but the list overruns whenever all five come, which is 0.9 to the
fifth, 59% of the time. At one list in five that rules the fifth case out.

Overrun alone hides part of the trade. If the list must stop on time, five
bookings complete 3.9 and put 0.6 of a patient off each session. That
patient is the first booked into the next list, so the same work is done in
the end: a stopping rule is paid for in sessions, never by quietly doing a
different mix of cases.
""")
code("""
stopping = ht.sessions(by_hand, session="list", start="started", end="ended", session_start="opens", session_end="closes",
                       outcome="outcome", completed="completed", absent="did not attend", late_finish=False, runs=20000)
rule = stopping.details["booking rule"]
rule[rule["minutes left free"] == 0].set_index("extra cases booked")[
    ["cases per session", "completed per session", "deferred per session", "chance of overrun"]].round(3)
""")
md("""
Now the theatre lists again, with one booking in eight not going ahead, and
the same work to deliver. Fewer cases are completed in each session, so more
sessions are needed than the first answer said.
""")
code("""
with_absence = ht.synthetic.make_theatres(seed=1, weeks=40, absent=0.125)
again = ht.sessions(with_absence.cases, **columns, outcome="outcome", completed="completed", absent="did not attend",
                    needed=plan.headline["unbooked treatments per week needed"], risk=0.2)
pd.DataFrame({"every booking goes ahead": [theatre.headline["cases per session booked that way"], theatre.headline["sessions per week needed, booked to the rule"]],
              "one in eight does not": [again.headline["completed per session booked that way"], again.headline["sessions per week needed, booked to the rule"]]},
             index=["completed per session", "sessions a week needed"]).round(2)
""")
md("""
## What it costs

Give what a minute over costs, what a minute unused costs and what a session
costs, and each way of booking is priced. Nothing is assumed: these figures
are made up.
""")
code("""
priced = ht.sessions(with_absence.cases, **columns, outcome="outcome", completed="completed", absent="did not attend",
                     needed=plan.headline["unbooked treatments per week needed"], risk=0.2,
                     overrun_cost=30, unused_cost=10, session_cost=4000)
priced.details["booking rule"].sort_values("cost per completed treatment").head(6).round(2)
""")
md("""
## What it assumed

Two to keep in mind. A missed slot is taken to be used at once by the next
case. And a case put off because the list ran out of time is a result of the
booking, not chance: it is never a reason to book more.
""")
code("""
for line in theatre.assumptions:
    print("-", line)
theatre.diagnostics()
""")


# ---- write ------------------------------------------------------------------------------------

if __name__ == "__main__":
    out = ROOT / "src" / "hospitools" / "tutorials"
    out.mkdir(exist_ok=True)
    for name, notebook in notebooks.items():
        nbf.write(notebook, out / name)
        print("wrote", out / name)
    first = nbf.from_dict(notebooks["01_first_look.ipynb"])
    NotebookClient(first, timeout=900, kernel_name="python3").execute()
    nbf.write(first, ROOT / "examples" / "first_look.ipynb")
    print("ran and wrote", ROOT / "examples" / "first_look.ipynb")
