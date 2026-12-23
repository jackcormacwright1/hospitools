# Core conventions

What every tool means by time, a patient, a resource and a scenario. Written
before the second simulator exists, so that tools built separately can later
be joined without translation. Draft for discussion: nothing here is
implemented beyond what the "today" lines say.

The rule for adopting any of it: **write the convention first, move code into
a shared core only when a second tool needs the same thing.** Abstractions
designed from one example are usually wrong.

## 1. Time

One bug already came from two tools disagreeing about this (a night labelled
by the day it ended in one tool and by the midnight itself in the other).

| Convention | Rule |
|---|---|
| Clock | Local wall-clock time, with no time zone. Dates that carry a zone are read as the clock time in that zone, and the result says so |
| A period | `period_start` is included, `period_end` is not. `period_end` is the moment the extract was taken: anything not finished by then is still open |
| A count at a moment | Labelled with that moment. Beds at midnight between Monday and Tuesday are labelled Tuesday 00:00 |
| A total over a step | Labelled with the start of the step. Attendances on Monday are labelled Monday 00:00; a week is labelled with its Monday |
| Steps | Hour, day, or week (Monday to Sunday, whole weeks only) |
| The future | Starts at `period_end`. The first forecast step is the one beginning at `period_end` |
| Dates as text | Read only when nothing has to be guessed |

Today: all four tools follow this as of 0.1.3. Still to do: one shared
function that turns (`period_start`, `period_end`, step) into the list of
steps, used by every tool instead of each building its own.

Open question: clocks changing. A wall-clock day is 23 or 25 hours twice a
year. Hourly tools currently ignore this. It matters for hourly forecasts in
late March and October and nowhere else.

## 2. Patients and events

Every table the tools take is the same thing underneath: **an interval that
belongs to someone and to some streams.**

| Field | Meaning | Spells | ED attendances | Theatre cases | Waiting list |
|---|---|---|---|---|---|
| `start` | when it began | admitted | arrived | into theatre | clock start |
| `end` | when it ended; empty if still open | discharged | departed | out of theatre | clock stop |
| `who` | optional: the person | patient | patient | patient | patient |
| `streams` | columns that split demand | ward, method | acuity | specialty, surgeon | specialty, priority |
| `flags` | yes/no columns scenarios act on | SDEC-eligible | | day-case | |
| `links` | optional: the interval this one came from | attendance | | spell | referral |

Rules that follow:

- An empty `end` always means "still open at `period_end`", never "unknown".
- Open intervals are kept and used (as lower bounds), never dropped.
- A missing stream value is kept under `(missing)` and reported.
- A yes/no column is read one way everywhere (`as_flags`).

Today: `occupancy`, `beds` and `forecast` each read this shape through
`resolve_columns` with their own role names (`start`/`end`, `when`). Proposed
for 0.2: one internal `Intervals` object built once from a table and a column
mapping, holding the validated columns and the period, which each tool then
reads. Tools keep their current arguments; the object is internal.

`links` is what the whole-hospital model would need (which attendance became
which spell). No tool uses it yet. The synthetic hospital already provides it,
so it can be tested as soon as something does.

## 3. Resources

Anything patients queue for or occupy.

| Field | Meaning | Beds | ED clinicians | Theatre sessions | Clinic slots |
|---|---|---|---|---|---|
| `name` | what it is | ward | role | theatre | clinic |
| `capacity` | how many, over time | open beds by date | staff by hour | minutes by session | slots by week |
| `serves` | which streams may use it | ward groups | acuity | specialty | specialty |
| `unit` | what one of them holds | a patient | a patient | a case-minute | an appointment |

Capacity is always a schedule, never a single number: a table of (`from`,
`capacity`) rows, where each value holds until the next row. A constant is the
one-row case.

Today: no tool has resources. `beds` reports demand for beds with unlimited
supply. First use: `capacity=` in `occupancy` (0.3), then the ED simulator
(0.4), which cannot be written without it.

Rule for results: a tool with resources reports both what was demanded and
what was served, and the wait between them. A full hospital records fewer
admissions than it was asked for; confusing the two is the commonest error in
capacity modelling.

## 4. Scenarios

One object, accepted by every simulator, saying what is different from the
baseline.

| Kind of change | Example | Applies to |
|---|---|---|
| Demand | 3% more arrivals; a new stream | arrivals in any simulator |
| Duration | stays 10% shorter; cases 5 minutes quicker | any interval's length |
| Routing | half of flagged patients not admitted | who enters, and where they go |
| Capacity | ten more beds; a second consultant at the peak | resources |
| Timing | from 1 October; for six weeks | when any of the above holds |

Rules:

- **Named.** Every scenario has a name; `baseline` is reserved.
- **Scoped.** Any change can be limited to named streams.
- **Applied to individuals.** A change acts on simulated patients, not on averages, so that "divert short stays" removes short stays and not a slice of everyone.
- **Compared on the same randomness.** Every scenario sees the same simulated arrivals as the baseline, so a difference is the scenario and not chance.
- **Composable.** Two scenarios can be combined into a third, and the order must not matter where it logically should not.

Today: `beds` has `Scenario(admissions, stay, divert, long_stay, groups)`.
That covers demand, duration and routing for one tool. Proposed for 0.2:
keep those arguments working, add `starts`/`ends` for timing, and define how a
simulator declares which kinds of change it supports, so that passing a
capacity change to a tool with no resources is refused by name.

## 5. Uncertainty

Three different things, reported separately and never added into one number
without saying so.

| Kind | What it is | How it is shown |
|---|---|---|
| Variation | Next year will not be the average year | The spread across simulated runs: core and escalation beds, the band on a chart |
| Parameter uncertainty | The data are one sample, so the fitted rates and stays are estimates | `refits`: refit to reshuffled data and report how far the answer moves |
| Model uncertainty | The method itself may be wrong for this hospital | Checks that compare the model with the data, and validation on real data. Cannot be computed away |

Rules:

- Every simulator takes `refits=` and returns `details["ranges"]` in the same shape.
- A headline number from a simulator is followed by its range whenever refits were run, and by a plain statement that none was when they were not.
- Refits resample whole blocks of time (weeks), not single rows, so that busy spells stay together.

Today: `beds` does this. `forecast` reports variation (the prediction
interval) and tests it honestly on held-back data; its parameter uncertainty
is inside that interval and is not separated out.

## 6. Results

Already shared, recorded here for completeness: every tool returns a `Result`
with a headline, a tidy table, assumptions, checks, detail tables and a chart.
Two additions the conventions above imply:

- **Column names in result tables are fixed words:** `time`, `group`, `mean`, `low`, `median`, `high`. A tool that needs another states why.
- **A result can be the input to another tool.** `forecast` output passed to `beds` as its arrivals is the first case (0.8). For that, a result needs to carry its period and step, not only a table.

## What to decide before building any of this

1. Is `Intervals` worth an object, or is a validated DataFrame with agreed column names enough?
2. Should capacity schedules be tables (easy to load from a spreadsheet) or functions of time (more flexible)? This document assumes tables.
3. Does a scenario's timing belong on the scenario or on each change inside it?
4. How much of this should be public? Proposal: none of it until 1.0, so it can change freely.
