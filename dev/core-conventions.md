# Core conventions

What every tool means by time, a patient, a resource and a scenario. Written
before the second simulator exists, so that tools built separately can later
be joined without translation. The "today" lines say what is implemented.

Decisions taken (December 2026): tables are held in an internal `Intervals`
object; capacity is described as a table; a scenario's dates live on the
scenario, with `combine` for staggered changes; none of the core is public
until 1.0.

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

Today (0.2): implemented in `hospitools/_core.py` (`steps`, `whole_weeks`,
`moments`, `to_step`) and used by `occupancy`, `forecast` and `beds`.
`tests/test_core.py` holds one test that all three label time the same way.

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

Today (0.2): `_core.read_intervals` builds one internal `Intervals` object
from a table and a column mapping: validated `start` and `end`, stream columns
as text with `(missing)` kept, flags as true/false, the period, and notes on
anything done to the data. `occupancy`, `beds` and `forecast` all read their
tables through it. Tools keep their own arguments; the object is internal.
`compare` does not use it: it has no time.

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

Today (0.4): `_core.read_capacity` reads a number, a number for each group, or
a table of (`from`, `capacity`, `group`) rows, and `occupancy` uses it for
percentages. `beds` reports demand for beds with unlimited supply. `ed`
(0.5) is the first simulator with a resource: clinicians by hour of the week,
read by its own `_read_staff` (a number, 24, 168, or an `hour`/`staff` table),
because a rota repeats where bed capacity runs along dates. The two readers
should meet when a second tool needs a repeating rota.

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
- **Compared on the same patients.** A scenario keeps the baseline's simulated patients and only adds or leaves out the ones it changes, so a difference is the scenario and not chance. Separate random numbers are not enough on their own: a run of random numbers must be asked for the same things, in the same order, whatever the scenario. Drawing arrivals again at a changed rate breaks this (it did in 0.3.0), because how many random numbers a count uses up depends on the rate. A rise is therefore extra arrivals from a stream of their own, and a fall is the same arrivals thinned, with one number per patient so that a deeper fall is a subset of a shallower one. The test every simulator must pass: a change that starts on night N leaves nights before N identical to the baseline, run by run.
- **Composable.** Two scenarios can be combined into a third, and the order must not matter where it logically should not.

Today (0.2): `hospitools.scenarios.Scenario` has `admissions`, `stay`,
`divert`, `long_stay`, `groups`, `starts` and `ends`, and
`Scenario.combine(name, a, b, ...)`. A scenario reports which kinds of change
it makes (`kinds()`), each simulator declares which it supports, and
`check_scenarios` refuses the rest by name. `beds` supports demand, duration,
routing and timing. Changes are applied in a fixed order (duration, long
stays, routing), which is what makes combining order-free.

Capacity changes (0.5): `Scenario(staff=...)` adds or removes staff, at every
hour or by hour of the day. `ed` supports demand and capacity. The field
enters a scenario's key only when it is used, so every scenario from before
it existed keeps the random numbers it had.
Timing applies to patients by admission date; a change to patients already in
hospital on the start date is only modelled when starting from today.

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
- Refits change only what was estimated. Anything observed (the patients present at the start) is identical in every refit.
- Every refit is simulated on the same random numbers, and compared with the original data simulated the same way. A range is the answer plus the spread of those differences. This cancels most simulation noise, not all of it.
- A range is reported as computed. If the answer lies outside it, that is flagged, not hidden.
- A range says how many refits it rests on. Twenty is a first look; a hundred before relying on it; several hundred for a formal report.
- A range says how settled it is: worked out again from each half of the refits, how far do its ends move?
- What a scenario changes has a range of its own, from simulating each refit with and without it on the same patients. It is never the gap between two separate ranges. It is the middle 95% of the refits' own savings, with nothing added or taken away: a refit's saving is already a like-for-like difference, and re-centring it on the main estimate (done in 0.3.0 and 0.3.1) adds a chance shift of whole beds that can break what is known for certain.
- Every simulator checks its savings against the direction its scenarios can move things, in the main estimate and in every refit.
- A range for a scenario assumes the scenario does what it says. Whether it would is a question about the intervention, not the data.

Today (0.2): `beds` does this, with refits on by default (20). The shape
every simulator should return is `details["ranges"]`: one row per group, with
`<figure> low` and `<figure> high` columns holding the middle 95% of refits,
and the headline repeating the whole-hospital range. `forecast` reports
variation (the prediction interval) and tests it honestly on held-back data;
its parameter uncertainty is inside that interval and is not separated out.

## 6. Results

Already shared, recorded here for completeness: every tool returns a `Result`
with a headline, a tidy table, assumptions, checks, detail tables and a chart.
Two additions the conventions above imply:

- **Column names in result tables are fixed words:** `time`, `group`, `mean`, `low`, `median`, `high`. A tool that needs another states why.
- **A result can be the input to another tool.** `forecast` output passed to `beds` as its arrivals is the first case (0.9). For that, a result needs to carry its period and step, not only a table.
- **A result records how it was made.** Since 0.3 every result has `.settings` (`_core.record_settings`): version, time, arguments and columns used, as plain values. The period is among them, which is most of what linking needs.
- **No stand-in is shown as a finding.** Where a tool has no estimate, the table is empty and another column says why.

## Still open

1. Clocks changing in hourly data (section 1).
2. Whether a result should carry its period and step as fields, ready for one tool to feed another (section 6). Needed by 0.8; cheaper to add when the first pair of tools is linked.
3. Whether scenarios should be able to change patients already in hospital on the start date in a planning-year run.
