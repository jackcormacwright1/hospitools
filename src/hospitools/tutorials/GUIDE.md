# hospitools: what each tool needs and gives

Read START_HERE.md first. This goes through each tool: the question, the table
it needs, the other things you can tell it, what comes back, and when not to
trust it.

## every tool

**Your table.** Any pandas DataFrame. Columns are named when you call the
tool (`start="AdmissionDate"`), so nothing has to be renamed. Extra columns
are ignored.

**Dates.** Real date columns are best. Text is read if it is unambiguous:
`2026-04-03` always is. `03/04/2026` is refused unless something in the
column settles whether the day or the month comes first; the message says how
to convert it. Numbers are never read as dates.

**The period.** `period_start` is the first moment the table covers and
`period_end` is when the extract was taken, which is not included. Give both
when you can. A row with no end is taken to be still open at `period_end`.

**What comes back.** The same kind of result from every tool:

| Part | What it holds |
|---|---|
| `print(result)` | the headline numbers, and how many checks passed |
| `result.to_frame()` | the full output as a table |
| `result.assumptions` | what was assumed, in sentences you can paste into a report |
| `result.diagnostics()` | each check, whether it passed, and why not |
| `result.details` | further tables, by name |
| `result.plot()` | a chart |
| `result.to_excel(path)` | all of it in one workbook, with how it was made |
| `result.settings` | the version, date, arguments and columns used |

**A failed check** means the answer may be wrong and says why. Read the
checks before the answer.

**Groups.** A group cannot be called "all" in `beds`, `event_times`,
`waiting_list` or a grouped `forecast`: those results use that name for every group together.

## occupancy

**Question.** How many beds were occupied over time, and how full was that?

**Table.** One row per stay.

| Column | Needed | Holds |
|---|---|---|
| start | yes | when the stay began |
| end | yes | when it ended; empty if the patient is still in |
| group | no | ward, specialty or site, to count each separately |

**Other inputs.** `freq="D"` counts at midnight, `"h"` every hour.
`period_start` should be given. `capacity` is the beds there are: one number,
a number per group, or a table of beds opening and closing by date. `full_at`
is the share that counts as full (0.92).

**Gives.** Beds occupied at each time; the mean, peak and 95th percentile; the
usual shape of a week, by weekday and (with hourly counts) by hour; with
`capacity`, the percentage occupied, the share of time above `full_at` and the
longest run above it.

**Will not work when**
- the table was selected on admission date, so stays in progress at the start
  are missing. A check fails and says so;
- stays are missing their end because of a recording gap, not because the
  patient is still in: they are counted as occupying a bed to the end;
- you ask for hourly counts from dates with no times, or from discharge times
  that record the paperwork and not the bed.

## forecast

**Question.** How many should we expect over the coming days or weeks, and how
far could that be out?

**Table.** Either of two shapes.

| Shape | One row per | Columns |
|---|---|---|
| events | attendance, admission, referral | a date or time |
| measurements | day, hour or reading | a date or time, and a number |

**Other inputs.** `freq` is `"h"`, `"D"` or `"W"`. `how` says how rows in one
step combine: count them, add the number up, average it, or take the latest.
`horizon` is how far ahead. `holidays="england"` or your own dates.
`under_cost=3` if falling short costs three times as much as overshooting:
you then get a figure to plan to as well as the central forecast. `drivers`
is a second table of outside numbers with their future values (see below).
`changes` are dates on which the level stepped for good: a list has each
step's size worked out from the history; a dictionary of date to size states
one the history cannot show. `group` forecasts each value of a column as well
as the whole. `total="whole"` then makes the groups add up to the whole in
every step; `total=` a number scales the forecast to a total you have agreed
for the period, and checks that figure against what the history supports.

**Gives.** The forecast with a range at each step, and a range for the total
over the period; which method was chosen and how each did in a backtest on
your own history; holiday effects; with `group`, one forecast per group.

**Needs at least** 28 days, 8 weeks, or 4 weeks of hours. With less than about
twice that, no backtest can be run and the result says the method is untested.
A yearly pattern needs a full year, and a trend two.

**Drivers.** One row per step, a date column and a column per driver,
covering the whole history and every step of the forecast. You supply the
future values. A driver's effect is what has gone with it in the past: a fair
guide for weather, a poor one for anything the hospital sets in response to
demand, such as staffing.

**Will not work when**
- the series has long gaps, or the last day of the extract is incomplete. Both
  are checked;
- something is about to change that the history has never seen, and you
  cannot put a size on it. If you can, state it in `changes`;
- you want what an intervention would cause. It forecasts what usually
  follows, nothing more.

## beds

**Question.** How many beds do we need, and what would change that?

**Table.** One row per inpatient stay. A year or more is best.

| Column | Needed | Holds |
|---|---|---|
| start | yes | admission date or time |
| end | yes | discharge; empty if still in hospital. Keep these rows |
| group | no | what to size beds for separately: ward type, specialty |
| split | no | patients who arrive differently, usually emergency against elective |
| a yes/no column | no | marks patients a scenario could divert, such as same-day care |

**Other inputs.** `horizon` in nights. `cover=(0.85, 0.95)` is the share of
nights the core and the escalation beds should be enough for.
`start_from="steady"` plans a year; `"current"` starts from the patients in
hospital today, for the next few weeks. `scenarios` are `ht.Scenario` objects:
more or fewer admissions, shorter stays, long stays capped, flagged patients
diverted, for all groups or some, between dates. A scenario's size can be a
range, such as stays between 5% and 15% shorter. `refits` (20) gives each
answer a range. `period_start` and `period_end` should both be given.
`daytime=True` adds the beds needed at the busiest hour of the day, learned
from the admission and discharge times.

**Gives.** Core and escalation beds with ranges; the same by group; what each
scenario saves, with a range; the simulated occupancy night by night; with
`daytime`, core and escalation beds at the daytime peak.

**Will not work when**
- you need beds hour by hour. Beds are simulated at midnight, when a hospital
  is emptiest. `daytime` adds the rise to the day's peak as seen in the data,
  which needs real times: dates alone are refused, and discharge times entered
  in batches fail a check;
- the hospital was full and turning patients away in the period. The model
  learns from admissions that happened, so demand that never got in is not
  there;
- a group has few stays (under 30): its figures are rough, and a check says so;
- there is under a year of data: no seasonal pattern can be learned;
- the question is whether a scenario can be achieved. A saving assumes stays
  really do get 10% shorter, unless you give the size as a range.

## spc

**Question.** Has this number really changed, or is it ordinary variation?

**Table.** As for `forecast`: one row per event, or dated measurements.

**Other inputs.** `freq` is `"D"`, `"W"` or `"M"`. `baseline` sets the limits
from the first so many points. `changes` are dates you know the process
changed on. `better="lower"` or `"higher"` labels signals as improvement or
concern. `run` (7) is how many points in a row make a shift or a trend.
`denominator` names a column to divide by, for a rate, and `per` scales it
(1000 for "per 1,000 bed days"). Each point then has its own limits, wider
where its denominator is smaller (a p-chart for a share, a u-chart for a
rate, with Laney's correction for counts that vary more than chance).
`chart="changes"` charts the movement since the point before, for a number
that drifts.

**Gives.** Each point with its average and limits, and which of four signals
it shows.

**Needs** about 15 points to set limits from; 20 or more is better.

**Will not work when**
- the number drifts by nature, as a waiting list size or a bed count does:
  each week starts where the last ended, the limits come out too narrow, and
  signals appear that mean nothing. A check catches this; chart its changes;
- daily points carry a weekly pattern. Use weeks. Checked;
- counts are very small (under about five a point). Use a longer step. Checked.

## event_times

**Question.** How long does it take, when some have not finished yet?

**Table.** One row per stay, wait, referral or pathway.

| Column | Needed | Holds |
|---|---|---|
| start | yes | when it began |
| end | yes | when it ended; empty if it has not |
| group | no | to give separate figures for each |

**Other inputs.** `unit` is hours, days or weeks. `at=[18, 52]` reports the
share still waiting at those times. `period_end` is when the extract was
taken.

**Gives.** Median and quartiles with ranges; the share taking longer than
each time asked for; the whole curve; and how many people each part of the
curve rests on (still followed, finished, or lost sight of because the
extract was taken while they were waiting).

**Will not work when**
- the unfinished rows were left out of the extract: the answer is then too
  short and nothing in the table can show it;
- people leave the table for another reason and look unfinished or vanish:
  removed from a list, transferred, died. They need handling before or apart;
- fewer than half have finished: no median is given, and the result says why;
- you ask about a time longer than anyone was followed for: no figure is
  given, and a check says so. A time that only a handful were followed to
  gets a figure and a failed check;
- things sped up or slowed down during the period: you get the blend.

## compare

**Question.** Is this group different from that one, and by how much?

**Table.** One row per whatever is being compared.

| Column | Needed | Holds |
|---|---|---|
| outcome | yes | a number (nights, minutes, cost) or yes/no |
| group | yes | which group each row belongs to |
| adjust columns | no | things the groups differ in that should be evened out: age, admission type |

**Other inputs.** `reference` is the group the others are compared with.

**Gives.** The difference in means and medians, or in shares, each with a
range and whether it is clearly different from none.

**Will not work when**
- a group is small (under 30 rows): ranges are wide and rough. Checked;
- the groups differ in ways you did not list. An adjusted difference evens
  out only what it is given, and is never proof of cause;
- many groups are compared at once: some will look different by chance, and
  the result says how many to expect.

## queue

**Question.** How long is the wait, and how many servers does a target need?

**No table.** `arrivals` per unit of time; `service`, how long one takes, in
the same unit; optionally `servers`, a wait that is acceptable (`within`) and
the share who should meet it (`target`).

**Gives.** The chance of waiting, the mean wait, the share served within the
limit, the chance of being turned away where nobody can wait, and the fewest
servers that meet the target.

**Will not work when**
- the arrival rate moves through the day, as it does in any emergency
  department: the busy hours are worse than this says. Use the busy hours'
  rate, or the `ed` simulator;
- arrivals are booked, not random;
- the two inputs are in different units. An absurd answer is refused, a
  merely wrong one is not.

## ed

**Question.** What does time in the emergency department look like under this
demand and this staffing, and what would a change to either do?

**Table.** One row per attendance.

| Column | Needed | Holds |
|---|---|---|
| start | yes | when the patient arrived |
| end | yes | when they left the department; empty if still there |
| group | no | a stream that takes a different amount of clinician time: majors and minors, or acuity |
| seen | no, but use it if you have it | when the patient was first seen by a clinician; empty if they left unseen |

**Other inputs, which are not in the table.** `staff` is the clinicians on
duty: a number, 24 numbers for the hours of the day, 168 for the hours of the
week, or a table. `minutes` is how long a clinician spends on one patient on
average, with all their contacts added up: one number, or one per group.
With `seen` you need one of the two: the rota, or failing that rough minutes.
Without `seen` you need both. `target` is the hours patients should leave
within (4). `scenarios` add or remove staff, at every hour or hour by hour;
multiply capacity (`Scenario(capacity=1.1)`), for when you know the capacity
and not the headcount; and multiply arrivals. `weeks` is how long to simulate; `refits` how many
reshuffled copies of the data the ranges come from.

**Gives.** The share leaving within the target, the median and 95th
percentile time in the department, the mean wait for a clinician, how much of
the clinicians' time is in use and how many are in the department through the
day. Each scenario beside the baseline on the same simulated patients, with
ranges. The simulated times beside the ones in your table, and every scenario
again with a fifth more and a fifth fewer minutes.

**How it works.** Patients arrive as they did in your table, hour by hour
through the week. Each waits in order of arrival for a clinician, is with the
clinician, and then spends whatever time is left in your table's figures on
things that need no clinician. So the baseline matches your department, and
a scenario changes only the queue for a clinician.

**With `seen`, capacity is learned.** While patients are waiting, every
clinician is busy, so the rate at which patients are picked up then is the
department's capacity in patients an hour. With a rota, that gives one
number: how many patients an hour one clinician sees, and so the minutes
each patient takes. One more clinician adds one more share of it. Without a
rota, capacity is used hour by hour as measured, and the minutes you give
only set how many clinicians it is shared among. Either way the level is
settled last so that the simulated wait to be seen equals the recorded one,
and `.details["capacity"]` shows what was learned. A new clinician is taken
to work at the same rate as those already there, which the data cannot test.

**Will not work when**
- you have no first-seen time and do not know the rota and the minutes.
  Neither can be worked out from arrival and departure times alone, and what
  a scenario does depends on both;
- the waits the model produces are not the waits in your table. A check
  says so, and the scenarios should then not be relied on;
- the rota you give is not the one worked. With `seen`, a check compares it
  with the capacity measured hour by hour;
- the wait in your department is for something other than a clinician: a
  cubicle, a scan, or a bed for those being admitted. More clinicians do not
  shorten those in this model, and they may be most of your problem;
- the sickest are seen first and you want the wait for each stream: everyone
  here is seen in order of arrival;
- you want next winter. It simulates the department as it was over the days
  in the table, with no growth or season added;
- you have under two weeks of attendances (refused) or under four (no ranges).

## impact

**Question.** Did the change work? What happened after a date, against what
would have been expected without it.

**Table.** As for `forecast`: one row per event, or dated measurements.

**Other inputs.** `change` is the date the change took effect. `freq` is
`"h"`, `"D"` or `"W"`. `settle` leaves out so many steps straight after the
change, for something that took time to bed in. `holidays` as in `forecast`.
`drivers` is a table of outside numbers the change did not touch (the same
measure at another site, temperature), so that a rise everywhere is not read
as the change.

**Method.** One model is fitted to the whole series: the weekly pattern, the
season where there is a year of data, a trend where there are two, and one
step at the change. The step is the answer. Its range allows for
neighbouring weeks resembling each other.

**Gives.** The difference per day or week with a range, as a percentage, and
as a total for counts; what would have been expected; and placebo tests, the
same sum at earlier dates where nothing changed, to show whether the range
can be trusted on this series.

**Needs** eight weeks before the change at the very least; a year before it
if the season matters.

**Will not work when**
- something else changed at about the same time. The difference is
  everything that was different after the date, and nothing can separate two
  things that began together. A driver that changes on the same date is
  refused for that reason;
- the series was already rising or falling and there are under two years of
  data, so no trend can be fitted. The placebo tests fail; believe them;
- the months after the change were never seen before it. Checked;
- the change came in gradually over months. One step is fitted, so the
  answer is an average of before it took hold and after.

## trajectory

**Question.** Will we hit the target by the date, and what would it take?

**Table.** As for `forecast`. For a share, such as seen within four hours,
use `how="mean"` on a column of ones and noughts; for a balance, such as a
list size, `how="last"`.

**Other inputs.** `target` is the figure to reach and `by` the date.
`direction` is `"at least"` or `"at most"` and has no default: which way is
good cannot be read from the numbers. `window` is how many steps the target
is judged over, averaged (with weeks, 4 is close to a month). `methods`,
`holidays` and `drivers` as in `forecast`.

**Gives.** The forecast for the target period with a range; the chance of
meeting the target on the present course; the gap from the recent level; the
change needed per week, on a course whose average over the target period is
the target, and which never goes below nothing for a list or a count, nor
above 1 for the average of a yes-or-no column; the biggest move of that kind
the history has shown over the same length of time; and when the forecast
first meets the target, if it does.

**Needs** enough history to have tested a forecast that far ahead: at least
twelve weeks more than the distance to the date, and three times the
distance for a chance worth quoting.

**Will not work when**
- you want the chance of success if a plan is delivered. The forecast is the
  present course, with nothing in it that has not started;
- the series has been improving steadily and there are under two years of
  data. The forecast holds the present level and does not carry a recent run
  forward. A check says when earlier forecasts all missed the same way;
- the date is further off than the history can test. Refused, or reported
  with a failed check and a chance near evens;
- the series is a share within a point or two of 0% or 100%. The forecast is
  held inside the range, but the chance is rougher there than elsewhere.

## data_quality

**Question.** Is this table fit to use?

**Table.** Any table with one row per stay, attendance or event. `start` is
the only column needed. `end`, `id` (should differ on every row), `person`
(the patient), `group` and `value` each add the checks that need them.
`period_end` is when the extract was taken.

**Gives.** One row per check: whether it passed, how many rows are affected,
example rows, and what the fault would do to an answer. Looked for: dates
that cannot be read; ends before starts; ends never recorded; dates with no
time of day mixed in with real times; a default time entered in place of the
real one; copied rows and repeated identifiers; one person in two places at
once; weeks with far fewer rows than their neighbours; a group spelt two
ways, renamed part-way through, or not present throughout; values that are
not numbers or lie far outside the rest. `.plot()` draws rows by week.

**Will not work when**
- the table is the wrong extract but a tidy one. Nothing here can tell;
  check a total against a figure you already trust;
- a quiet week was really quiet. It is marked as thin all the same;
- weeks are missing from the start or the end and no period was given. Say
  what the table should cover with `period_start` and `period_end`;
- the fault is in what a value means (a ward code reused, a changed
  definition) and not in its form.

## waiting_list

**Question.** Where will the waiting list be, who on it will have waited too
long, and what activity would bring it to a target?

**Table.** One row per pathway on this list: everyone waiting now, and
everyone who left during the weeks to learn from. `start` is when it joined
this list and `end` when it left, empty if still waiting. `clock_start` is
when the wait began, if that was earlier: someone listed for surgery has
already waited for a first appointment. Time waited is counted from
`clock_start`; joining is counted from `start`. `outcome` says how each
pathway ended and `treated` names the values that mean treated; every other
ending is a removal without treatment. `priority` and `group` are optional.
`period_end` is the date of the extract. `booked` is the date a pathway is
booked to be treated, if it has one: someone waiting with a date still to
come is treated in the week it falls in and is in nobody else's draw.
`available_from` is the date before which a pathway cannot be treated: until
the week it falls in, the pathway waits, and can leave untreated, but is not
in the draw.

**Other inputs.** `thresholds` are the lengths of wait to count, in weeks;
there is no built-in standard. `weeks` is how far ahead and `history` how
many recent weeks to learn from. `order` is who is treated first: `"as now"`
(the order the history shows), `"longest first"`, or `"priority then
longest"`, which needs `urgent_first`, the priorities in order. A target is
`target` and `by`, with `over=52` for the number who may have waited 52 weeks
or more, `within=18` for the share who must have waited less than 18, or
neither for the size of the list. `confidence` is how sure to be of meeting
it. `scenarios` change treatments (`Scenario(treatments=1.1)`), additions
(`Scenario(admissions=1.05)`), removals (`Scenario(removals=2)`), who is
treated first (`Scenario(order="longest first")`), or check the list once
and remove a share of it (`Scenario(validation=0.05)`); each can be given a
start date, an end date and the groups it applies to.

**Gives.** The list and the long waits week by week, as they were and then
forecast with ranges. `details["treatment order"]`: how likely someone is to
be treated in a week at each length of wait, which is the order the history
shows. `details["approaching thresholds"]`: already over each threshold, and
crossing within 4 and 13 weeks. `details["flows"]`: additions, treatments
and removals in each week learned from. With a target: the chance of meeting
it as things are, the treatments a week that meet it with the confidence
asked (which may be none), how many a week would hold the list level at
recent rates, additions less removals in the weeks before the date, and
`details["activity needed"]`, the chance at each level tried. What would
keep the target met afterwards is a separate question, not answered here.

**How it works.** The list is rolled forward a week at a time by weeks
waited. How many are treated in a week comes from the history. Who is picked
is separate: treatments are shared out in proportion to how likely each
person was to be treated at their length of wait, without ever taking more
than are there. Weeks waited are joined into bands where they agree, and
kept apart where they clearly do not, so weeks in which nobody is ever
treated keep a chance of nothing. So a change in who is picked never changes how many are
treated, and with the same additions the size of the list is the same in
every order.

**Booked patients use the week's treatments.** A week treats as many as the
history shows, and those with a date are some of them: three booked in a
week that treats ten leaves seven for the draw. `booked_in_activity=False`
treats the booked on top instead. If more are booked in a week than the
history has ever treated in one, all are still treated and a check fails.
Dates in the history are not used, and new bookings are not forecast: the
weekly draw stands for them. With a target, the treatments needed are given
in three figures: the total a week, how many of those are already booked
before the target date, and the rest. A booking before the date someone is
available from is kept, and a check fails.

**Needs** at least eight weeks of history and someone still waiting; a
quarter or more is better, and a check says when there is less.

**Will not work when**
- you only have weekly totals. It needs one row per pathway: use
  `waiting_list_counts`;
- the table holds only those waiting now. Without the pathways that left
  there are no rates to learn;
- it does not say how pathways ended. Exits are then counted and carried
  forward, and anything about treatments, a target or an order is refused;
- the year has a season. The forecast carries on the level of the weeks
  learned from, with no season and no trend. Choose `history` to cover the
  weeks you believe will continue;
- activity changed part-way through the history. A check fails; shorten
  `history` to the weeks since;
- bookings are cancelled or moved. Someone with a date is treated on it;
- groups share theatres or staff. Each group keeps its own treatments;
- patients are treated after a set time and not from a set number of places.
  The number treated in a week comes from the history, so a busy week of
  joining leaves some waiting longer than anyone has;
- you want the standard applied. A clock that pauses, stops or restarts must
  already be worked out in `clock_start` and `end`.

## waiting_list_counts

**Question.** Where will the waiting list be, and what activity reaches a
target, when all you have is weekly counts and the list as it stands?

**Table.** One row per week of the history, at least eight, none missing:
`when` is the first day of the week, `additions` how many joined, `treatments`
how many were treated, and `removals`, if you have it, how many left
untreated. `snapshot` is a second table, the list at the end of the last
week: one row for each length of wait, with `weeks_waited` in whole weeks and
`waiting` the number who have waited that long. `period_end` is the date of
the snapshot, taken as seven days after the last `when` unless given.

**Other inputs.** `thresholds`, `weeks`, `target` with `over` or `within`,
`by`, `confidence`, `level`, `runs` and `seed` are as in `waiting_list`.
`scenarios` change treatments, additions and removals, or check the list
once; they cannot change the order, and there are no groups.

**Gives.** What `waiting_list` gives, without the details that need pathways
(the order of treatment, removals by length of wait). The size of the list
in past weeks is worked back from the snapshot; its long waits then are not
known and are left empty.

**How it works.** The same engine as `waiting_list`. Counts say how many
were treated and cannot say who, so treatment is longest first. Everyone
joins with no time on the clock. Leaving untreated is the same chance each
week for everyone waiting.

**Read the long waits as a floor.** Any other order of treatment leaves more
people waiting a long time than longest first does. The size of the list
does not depend on the order and is not affected.

**Needs** eight weeks of counts, a quarter or more being better, and a
snapshot of the same list at the end of the last of them. If working back
from the snapshot would empty the list below nothing, it is refused. Two
checks fail when the two tables do not fit: more people in the snapshot with
a short wait than joined in that time, and a snapshot taken part-way through
the last week.

**Will not work when**
- you have one row per pathway. Use `waiting_list`: it learns the order
  really used, and how removals depend on the wait;
- urgent patients are a large part of the list. They are treated ahead of
  long waiters, so the floor is well below what will happen;
- people join part-way through a wait, as from another list or after a first
  appointment. They are taken to start from nothing, which understates long
  waits again;
- the snapshot is in bands ("40 to 52 weeks"). It needs whole weeks;
- you want specialties forecast together. Run it once for each;
- the year has a season, or activity changed during the counts: as for
  `waiting_list`.

## sessions

**Question.** How many theatre sessions does an amount of activity need, how
likely are they to overrun, and which mixes of cases use the time best?

**Table.** One row per case that was done. `session` says which list it was
on, the same on every case of that list. `start` and `end` are when the case
started and finished. `session_start` and `session_end` are when the session
was planned to start and end, the same on every case of a session.
`procedure` is what was done; each procedure with ten cases gets durations
of its own, and the rest share one set. `surgeon` and `planned` (the minutes
each case was booked for) are optional.

With `outcome`, the table is one row per case that was booked, whether or
not it went ahead. `completed` names the values that mean the case was done.
`absent` names those that mean it did not go ahead for a reason that has
nothing to do with how full the list was: the patient did not come, or the
case was cancelled. `deferred` names those that mean it was put off because
the list ran out of time. Only cases that were done need a start and an end.

**Other inputs.** `risk` is the chance of a session overrunning that you
accept, 0.2 for one list in five. `session_length` is the minutes to plan
for, the commonest in the table unless given. `needed` is treatments a week
to deliver, for instance the figure `waiting_list` gives for a target.
`scenarios` change the time between cases (`Scenario(turnaround=0.8)`) and
how late lists start (`Scenario(late_start=0.5)`). `absent_rate` is the
share of bookings that do not go ahead, as an assumption, where the table
cannot show it. `extra` is how many cases to try booking beyond the rule
where some do not go ahead, one unless told otherwise. `late_finish=False`
applies a stopping rule. `gap_minutes` is the time between cases where the
table has no session with two. `overrun_cost`, `unused_cost` and
`session_cost` price each way of booking; nothing is priced unless you give
them.

**Gives.** One row per session as it ran: cases, minutes operating, how late
it started, how far past the planned end it finished. In the headline: how
often sessions overran, the time to leave free for the risk accepted, the
cases per session that gives, and, with `needed`, the sessions a week it
takes, booked as now and booked to the rule. `details["durations"]`: what
each procedure takes and what to book it at, against what is booked now.
`details["booking rule"]`: for each amount of time left free, the chance of
overrun and the cases per session. `details["booking guide"]`: the mixes of
cases that fill a session at the risk accepted, fullest first.
`details["replay"]`: how often the lists as they were booked should have
overrun, against how often they did.

**How it works.** A booked list is run many times. Each case takes a time
that a case of that procedure really took, each gap a gap that really
passed between two cases, and the start is as late as a session really
started. The share of runs that end after the planned end is the chance of
overrun. The booking rule takes the work as it comes, in the proportions
the table shows, books each case at its procedure's average plus the average
gap, allows for the average late start, and when the next case would leave
less than the buffer free, closes the session and opens the next with that
case. No case is dropped for being awkward to fit, so what is done is in the
proportions of the work. "Booked as now" is cases per session in the
sessions of the length planned for, and is not given if the table has none.
No sessions needed are given for a rule that misses the risk asked for, or
when a procedure is longer than the session.

**When bookings do not go ahead.** How often is learned by procedure. A
patient who does not come takes no time, the cases after move up, and the
booking comes round again, so the cases completed stay in the proportions
of the work. Booking one more than the rule allows completes more and
overruns when everyone comes: both are in `details["booking rule"]`, with
cases booked, completed, absent and deferred for each way of booking, and
the one recommended is the one that completes most within the risk
accepted. A case put off because the list ran out of time is a result of
the booking, not chance, so it is never a reason to book more. With a
stopping rule, a case is not started if it could not be expected to end by
the planned end. It is counted as deferred and is the first case booked into
the next session, and again until it is done. So the stopping rule changes
how many sessions the work takes and never which work is done: overruns
fall, and are paid for in sessions. A procedure that could never start,
because it is too long for the earliest a session begins, means the work
cannot all be done: nothing is recommended, in the headline or in any
table, and a check says why. So does a procedure longer than the session,
and a case put off so often that the simulation could not follow the work
to its end. The same
holds for a procedure that was booked and never completed, since nothing
shows how long it takes; a rare one shares the durations of the other rare
procedures instead.

**Scenarios.** Each is booked afresh, as by someone who knows of the change.
`chance of overrun with the booking unchanged` is for the lists exactly as
the baseline books them, with only the day running differently: what the
change does before anyone rebooks. The ranges come from forty readings of
the history, each of which learns again how long cases take, the gaps, the
late starts and, where it is learned, how often bookings do not go ahead.

**Costs.** Give what a minute over costs, what a minute unused at the end
costs, and what a session costs. Each way of booking is then priced, per
session, per completed treatment and per week, and the cheapest per
completed treatment within the risk is recommended. Without `session_cost`
the figure is a score for comparing and is called one.

**Needs** ten sessions at the very least; fifty before how often lists
overran is known at all well.

**Will not work when**
- your table holds only the cases that were done. It cannot show how often
  a booking does not go ahead: give `outcome` with a row for every booking,
  or `absent_rate` as an assumption, or every booked case is taken to happen;
- whole sessions are lost, a cancelled case is replaced by another patient,
  or the time lost to a cancellation is known. A missed slot is taken to be
  used at once by the next case; gaps are as the table shows them;
- patients who do not come are more likely not to come again. Each booking
  is independent;
- you want to know which patients to book. It says which mixes of procedures
  fit, not who;
- the order of cases matters, as when a long case must go first. Only the
  time the whole list takes is modelled;
- cases on a list run slow together, as with one slow surgeon or a late
  anaesthetist. Cases are taken to be independent; the replay check fails
  when lists overran more often than that allows;
- emergencies interrupt lists, or the constraint is recovery or ward beds
  and not theatre time;
- sessions are of many lengths. One length is planned for at a time;
- the work waiting is a different mix of procedures from the work the table
  shows. Sessions needed assume the table's mix;
- you want the national measure of theatre use. The share of session time
  spent operating here is cases' own minutes over planned minutes, with no
  cap and no allowance.
