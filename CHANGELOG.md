# Changelog

## 0.8.4 (unreleased)

Four faults in `sessions` found by review of 0.8.3.

### Fixed

- **Unchanged booking under a stopping rule drifted.** With
  `late_finish=False`, a case the changed day turned away was booked into
  the next list, so later lists were no longer the baseline's. The
  baseline's own day now decides which cases are booked again, and the
  changed day is only scored on those lists. In the reviewer's example the
  exact answer is 12.5%; 0.8.3 gave 17.8% and this gives 12.2%. A scenario
  that changes nothing now gives exactly the baseline's chance.
- **A line of work cut short could pass for the whole of it.** Cases put
  off are followed for six bookings per case in the line (three in 0.8.3).
  Where a line still has cases waiting, or more put off than it can hold,
  that way of booking is marked in `details["booking rule"]`, is never
  recommended and has no sessions needed or weekly cost. If no sound way
  is left, nothing is given and the check "every line of work was followed
  to its end" fails. In the reviewer's stress test, where long cases can
  start one day in a thousand, 0.8.3 said 16,052 sessions a week with a
  clean result; the right answer is 30,030 and nothing is now given.
- **A procedure longer than the session was refused in the headline and
  priced in the tables.** The booking rule table still gave sessions and a
  weekly cost, the headline still gave a buffer and a cost per treatment,
  and scenarios still gave cases per session. One decision on whether the
  work can be done now governs all of them.
- **A way of booking that completes nothing is never recommended.**

### Changed

- `synthetic.make_theatres(absent=...)` adds a `booking_id` column. Two
  patients who miss the same procedure on the same list are two bookings,
  and without it they looked like copied rows. The table with no absences
  is unchanged.
- With a stopping rule, the assumptions no longer say that the order of
  cases does not matter or that the day never changes what is booked:
  under that rule both do.

## 0.8.3

Five faults in `sessions` found by review of 0.8.2. Two of them changed
answers: the stopping rule, and the unchanged-booking column of scenarios.

### Fixed

- **The stopping rule could change which work was done.** With
  `late_finish=False`, a case put off was counted and then forgotten. Long
  cases are the ones put off, so short cases stood in for them, and the
  sessions needed were for a different mix of work than was asked for. In
  the reviewer's example, where no long case could ever start, 0.8.2 gave
  93 sessions a week and a clean result for work that cannot be done. A case
  put off is now the first booked into the next session, and again until it
  is done, so the cases completed stay in the proportions of the work. It is
  a permanent property of the simulator, with a test. On a synthetic
  year of theatre lists with one booking in ten not going ahead, 50
  treatments a week under the stopping rule now need 16.3 sessions where
  0.8.2 said 15.3.
- **Work that cannot be done is said to be so.** A procedure too long, at
  its average, to start even when a session begins at its earliest is never
  started under the stopping rule. Then no buffer, cost or number of
  sessions is given, no reading of the history counts towards the ranges,
  and the check "the stopping rule lets every procedure start" fails. A
  scenario that starts lists on time can make the work possible again, and
  its row then has figures where the baseline has none.
- **"Chance of overrun with the booking unchanged" rebooked the lists.** It
  held the buffer and let the cases be chosen again under the scenario. It
  now keeps the lists exactly as the baseline books them and changes only
  the day. In the tutorial, a quarter off turnaround takes the unchanged
  lists from 19.7% to 14.4%; 0.8.2 showed 20.3%, the wrong direction.
- **Procedures that were booked and never completed disappeared** from
  `details["outcomes"]`, which then added up to fewer bookings than the
  headline. Such a procedure has no durations to learn. A rare one (under
  ten bookings) shares the durations of the other rare procedures where
  there are any. Otherwise it has its own row, the check "every booked
  procedure has a completed case" fails, and no rule or number of sessions
  is given. It no longer sets the absence rate used for other procedures.
- **Ranges left out the uncertainty in attendance.** Where how often
  bookings do not go ahead is learned from the table, each of the forty
  readings now learns it again from the bookings on the sessions it drew.
  An `absent_rate` given stays fixed.
- **The chart joined different numbers of extra bookings into one line.**
  There is now one labelled line for each, in both backends.

### Changed

- With a stopping rule, `sessions` takes about three times as long, since
  each line of work is followed until its put-off cases are done. Without
  one, results are identical to 0.8.2 apart from the two scenario columns
  and the ranges where absence is learned.
- The scenarios table has `extra cases booked` where some bookings do not
  go ahead.

## 0.8.2

Bookings that do not go ahead, extra bookings, a stopping rule and costs in
`sessions`, and nine faults found by review of 0.8.1.

### Added

- **`outcome=` in `sessions`**: one row per case that was booked, with what
  became of it. `completed=`, `absent=` and `deferred=` say which values
  mean done, did not go ahead, and put off because the list ran out of
  time. How often a booking does not go ahead is learned by procedure. A
  patient who does not come takes no time and the cases after move up; the
  booking comes round again, so the cases completed stay in the proportions
  of the work. Sessions where nothing went ahead stay in every count.
  `absent_rate=` gives the rate as an assumption where the table cannot
  show it, and is labelled as one.
- **A deferred case is never treated as chance.** It is a result of how the
  list was booked. Counting it as an absence would make overbooking look
  safer than it is, so it is reported and otherwise left out.
- **Extra bookings.** Where some bookings do not go ahead, `extra=` cases
  (one by default) are tried on top of what the rule allows. For every way
  of booking, `details["booking rule"]` gives cases booked, completed,
  absent and deferred per session, the chance of overrun, mean minutes over
  across all sessions, and minutes unused at the end. The way recommended
  is the one that completes most within the risk accepted.
- **A stopping rule.** `late_finish=False`: a case is not started if, at
  its average length, it would end after the planned end. Overruns fall and
  the cases not done are counted as deferred, so the trade is visible.
- **Costs, only where supplied.** `overrun_cost`, `unused_cost` and
  `session_cost` price every way of booking per session, per completed
  treatment and per week; the cheapest per completed treatment within the
  risk is then recommended. Nothing is assumed about them. Without
  `session_cost` the figure is called a loss score.
- **`gap_minutes=`** for the time between cases where the table has no
  session with two.
- `details["mix by session length"]` where sessions were planned at more
  than one length, and `details["outcomes"]` with `outcome`.
- `ht.synthetic.make_theatres(absent=)`: the same bookings, with a known
  share not going ahead.

### Fixed

- **The seed could change what was booked.** The rule planned on the
  average gap and late start of that run's random draws, so four
  fifty-minute cases that exactly fill four hours were booked as four on
  some seeds and three on others: 15 sessions or 20. It now plans on the
  averages in the history. The seed changes how the day runs and never what
  is booked.
- **"Booked as now" could price work those sessions never did.** With
  four-hour sessions of short cases and eight-hour sessions of long ones,
  four-hour sessions were said to need 10 where 24 is the least possible.
  No figure is given when sessions of the length planned for never did a
  procedure that is part of the work, a check fails, and the mix by session
  length is shown.
- **A table of single-case sessions was taken to have no turnaround.** A
  measured gap of nothing is now told from no measurement: a check fails,
  and `gap_minutes=` supplies one.
- **The booking guide stopped at 25 mixes without saying so.** All are
  returned.
- **A buffer was recommended for a risk that could not be met.** It is
  withheld along with the sessions needed.
- **Readings of the history that gave no rule still counted in the
  ranges.** Only those that give one count, the headline says how many of
  the 40 did, and a range from fewer says so.
- The scenario table's baseline has its sessions needed; a line of work
  that exactly fills one session is no longer counted as none; and no work
  needs no sessions whatever the lists are like.

### Changed

- Every figure from the booking rule moves slightly, because it now plans
  on the history's averages. On the tutorial: 3.19 cases per session and
  16.2 sessions needed, against 3.17 and 16.3.
- With a risk that cannot be met, `cases per session booked that way` and
  `chance of overrun booked that way` are no longer in the headline;
  `least chance of overrun any way of booking gives` is.
- `sessions` takes about two seconds on a year of lists where it took half
  a second: each of the 40 readings now weighs every way of booking.

### How it tested

The worked example is arithmetic: four-hour lists, hour-long cases, nine
in ten attending. Four booked complete 3.6 with no overruns and 24 minutes
unused; five complete 4.5, overrun 59.049% of the time (0.9 to the fifth),
by 35.43 minutes on average. With a stopping rule five complete 3.90951
and defer 0.59049. All are reproduced within Monte Carlo error on three
seeds. With everyone attending, the results are those without the outcome
column, exactly.

### Known limits

- A missed slot is used at once by the next case, and gaps are as the table
  shows them. Replacement patients, time lost to a cancellation, and whole
  sessions lost are not modelled.
- Each booking is independent: someone who did not come is no more likely
  not to come again.
- Sessions needed are an average, not a whole-number rota, and there is no
  chance attached to a given number of sessions completing the work.
- The replay is still on the lists the durations were learned from. A test
  on sessions held back by date is not built.
- The booking guide takes every booked case to go ahead.
- Deferred cases are not priced.

## 0.8.1

Nine faults in `sessions` found by review of 0.8.0. The first changes its
main answer.

### Fixed

- **The booking rule dropped the cases that were awkward to fit, and so
  claimed capacity that does not exist.** When a case would not fit, the
  session was closed and that case was thrown away; the next session
  started from a fresh draw. Long procedures were lost more often than
  short ones. With 108 twenty-minute cases and 12 four-hour cases a week,
  where 21 four-hour sessions is the least that perfect packing allows, it
  said 18.7, with every check passing. On the tutorial lists cataracts were
  49% of what it booked against 44% of the work, and bowel resections 2.6%
  against 4.7%. A case that does not fit now opens the next session, so
  every case is done and the cases booked are in the proportions of the
  work. On the tutorial the rule's cases per session go from 3.41 to 3.17
  and its sessions needed from 15.2 to 16.3, against 16.5 as booked now:
  the saving 0.8.0 showed was almost all this fault.
- **"Booked as now" pooled sessions of every length.** With four-hour
  sessions of eight cases and eight-hour sessions of sixteen, the sessions
  of four hours needed for 48 treatments came out as four; it is six. Only
  sessions planned at the length asked for are counted, and if the table
  has none, no figure is given.
- **Two procedures with the same recorded times ran slow together.** Their
  random numbers were chosen by their data alone, so identical data meant
  identical numbers: a list of one of each, where each takes 90 or 140
  minutes, overran in half the runs where the truth is a quarter. Pools
  with the same data are now told apart, and the replay is affected the
  same way.
- **Sessions needed were given for a rule that missed the risk asked for.**
  Where no buffer brings the chance of overrun down to `risk`, the check
  failed but the headline still divided by a rule with a 40% chance. The
  figure is now withheld, with the reason, as it is when a procedure takes
  longer on average than the session.
- **A procedure longer than the session vanished from the workload.** It is
  now booked on its own, counted, and named in a failed check.
- **A session that fits exactly forty cases crashed the booking guide**, and
  **the replay ignored cases after the fortieth.** Both now look as far as a
  session of that length could hold.
- **Booked times were compared with all cases, not those that had one.**
  `booked less taken` is now case by case, where a booked time is recorded,
  with a count of how many that is. Infinite booked minutes are refused.

### Added

- A permanent property, tested on four sets of lists: over many sessions,
  the share of each procedure booked equals its share of the work coming
  in, within 1.5 points.

### Changed

- **Every figure from the booking rule moves**: the buffer, cases per
  session booked that way, sessions needed booked to the rule, and the
  scenario table. The booking guide and how the lists ran do not, apart
  from mixes that include two procedures with identical times.
- The assumptions now say that sessions needed take the activity to have
  the table's mix of procedures.

## 0.8.0

Theatre sessions.

### Added

- **`ht.sessions`: how many sessions does the activity need, how likely are
  they to overrun, and which mixes of cases use the time best?** One row per
  case that was done: its session, when it started and ended, and when the
  session was planned to start and end; optionally the procedure, the
  surgeon and the minutes it was booked for.
  - **How the lists ran**: cases per session, the share of session time
    spent operating, how often and by how much sessions overran, late
    starts, and the time between cases. One row per session in the table.
  - **Sessions needed.** Give `needed=` a number of treatments a week, such
    as `unbooked treatments per week needed` from `waiting_list`, and it
    says how many sessions that takes, with a range: booked as the lists
    are now, and booked to a rule.
  - **The booking rule and its trade-off.** Book each procedure at the
    minutes it takes on average plus the average gap, allow for the average
    late start, and stop when the next case would leave less than a buffer
    free. `details["booking rule"]` gives the chance of overrun and the
    cases per session for every buffer; the headline gives the least buffer
    that meets the `risk` accepted.
  - **A booking guide**: every mix of the commonest procedures that fits a
    session at that risk, where one more case of anything would not,
    fullest first.
  - **Durations**: what each procedure takes, the time that covers most
    cases, what to book it at, and, with `planned=`, what is booked now.
    With `surgeon=`, where a surgeon's times differ from the procedure's.
  - **A replay.** The lists as they were really booked are run on what
    their cases usually take, and the share expected to overrun is put
    beside the share that did. If lists overran more than chance allows,
    cases on a list are not independent and a check fails, saying which way
    the chances here are wrong.
  - A booked list is run by drawing times cases really took, gaps that
    really passed and late starts that really happened. Nothing is fitted
    to a curve. Random numbers are chosen by the data, so renaming
    procedures changes no number.
- **`Scenario` has two new settings** for sessions: `turnaround` multiplies
  the time between cases and `late_start` multiplies how late lists start.
  Other tools refuse them by name. Existing scenarios are unchanged.
- **`ht.synthetic.make_theatres`**: theatre lists made one case at a time by
  separate code, with known durations by procedure and surgeon, turnaround
  and late starts.
- A seventh tutorial notebook, `07_theatre_sessions.ipynb`, which takes the
  six questions in a row from a waiting list to a theatre plan.

### How it tested

On lists where every case, gap and late start is fixed, cases per session,
the buffer, the guide and the sessions needed are the arithmetic exactly.
On the synthetic lists, each procedure's average is recovered within 8%,
and the chance of overrun for every mix in the guide is within 0.05 of the
truth drawn directly from the generator, which gives one surgeon to a
session where the tool treats cases as independent.

### Known limits

- **Every booked case is taken to happen.** Cancellations on the day and
  patients who do not arrive are for 0.8.1. Until then cases per session
  are a little high and sessions needed a little low.
- Cases on a list are taken to be independent. The replay detects when they
  are not; it does not correct for it. Its test is on the same lists the
  durations were learned from.
- One session length is planned for at a time.
- It says which mixes of procedures fit, not which patients to book, and
  the order of cases is not modelled.
- The guide combines the six commonest procedures.

## 0.7.3

Six faults in 0.7.2 found by review, all in what was reported or checked.
No forecast changes.

### Fixed

- **People who joined not yet available were left out of every reported
  addition.** With ten joining a week, each unavailable for three weeks,
  the headline said 0 added a week and 0 treatments to hold the list level,
  the weekly flows did not reconcile, and the group summary was wrong, with
  every check passing. The forecast itself had them; the headline, the
  flows, the group summary and the steadiness check now do too.
- **With bookings, the treatments needed could read as none.** Ten booked
  for next week and a target the bookings alone meet gave "0 treatments per
  week needed", which is the unbooked part. There are now three figures:
  `treatments per week needed` (the total), `already booked per week`
  (bookings before the target date, averaged over the weeks to it) and
  `unbooked treatments per week needed`. `details["activity needed"]` has
  the same three at every level tried. Without bookings nothing changes.
- **The chance of treatment in `details["treatment order"]` was out of
  everyone on the list**, where the engine learns it from those who could
  have been treated. A service that treats everyone the week they become
  available showed 16.7%, not 100%. The table now uses the engine's
  denominator, in a column named `on the list and available in a week`
  when `available_from` is given.
- **A booking before the date someone is available from passed every
  check.** The booking is still kept, and a new check fails:
  `nobody is booked before the date they are available from`. Such a person
  is counted in both `waiting now with a date booked` and
  `waiting now and not yet available`.
- **`waiting_list_counts` accepted a snapshot that could not be.** Fifty
  waiting, all for less than a week, with ten joining a week: the total
  balances and forty of them cannot have joined. A new check,
  `recent waits fit within recent additions`, compares at every length of
  wait the number who have waited less than that with the number who joined
  in that time.
- **A snapshot taken part-way through the last week silently moved every
  week of the history.** A new check,
  `the snapshot is at the end of a complete final week`, fails and says how
  the counts were read.

### Changed

- `waiting now and not yet available` counts everyone whose date falls in a
  later week, including those who are booked.

## 0.7.2

Booked and unavailable patients, waiting lists from counts, and five faults
found by review of 0.7.1.

### Added

- **`booked=` in `waiting_list`**: the date a pathway is booked to be
  treated. Someone waiting with a date still to come is treated in the week
  it falls in, is in nobody else's draw, is not removed, and is not moved by
  any scenario. **A booked treatment uses one of its week's treatments**:
  the week treats as many as the history shows, the booked among them. That
  is the default because the history's activity already includes everyone
  who was booked; `booked_in_activity=False` treats them on top. Where a
  week has more booked than the history ever treated in a week, all are
  still treated and a check fails. A date that has passed for someone still
  waiting fails another, and they are treated as having none.
  `details["bookings"]` lists the bookings by week.
- **`available_from=` in `waiting_list`**: the date before which a pathway
  cannot be treated. Until the week it falls in, the pathway waits, is
  counted in every threshold, and can leave untreated, but is not in the
  draw. The chance of treatment at each length of wait is learned only from
  those who could have been treated, and new arrivals are held back for as
  long as those of the week drawn were. A check fails if the history shows
  people treated before their date.
- **`ht.waiting_list_counts`**: the same forecast, scenarios and search
  from weekly counts (additions, treatments, optionally removals) and one
  snapshot of the list by weeks waited. Counts cannot show who was treated,
  so treatment is longest first, and the forecast of long waits is the
  fewest that activity could leave: a floor. The size of the list does not
  depend on the order. Past list sizes are worked back from the snapshot,
  and counts that do not fit it are refused.

### Fixed

- **A share target met exactly was reported as missed.** With 93 of 100
  inside 18 weeks and a target of 93%, the chance of meeting it was 0% and
  more activity was recommended: `1 - 7 / 100` falls a hair short of
  `0.93`. The share is now counted in whole people.
- **The activity found was rounded to one decimal**, so three levels tried
  (9.75, 9.81, 9.84) all showed as 9.8, and the headline's 9.8 was not the
  9.84 its chance belonged to. Every digit is kept in the headline and in
  `details["activity needed"]`; printing rounds for the eye.
- **Asking for a longer forecast changed the earlier weeks.** The same
  list, seed, target and date gave a 9% chance with `weeks=13` and 15% with
  `weeks=26`. Random numbers are now drawn a week at a time, and a draw no
  longer depends on how many empty weeks of waiting lie beyond the longest
  waiter. A longer forecast begins exactly as the shorter one did.
- **Renaming a group could still change the numbers** where two groups had
  the same number waiting and the same weeks on the list but different
  histories. A group's random numbers are now chosen by everything counted
  about it. The same is now true of priorities: renaming them changes
  nothing.
- **An exit after `period_end` with no outcome was refused**, though the
  extract cannot know of it. The extract is cut first, and outcomes are
  checked only for exits before it.

### Changed

- **Every `waiting_list` forecast moves a little**, within its own range:
  the random numbers are drawn in a different order to make the two fixes
  above possible.
- `treatments per week needed`, `more than now` and `fewer than now` in the
  headline are no longer rounded to one decimal.

### How it tested

The new columns and the counts tool are tested on lists built so that the
answer is arithmetic, and on the three properties everything else is held
to: every week reconciles, nothing goes negative, the same data gives the
same answer in any order under any names. Counts and pathways from the same
synthetic list agree on its size now, in every past week, and within 3% six
months out.

### Known limits

- Bookings are not cancelled or moved, and new bookings are not forecast.
- There is no synthetic list with bookings or unavailable patients made by
  separate code: these two are tested by arithmetic, not by recovery of a
  known truth.
- `waiting_list_counts` has no groups, needs the snapshot in whole weeks,
  and takes everyone to join with no time on the clock.
- Holding people back needs memory in proportion to how far ahead anyone
  is held: a list with many groups, a year's delays and many runs is slow.

## 0.7.1

Faults found by two reviews of 0.7.0: one that ran `waiting_list` against cases
with known answers, and one that read the code of the whole package.

### Fixed

- **The learned order of treatment could invent long waits.** Ten joining a
  week and every one treated exactly five weeks later was forecast with 17
  people waiting six weeks or more, a range of 13 to 22, and every check
  passing. Weeks waited were joined into bands until each held enough
  treatments, which joined the weeks before five, in which nobody is ever
  treated, to week five, and so gave some of the treatments to people who
  never get them. Bands are now made the other way: every week waited
  starts on its own, and the two neighbours that agree best are joined,
  until each band has enough events or clearly disagrees with both
  neighbours (by chance, one time in a thousand). Weeks in which plenty
  waited and nobody was treated stay a band of their own with a chance of
  nothing. Removals are banded the same way.
- **The search stopped at half of present activity.** Asked for at most 130
  waiting, where two treatments a week would do, it said five; it said five
  where none were needed. It now tries down to no treatments at all.
- **"Treatments per week to hold it there afterwards" promised what was not
  tested.** It was additions less removals in the weeks before the date,
  which cannot say whether a target on long waits stays met. It is now
  called what it is, `net additions per week approaching the target date`,
  and the assumptions say that keeping the target met was not tested.
- **A list that shrinks untreated gave negative treatments.** "Treatments
  per week that would hold the list level" was -3. It is 0, and the
  assumptions say the list shrinks with no treatments at all.
- **Copied rows were not reported.** The check was given the number of rows
  where it wanted the number of columns used, so it never ran.
- **`treated=1` was refused where `treated=[1]` worked**, because 1 was
  taken for `True`. `treated=True` still means every exit, and only with no
  `outcome` column.
- **With no outcomes, the scenario table reported 0 treated a week.** The
  columns about treatments are left out when nothing is known of them.
- **`synthetic.make_waiting_list(after={"additions": ...})` changed the
  history before the change.** Extra pathways drew from the same stream of
  random numbers as everyone else. They have their own, so everything
  before the change is the same pathway for pathway, and everyone who joined
  still joins. Lists made without `after` are unchanged.

- **The search could refuse a figure because of scatter.** Two levels of
  activity under 1% apart gave chances of 0.775 and 0.710 from 200 futures,
  and that was read as more activity making things worse. Found while
  checking these fixes. A fall now counts only beyond what that many futures
  would show by chance.

Found by a second review, which read the code of 0.7.0:

- **A scenario in one group moved the forecast of every other group.**
  Groups drew from the same streams of random numbers, and a draw uses more
  or fewer of them as the list it is made from grows or shrinks; a one-off
  check of the list also drew from the stream for ordinary removals. Each
  group now has its own stream for each source of chance, chosen by the
  group's data and not by its name or its place in the order. A scenario
  for one specialty leaves the others exactly as they were, run by run, and
  renaming the groups changes no number.
- **`forecast` widened its ranges with an approximation to Student's t**
  that fell short when a method had been tested on very few earlier
  periods: 5.57 where the exact figure is 6.31 with one, 2.88 for 2.92 with
  two, and under 0.002 out from four. It now uses the exact one that
  `impact` and `trajectory` use, from one shared module. Forecast ranges
  from one or two earlier tests are wider; others move in the third decimal
  place or not at all.
- **`Scenario`**: `admissions` and `stay` refused numpy numbers that every
  other setting takes, and accepted infinity. The same groups named in
  another order gave a different key.
- **`data_quality`**: a row that starts while an open row for the same
  person is still running was not counted as an overlap; only rows with an
  end were looked at. And the check for thin weeks, which counts weeks,
  showed that count as a share of rows: the share is now left empty.
- **`occupancy`**: a stay ending exactly as the period starts was reported
  as in progress at the start, though it was rightly left out of the count.
- **Printing**: a headline value below 0.0001 printed as 0. **Excel**: two
  details whose names differ only in case were given the same sheet, which
  Excel refuses.
- **`queue`** worked Erlang's formula up from nothing for each number of
  servers it tried. It now carries it along: the same answers, in one pass.
- README said eleven tools and alpha (0.6); two principles were numbered 16.

Looked at and left: the emergency department's check of its own queue
against the formula, run in every call, takes under a tenth of a second.

### Changed

- **Every `waiting_list` forecast moves a little**, within its own range,
  because the random numbers are now drawn group by group.
- The bands in `details["treatment order"]` and `details["removals"]` are
  different, so forecasts of the long waits move a little. On the synthetic
  list the forecast a year out moved from 4,954 to 4,951 waiting and from
  167 to 158 waiting 52 weeks or more.

### How it tested

On 120 synthetic lists the 90% ranges held what happened 86% to 89% of the
time, as before. The reviewer's theatre example (144 waiting, two sessions a
week for twelve weeks, three booking patterns) gives the three reference
answers exactly, in 0.7.0 and here.

### Known limits

- The number treated in a week comes from the history, not from how long
  each person has waited. A service that treats everyone after a set time is
  forecast with the right list and the right order, but a busy week of
  joining leaves a few waiting longer than anyone has in the history.

## 0.7.0

Waiting lists.

### Added

- **`ht.waiting_list`: where will the list be, who on it will have waited
  too long, and what activity would bring it to a target?** One row per
  pathway: when it joined the list, when it left, how it ended, and when the
  wait began if that was earlier (`clock_start`). The list is rolled forward
  a week at a time by weeks waited.
  - **How many are treated and who is picked are kept apart.** Who is picked
    is learned as the chance of treatment in a week at each length of wait,
    among those then waiting, for each priority where there is enough
    history. Treatments are shared out in that proportion without ever
    taking more than are there. A change in who is picked never changes how
    many are treated: with the same additions and no removals, the list is
    the same size in every order, week by week. The learned order is in
    `details["treatment order"]`.
  - **Three orders**: `"as now"`, `"longest first"` and `"priority then
    longest"` (which needs `urgent_first`, because which priority comes
    first cannot be read from its name).
  - **Removals without treatment** are a separate way of leaving, with their
    own chance by weeks waited. Nobody leaves twice.
  - **`details["approaching thresholds"]`**: already over each threshold,
    and crossing within 4 and 13 weeks.
  - **A target, with a chance.** `target` and `by`, with `over=52` (the
    number waiting 52 weeks or more), `within=18` (the share waiting less
    than 18) or neither (the size of the list). The result gives the chance
    of meeting it as things are, the treatments a week that meet it with the
    `confidence` asked for, how many would hold the list level, and how many
    would hold the target afterwards. If more activity does not steadily
    improve the measure, or no amount tried reaches it, no figure is given
    and a check fails.
  - **Ranges** come from simulated futures, each of which also re-reads the
    history from its own resampling of the weeks, so they allow for the
    rates and the recent level being known only roughly.
  - No standard is built in. Thresholds are whatever is asked for, and a
    threshold has one meaning: that many whole weeks or more since the clock
    started, counted at the end of each week.
  - Without `outcome`, exits are counted and carried forward as exits, and
    anything about treatments, a target or an order is refused until the
    table says which exits were treatments (`treated=True` says all were).
- **`Scenario` has four new settings** for waiting lists: `treatments`,
  `removals`, `validation` (a one-off check that removes a share of the
  list) and `order`. `admissions` multiplies additions. The other simulators
  refuse them by name, as `waiting_list` refuses theirs. Scenarios that do
  not use them are unchanged, to the last digit.
- **`ht.synthetic.make_waiting_list`**: a list for three specialties made
  patient by patient, by different code from the tool, with known rates and
  a known order of treatment. `after=` changes treatments, additions,
  removals or the order part-way through, leaving everything before and the
  additions themselves untouched, so what a scenario should give is known.
- A sixth tutorial notebook, `06_waiting_lists.ipynb`.

### How it tested

On 160 synthetic lists, forecast from two years and compared with what
happened next, ranges stated at 90% held the size of the list 86% of the
time at six months and 87% at a year, and the numbers over 18 and 52 weeks
87% to 92%. The average error in the size of the list a year out was 0.2%.
On 40 lists, the activity the search asked for at a confidence of 80% met
the target in 78% (list size) and 80% (waits over 52 weeks) of what really
happened.

### Known limits

- **No season and no trend.** Each forecast week takes its additions and its
  number of treatments from one week of the history. Choose `history` to
  cover the weeks you expect to continue. A check fails when the first and
  second halves of the history differ.
- Everyone waiting is taken to be available: no booked dates and no periods
  of unavailability. Planned for 0.7.1, with input from weekly counts.
- Groups do not share treatments.
- The mix of new arrivals, by time already on the clock and by priority, is
  that of the history.
- The ranges are a little narrow: 86% to 92% where 90% is stated.
- A priority with fewer than 20 exits in the history takes the rates of its
  whole group, and the assumptions say so.

## 0.6.3

Two faults found by review of 0.6.2, and the same two looked for in the other
tools.

### Fixed

- **`trajectory` could report a chance below 0 or above 1.** A list of about
  12,000 against a target of 400 gave -172% for "at most" and 272% for "at
  least", with every check passing. The area under Student's t was added up
  on a grid that became too coarse when the target was very far from the
  forecast. It is now added up over an angle, by Simpson's rule, and agrees
  with the exact formulas for 2 and 3 degrees of freedom to 15 figures. The
  range in `impact` and `trajectory` rests on the same sum.
- **A share could be forecast above 100%.** The average of a yes-or-no
  column, four years rising towards 100%, was forecast at 100.56% with a
  range to 102%, in `forecast` and in `trajectory`. A share is now held
  between 0 and 1 in the forecast, its intervals and the planning figure,
  and in the forecasts made to test each method, so a method is judged on
  what it would really have said.
- **`trajectory` accepted `target=95` for a yes-or-no column.** It is
  refused, and the message says `target=0.95` was probably meant.
- **`impact` drew the expected line for a share above 1**, and **`spc` drew
  the upper limit for a yes-or-no average above 1.** Both stop at 1. `impact`
  has a new check, shown only for a share, that fails when what it says
  would have been expected is itself above 1 or below 0.

### Changed

- In `trajectory`, what cannot be otherwise is no longer left to a sum. A
  share is "at most 1" and "at least 0" with a chance of 1, and a series that
  has never been negative is "at least 0" with a chance of 1.

A share is recognised only when every value in the column is True or False,
or 0 or 1. A percentage held as a number out of a hundred is not: nothing in
the numbers says that 90 is a percentage and not a count.

## 0.6.2

Four faults found by review of 0.6.1. Two bear on the waiting-list tool that
comes next.

### Fixed

- **`impact`: the units of a driver could still change the conclusion.** A
  comparator with nothing to do with the series gave a range of -3.4 to 23.4
  as recorded and 9.3 to 10.7 multiplied by a million, with every check
  passing. 0.6.1 put the columns on one scale to test whether the step could
  be told apart, but worked out how sure the step was on the original scale.
  Every column is now put on one scale once and stays on it. Neither the
  units nor the zero point of a driver changes anything, and `forecast` and
  `trajectory` are tested for the same.
- **`trajectory`: the course needed could go below nothing.** A list of 400
  with a target of none over the last four of ten weeks was planned through
  minus 71. The course now stops at nothing for a series that has never been
  negative, and is steeper before that, so the average over the target
  period is still the target: the list is cleared by week seven. The same is
  done at the other end for a share: the average of a yes-or-no column is
  never planned above 1. A course that reaches neither limit is unchanged.
- **`data_quality`: a run of missing weeks became the new normal and
  passed.** With five or more final weeks missing from a year, none was
  marked. What is usual for a week is now judged from the weeks around it
  that have rows in them. Runs of any length are marked, at the start, the
  middle or the end of a stated period, and so are nearly empty weeks inside
  a run. Weeks are judged only inside the span the table is meant to cover,
  so the scatter of long stays that leads up to a period is not marked.
- **`impact`: a series its pattern reproduces exactly gave a range that
  excluded no difference.** Rounding error was being read as variation. A
  straight-line plan, or any series with nothing left over, is refused by
  name.

- **A chart with exactly one marked point raised a NumPy deprecation warning**
  on matplotlib 3.10 and earlier with NumPy 1.25 or later (`spc` with one
  signal, `data_quality` with one thin week). The chart was right, but NumPy
  says the conversion behind the warning will become an error.

### Changed

- In `data_quality`, part-weeks at either end of the table no longer count
  towards what is usual for the weeks next to them. The `usual` column of
  `details["rows by week"]` can differ slightly near the ends.

## 0.6.1

Five faults found by review of 0.6.0. Two of them gave a wrong answer with
every check passing.

### Fixed

- **`trajectory`: following the course needed missed the target.** The change
  needed each step was the gap divided by the number of steps to the date,
  which reaches the target only in the last step. A target judged over a
  window is judged on an average, so that course fell short: with a four-week
  window it averaged 56.85% against a target of 57%. The course now changes
  by the same amount each step so that its average over the target period is
  the target. `change needed per ...` is a little larger whenever `window` is
  more than 1, and unchanged when it is 1. The chance of meeting the target
  was not affected.
- **`impact`: a driver that changed on the date of the change gave an answer
  decided by the driver's units.** Recorded as 0 and 1 the difference came
  out as 24.8; as 0 and 100, 0.005; the truth was 50, and every check passed.
  The two cannot be told apart from the data, and this is now refused by
  name. A driver that moves at nearly the same time is still worked out, but
  a new check, "the change can be told apart from the drivers", fails when
  the driver leaves under a quarter of what marks out the change.
- **`data_quality`: a whole week with no rows at the start or end of the
  period passed.** With `period_start` and `period_end` given, every week of
  the period is now looked at, including those with nothing in them. Without
  them a table cannot show that it should have begun earlier or run on
  later, and the guide says so.
- **`data_quality`: a column of `True` and `False` given as `value=` raised a
  NumPy error.** It is read as ones and noughts, as the other tools read it.
- **`trajectory`: with no forecast error, a forecast exactly on the target
  counted as a miss for `"at most"`.** A constant list of 400 against "at
  most 400" gave a chance of 0. Reaching the target meets it, in both
  directions.

### Changed

- `impact` refuses a series that follows its pattern exactly, with nothing
  left over. It used to say there were too few weeks.

## 0.6.0

Three tools for questions an analyst is asked every month, and a less tidy
synthetic hospital to try them on. Nothing that existed has changed: every
seeded result from 0.5.3 is the same.

### Added

- **`ht.impact`: did the change work?** Give a date, and it measures the level
  after it against what would have been expected. One model is fitted to the
  whole series (weekly pattern, season, a trend where there are two years to
  show one) with a single step at the date. The level is also allowed to
  wander from week to week, by an amount learned from the data. A series that
  keeps to its pattern gets a narrow range. One that drifts gets a wide one,
  because it would have moved anyway: on series built as a random walk with no
  change at all, a plain before-and-after model reported a change in 39 of 60,
  and this reports one in 7. `settle=` leaves out a bedding-in period;
  `drivers=` takes a comparator the change did not reach. The same sum is run
  at earlier dates as placebo tests, and a check fails if they find changes
  that were not there.
- **`ht.trajectory`: will we hit the target, and what would it take?** Give a
  target, a date and which way is good. It forecasts to the date and gives
  the chance of meeting the target on the present course, from how far out
  forecasts of the same length made at earlier dates turned out to be. Over
  150 synthetic hospitals the stated chances matched how often targets were
  met (stated 7%, 30%, 46%, 70%, 87%; met 12%, 27%, 50%, 75%, 85%), and the
  90% range held what happened 91% of the time. Beside the chance: the gap
  from the recent level, the change needed per week, and the biggest move of
  that kind in the history over the same length of time. `direction` has no
  default.
- **`ht.data_quality`: is this table fit to use?** One report of every fault
  the tools look for and some they cannot see, with rows counted and
  examples given. It refuses nothing and changes nothing. Dates the tools
  would refuse are reported with the reason, not raised.
- **`make_hospital(noise=, mess=)`.** `noise` makes the hospital itself less
  regular: demand that wanders, two outbreaks, one step in the level, all
  recorded in `truth["noise"]`. `mess` plants recording faults in the finished
  tables: copied rows, discharges never recorded, discharges with a date and
  no time, a ward renamed part-way, a ward spelt two ways, a thin week. They
  are listed in `hospital.faults`. Both are 0 by default, and at 0 the
  hospital is identical to the one in 0.5.3.
- A fifth tutorial notebook, `05_change_and_targets.ipynb`.

### Known limits

- The step is an hour, a day or a week. A monthly target is judged over four
  weeks (`window=4`).
- `impact` fits one step. A change that came in over months is averaged.
- `trajectory` forecasts the present course. It carries a trend forward only
  when two years of history show one, and a check fails when earlier
  forecasts all missed the same way.
- `impact` by the hour takes several seconds on a year of data.

## 0.5.3

One fault found in review of 0.5.2, with the reviewer's tests, as given, in
`tests/test_review_052.py`, and one improvement.

### Fixed

- **`ed`: whether a reshuffled copy could keep up was judged on the original
  mix of streams.** The copy's arrivals were used with the original table's
  shares and minutes. A copy with more of a slow stream has more work to do
  from the same number of patients; it was passed as able to cope, and its
  runaway queue went into the range. In the reviewer's case the top of a
  range for extra waiting fell from 717 minutes to 76 once the 32 overloaded
  copies in 100 were counted as such, and the check that reports them now
  fails as it should. The same fault let through baseline copies that could
  not keep up where streams take different amounts of clinician time.

### Changed

- **`ed`: the middle row of the sensitivity tables is the main answer.**
  `.details["if the minutes were different"]` and
  `.details["if the headcount were different"]` used shorter simulations, so
  the row for "no change" differed a little from the main result (10.1
  minutes against 11.6 in the reviewer's example). The other rows are now
  simulated for as long as the main run, so the three can be set side by
  side.

### Not changed

Every other result is the same as in 0.5.2.

## 0.5.2

Four faults found in review of 0.5.1. Each has the reviewer's test, as given,
in `tests/test_review_051.py`.

### Fixed

- **`compare(adjust=...)`: a count with many zeros was adjusted for in one
  band, which adjusts for nothing.** With 85% of patients at zero previous
  visits, every fifth fell on zero and the bands collapsed. Two sites with
  identical stays at every count came out 0.8 days apart, "adjusted", with
  every check passing. A value held by a fifth of the rows or more is now a
  band of its own, and the rest are cut into the bands that remain. A new
  check fails if a number still ends up in a single band.
- **`ed`: adding a scenario changed the baseline's range.** A reshuffled
  copy in which any scenario swamped the department was dropped for every
  scenario and for the baseline, which removed the busiest copies. Each
  scenario now stands or falls on its own in each copy; the baseline uses
  every copy it can. `.details["compared"]` says how many copies each range
  comes from and in how many the queue never settles, and a check fails for
  a scenario that loses more than one copy in twenty.
- **`ed` without `seen=`: a stream with no finished attendances was given no
  time after the clinician.** It now borrows the whole department's times,
  and a check fails and names it.
- **`ed`: a reshuffled copy that happened to leave out the only stream a
  scenario keeps raised `IndexError`.** That scenario is left out of that
  copy and counted.

### Changed

- Adjusted differences from `compare` change where a number adjusted for
  has one value on a fifth of the rows or more.
- Ranges from `ed` change where a scenario swamps the department in some
  reshuffled copies. They were too narrow before.

### Not changed

Every other result is the same as in 0.5.1.

## 0.5.1

Six faults found in review of 0.5.0, and two from a review of 0.4.3 that
reached us late. Each has the reviewer's test, as given, in
`tests/test_review_050.py` and `tests/test_review_043b.py`.

### Fixed

- **`ed`: a scenario naming `groups` was ignored when `group=` was left out.**
  It ran, changed nothing and passed every check. It is now refused.
- **`ed`: a whole stream with no first-seen times was given no time after
  being seen.** In the reviewer's case its simulated four-hour figure was
  98% against 71% in the table, with every check passing. Such a stream now
  borrows every group's times together, and a check fails and names it.
- **`ed`: a new check sets each group's simulated times beside its own.**
  The existing check compared only the whole department, which can match
  while one group is far out.
- **`ed`: scenario parts were checked one at a time.** Two rises of 50% on
  the same patients came out as exactly double, not 2.25 times. The limit of
  doubling now applies to the parts multiplied together, at the top of any
  range, stream by stream.
- **`ed`: a scenario with no arrivals raised `IndexError`.** One that leaves
  too few arrivals to measure a wait from is refused and says why. Taking
  one stream of several to nothing is still allowed.
- **`forecast(total=...)` passed its check when there was no range to check
  against.** With too little history to work out a range for the total, the
  check "the agreed total is one the history supports" now fails.
- **`forecast(total=...)` on a history of zeros raised `ZeroDivisionError`.**
  It is refused: there is no pattern to spread a total over.

- **`compare(adjust=...)`: a third group changed the adjusted difference
  between two others.** Numbers are adjusted for in five bands, and the
  bands were fifths of every row in the table. In the reviewer's case, B was
  0.6 days longer than A at every single age, and adding an unrelated site C
  turned the adjusted difference into -2.2. The bands are now fifths of the
  two groups being compared and nothing else, and
  `.details["adjustment bands"]` gives them for each comparison.
- **`beds`: a discharge after `period_end` changed the answer.** It was
  already counted as still in hospital, but its date still reached the
  random numbers, so an extract frozen at the cut-off and one taken later
  differed by a bed. Such discharges are now forgotten on reading, and an
  assumption says how many there were.

### Changed

- Adjusted differences from `compare` change where the table has three or
  more groups and a number is adjusted for. With two groups they are the
  same as before.

### Not changed

Every other result that 0.5.0 gave without one of these faults is the same.

## 0.5.0

The emergency department simulator, and the three improvements the 0.4.2
review put first.

### Added

- **`ht.ed`: an emergency department simulator.** Patients arrive as they did
  in your table, hour by hour through the week; wait in order of arrival for
  a clinician on duty; are seen; and then spend the rest of the time your
  table shows on things that need no clinician. Scenarios change the staff
  (`Scenario(staff=1)`, or 24 numbers for a change by hour of the day) or the
  arrivals, on the same simulated patients as the baseline. Ranges come from
  refits on whole weeks of the data drawn with replacement.
  - **With a first-seen time (`seen=`), capacity is learned from the table.**
    The rate at which patients are picked up while others are waiting is the
    department's capacity. With a rota, that gives how many patients an hour
    one clinician sees; with no rota, rough `minutes` are enough. The level
    is settled so that the simulated wait to be seen equals the recorded
    one. `.details["capacity"]` shows what was learned, hour by hour.
  - Without `seen`, you give both the rota (`staff`) and the clinician
    minutes per patient (`minutes`). Neither is guessed, and
    `.details["if the minutes were different"]` runs each scenario again
    with a fifth fewer and a fifth more minutes.
  - Checks: the simulated department matches the table; the queue reproduces
    Erlang's formula on a case with a known answer, every time it is run.
    With `seen`: the simulated wait matches the recorded one, hour by hour;
    the rota fits the capacity measured; the pick-up rate and the waits give
    the same capacity. Without: there is time left once waiting and the
    clinician are taken off; the waits the model produces can be seen in the
    table; no patient waits longer when staff are only added.
- **`ht.synthetic.make_ed`**: a synthetic department whose waits come from a
  real queue, simulated event by event by code that shares nothing with
  `ed`. The two agree patient by patient to the second, and `ed` is tested
  against the true effect of adding a clinician and of 10% more arrivals.
- **`Scenario(staff=...)` and `Scenario(capacity=...)`**, the first capacity
  changes: clinicians added or removed, and patients seen an hour
  multiplied. `beds` refuses both by name. Scenarios without them keep the
  keys, and so the random numbers, they had.
- **`spc`: limits that follow the denominator.** With `denominator=`, each
  point now has its own limits, wider where its denominator is smaller: a
  p-chart for a share, a u-chart for a rate, with Laney's correction so that
  large counts which vary more than chance do not mark every point. The
  centre is the total over the total.
- **`event_times`: how many people each figure rests on.**
  `.details["numbers followed"]` gives, along the curve and at each time
  asked about, how many were still being followed, had finished, or were lost
  sight of. The summary has `still followed at ...` for each time, and a
  check fails where a share rests on fewer than ten people.
- **`forecast(total=...)`**. `total="whole"` makes the groups add up to the
  whole in every step, each keeping its share. A number is a total you have
  agreed for the period: the forecast keeps its pattern and is scaled to it,
  and a check says whether the history supports that figure.
- `ht.demo()` writes a fourth notebook, on the emergency department, and a
  third example table.

### Changed

- **`spc` with `denominator=` gives different limits from 0.4.3**, for the
  reason above. Charts without a denominator, and `chart="changes"`, are
  unchanged. The check "the denominators are of similar size" now appears
  only where one set of limits still serves every point.
- **Printing a result rounds to about four figures** (`31.97`, not
  `31.966666666666665`). `.headline` and `.summary()` keep every digit.
- Charts: a legend wraps to the width of the figure and is no longer cut off;
  the `queue` chart counts servers in whole numbers; the `event_times` chart
  stops where the curves have all but run out, so a few very long waits no
  longer squash the rest.
- `forecast` and `ed` are the only tools with new arguments, and both are at
  the end.

### Not changed

Seeded results from `beds`, `occupancy`, `compare`, `queue`, `forecast`
without `total`, `event_times` and `spc` without a denominator are the same
as in 0.4.3.

## 0.4.3

Three faults in how random numbers were chosen, left over from the change in
0.4.2. Two could alter a bed number with every check passing.

### Fixed

- **Renaming an admission type could still change bed numbers when demand had
  busy and quiet spells.** Each type's spells were drawn in the alphabetical
  order of the types' names, so "acute" in place of "emergency" swapped them
  with the elective type's (188 core beds became 181 in the case reported).
  They are now chosen by the type's own data. The same applied to the busy or
  quiet year drawn for each type in a refit.
- **Two wards with the same daily history were simulated in step.** 0.4.2
  chose a stream's random numbers from its admission days and lengths of
  stay. Two wards matching on those got the same numbers, filled and emptied
  together, and their combined requirement was overstated (72 core beds for
  68 in the case reported). A stream is now identified by every stay's exact
  start and end. Streams identical to the minute still get separate random
  numbers, in name order: the one place a name decides anything, and it
  changes nothing for the hospital as a whole.
- **Adding an unrelated group to `compare` changed the range between two
  others.** The number of redraws depended on every row in the table. It now
  depends only on the two groups being compared, and `.settings` records the
  fewest and most used.

**Seeded results from `beds` differ from 0.4.2 by simulation noise**, as they
did between 0.4.1 and 0.4.2, because every stream is identified differently.

### Added

- The reviewer's three tests, as given, in `tests/test_review_043.py`.

## 0.4.2

Fixes to 0.4.1. Three of them corrected answers that were wrong with every
check passing.

### Fixed

- **`event_times` gave figures beyond the time anyone was followed for.**
  With 40 of 100 still waiting at 14 days it reported "40% still waiting
  after 365 days", with a range. The curve's last value was being carried on
  for ever. A share is now given only up to the longest time anyone in that
  group was followed for, unless everyone had finished by then. Beyond it
  the figure is empty and a check fails, naming the group and the time.
- **A ward over its own beds was hidden by the whole.** With capacity given
  by group, the check "occupancy never exceeds the beds given" looked only at
  the hospital total. It now checks every group against its own beds and
  names each one over, with how often and by how much.
- **`forecast` could report a driver effect it had not used.** With a change
  of stated size as well as a driver, the effect was worked out a second time
  for the report by a different route. The forecast was right and its
  explanation wrong (5.37 reported for an effect of 2). The effects reported
  are now the ones the forecast was built on.
- **Two changes on the same day of an hourly forecast were merged into one.**
  Changes are now named to the hour when forecasting by the hour, and giving
  the same moment twice is refused.
- `forecast(changes=...)` failed when given one date on its own, as text or
  as a timestamp.
- **A group called "all"** could not be told from the row for every group
  together. `beds`, `event_times` and `forecast(group=...)` now refuse it and
  say to rename it.
- **Renaming a ward or an admission type changed seeded results.** Each
  stream's random numbers were chosen by its name, so "Surgical" renamed
  "Surgery" moved a bed number by simulation noise. They are now chosen by
  the stream's own data. The same was true of the ranges in `compare`, which
  also moved when another group was added to the table. **Seeded results from
  `beds` and ranges from `compare` therefore differ from 0.4.1, by simulation
  noise: a bed or so, and the last digit or two of a range.**

### Changed

- The daytime figures in `beds` now say which day each belongs to: the day
  its midnight begins. The first is for the day after the data end.

## 0.4.1

The outputs the roadmap listed after 0.4.0. Nothing that 0.4.0 computed has
changed; every addition is a new argument at the end of a signature or a new
part of a result.

### Added

- **`beds(daytime=True)`**: core and escalation beds at the busiest hour of
  the day. The simulation still runs at midnight; the rise from each day's
  midnight count to its peak is taken from the admission and discharge times
  in the data, by weekday, and added. Dates without times are refused, and a
  check fails when discharge times look entered in batches.
- **A scenario's size as a range**: `Scenario("shorter", stay=(0.85, 0.95))`.
  The main estimate uses the middle and each refit draws its own value, so
  the saving's range includes not knowing how big the change will be.
- **`forecast`: a range for the total** over the period, from how far the
  total was out in each backtest. It is much narrower than the steps' ranges
  added together, because misses on single steps partly cancel.
- **`forecast(changes=...)`**: known steps in the level. A list of past dates
  has each step's size learned from the history; a dictionary of date to size
  states one the history cannot show.
- **`forecast(group=...)`**: each value of a column forecast on its own,
  alongside the whole, in one result.
- **`spc(denominator=..., per=...)`** for rates, and **`spc(chart="changes")`**
  for numbers that drift, such as the size of a waiting list.
- **`occupancy`**: `.details` now holds the usual shape of a week, by weekday
  and, with hourly counts, by hour.

### Fixed

- `forecast` of a measurement (`how="mean"` or `"last"`) with no row inside
  the period failed with an internal error. It is now refused by name.
- The docstring of `beds` still described the two ways of counting the target
  share that 0.3.2 removed.

## 0.4.0

A proper kit: three new tools, help from inside the package, and two of the
existing tools taken further. Nothing that 0.3.2 computed has changed.

### Added

- **`ht.help()` and `ht.demo(folder)`.** `help()` is a one-minute read: the
  questions the package answers, the table you need to bring, and when it
  will not work. `help("guide")` goes through every tool's inputs, outputs
  and limits, and `help("beds")` through one. `demo` writes both guides,
  three tutorial notebooks and two tables of synthetic example data into a
  folder, and never overwrites anything. Both work from a terminal: `python -m hospitools` and
  `python -m hospitools demo FOLDER`. The tutorials ship inside the package.
- **`ht.spc`**: a process control chart (XmR) for a count or a measurement by
  day, whole week or whole month, with the four standard signals, a baseline,
  known change dates, and improvement or concern labelling.
- **`ht.event_times`**: how long things take, using the rows that have not
  finished as well as those that have (Kaplan-Meier), with medians, quartiles,
  the share still waiting at chosen times, and ranges.
- **`ht.queue`**: Erlang's formulas for waits, the share served within a
  limit, and the servers needed for a target.
- **`capacity=` and `full_at=` in `occupancy`**: percentages against the beds
  there are, as one number, a number per group, or a schedule of beds opening
  and closing; time above a threshold; a check for more patients than beds.
- **`drivers=` in `forecast`**: outside numbers whose future values you
  supply. Every method can use them. The result gives each driver's effect,
  the future values used, and checks that the drivers helped in the backtest,
  that their future values lie within the history, and that they can be told
  apart. The package fetches nothing: where the values come from is yours to
  decide.
- A result that fails a check now says where to look when printed.

### Changed

- `dev/build_notebooks.py` builds every notebook; the example notebook is the
  first tutorial, run and saved with its charts.
- A test that was skipped on every run, by design, is now simply not
  generated. The one remaining skip is the Prophet test when Prophet is not
  installed.

## 0.3.2

### Fixed

- **A scenario's saving could be given a range that no refit showed.** The
  range and one of the two target shares were built by moving the refits to
  centre on the main estimate. The main estimate and its low-run counterpart
  can differ by a whole bed through chance, and that bed was then added to
  every refit: 10% more admissions on the last night of a period was reported
  as saving "1 to 1" beds, in every refit, when no refit had saved any. The
  range is now the middle 95% of what the scenario saved in each refit,
  exactly as the refits came out, and the share reaching `target_saving` is a
  plain count of them. **Ranges for savings can differ from 0.3.1 by a bed.**
  Bed numbers, their ranges and the savings themselves are unchanged.
- Tested against a reference of 3,000 runs on 18 cases, the low-run estimate
  of a saving was as close to the truth as the main one, so there was no
  offset for the centring to correct. It only added a chance shift.

### Removed

- The column `refits saving at least N ..., centred on the estimate`, added
  in 0.3.1. It was the figure at fault.

### Added

- Two checks on scenario savings. **Every saving goes the way it must**: a
  change that only takes patients or nights away can never cost a bed, and
  one that only adds them can never save one, in the main estimate or in any
  refit. A failure means a fault in hospitools, not in the data, and says so.
  **Each saving agrees with its own range**: the main estimate uses more runs
  than the refits and may sit one bed outside its range by chance; more than
  one fails.

## 0.3.1

Fixes to 0.3.0, the first of which changes results.

### Fixed

- **A scenario that changes admissions was not compared on the same
  patients.** Arrivals were drawn again at the changed rate, which gave every
  night different patients, including nights before the change began. The
  difference between scenario and baseline was then mostly chance: a 3% rise
  in admissions on the last night of a four-week period was reported as
  saving at least one bed in two refits out of three. A scenario now keeps
  the baseline's patients. A rise adds patients from random numbers of their
  own; a fall leaves some of the same patients out, and a deeper fall leaves
  out everyone a shallower one does. **Savings and ranges for scenarios that
  change admissions will differ from 0.3.0, and the ranges are much tighter.**
  The baseline, and scenarios that leave admissions alone, are exactly as
  before.
- **The share of refits reaching `target_saving` was not the share of
  refits.** It was counted after moving the refits to centre on the main
  estimate. There are now two columns: `refits saving at least N core beds`
  is a plain count of the refits, and `..., centred on the estimate` is the
  adjusted figure, which agrees with the range. The result explains both.
- **`target_saving` had been added in the middle of `beds`' arguments**, so a
  call that gave `runs` and `seed` by position ran with the wrong values. It
  is now the last argument, and a test fixes the order of every tool's
  arguments.
- `compare` recorded the number of resamples asked for when an adjusted
  difference had used at most 500. `.settings` now records what means and
  medians used and what adjusted differences used, and the result says how
  many the adjusted range rests on.
- `forecast` recorded a holiday calendar of your own as "dates supplied".
  `.settings` and the Parameters sheet now list the dates, group by group.
- `Scenario(groups=[])` changed nothing while being documented as applying to
  every group. An empty selection is now refused.

## 0.3.0

Uncertainty for decisions: what a scenario saves now has a range, and a
result records how it was made.

### Added

- **A range for what each scenario saves.** `beds` reports, for every
  scenario and group, the beds saved with a range ("22 saved, 21 to 23") and
  the share of refits in which it saved at least `target_saving` beds (a new
  argument, 1 by default). On every refit the hospital is simulated with and
  without the scenario on the same random numbers, so the range is for the
  saving itself and is far tighter than the gap between two separate ranges.
  It takes as given that the scenario does what it says.
- **Results record how they were made.** Every result has `.settings`: the
  package version, when it was run, every argument, and which of your columns
  were used.
- **A workbook that can be audited on its own.** `to_excel` adds a
  Parameters sheet (from `.settings`) and, for `beds`, a Scenario definitions
  sheet listing each change with its size, flag, groups and dates.
- **How settled the ranges are.** The ranges are worked out again from each
  half of the refits, and the result says how far their ends moved. With 50
  or more refits this is also a check.

### Changed

- **`beds` with scenarios and refits is slower**, because each scenario is
  now simulated on every refit: about 19 seconds for a full-size hospital with
  four scenarios and the default 20 refits (about 7 with no scenarios, about 4
  with scenarios and `refits=0`). Streams a scenario does not touch are not
  simulated again, which is exact and saves what it can.
- **The streams table no longer shows a stand-in as an estimate.** A group
  with no finished stays to learn from showed "mean nights: 1", an internal
  placeholder. It is now empty, and three columns say what each group's
  lengths of stay were learned from, how many finished stays that was, and
  how many patients are kept in a bed throughout.

## 0.2.3

Two narrower faults in `beds` when starting from today's patients, found by
an independent review of 0.2.2.

- **One short stay in the past could send every long-stay patient home.**
  Twelve patients 150 nights into their stays were all predicted to leave at
  once because the table held a single finished six-night stay for that ward:
  any finished stay switched on learning from history. The test is now made
  patient by patient. If fewer than five finished stays were at least as long
  as a patient's stay so far, nothing reliable says when that patient will
  leave, and they are kept in a bed for the whole period. This applies in
  every ward, not only unusual ones: the handful of people who have been in
  longer than nearly every finished stay used to be sent home the next day.
- **A stay of unknown length could be shortened by a scenario.** Those
  patients' stays were being cut by a stay-shortening scenario, inventing a
  saving. They are now left out of changes to length of stay, and the result
  says so.

The rule errs towards needing more beds. Measured over 75 forecasts from
three synthetic hospitals it adds under one bed on average, and the share of
nights falling inside the 90% band is unchanged (87% to 92%).

## 0.2.2

Fixes for three problems found by an independent review of 0.2.1, all in
`beds`.

- **Patients could still vanish from today's occupancy.** A group whose
  patients were all admitted before the period, and which admitted nobody
  during it (a long-stay ward, a ward closed to admissions), was never
  created, so its patients were not counted, with every check passing. Every
  open stay in the table is now in the simulation. Such a group gets no new
  admissions; its lengths of stay come from earlier stays there if any
  finished, and otherwise its patients are kept in a bed throughout. Either
  way a check fails and says what was assumed.
- **A refit range is now what it says it is.** In 0.2.1 the range was
  stretched to take in the bed number whenever the number fell outside it,
  which hid information and made the stated percentiles untrue. Now each refit
  is compared with the original data simulated on the same random numbers and
  the same number of runs, and the range is the bed number plus the middle 95%
  of those differences. It is never adjusted afterwards. If nearly every refit
  lands on one side of the answer, the range is reported as it is and a new
  check fails.
- **A scenario that could not reach the period changed the baseline.** A
  change starting a year later lengthened the warm-up, which shifted every
  random draw. Two fixes: such changes no longer count towards the warm-up,
  and random numbers are now drawn from the last night backwards, so a longer
  warm-up adds earlier nights without altering any night already simulated.
  The length of the warm-up can no longer change an answer, whatever the
  reason for it.

Bed numbers for a given seed differ slightly from 0.2.1 once more, for the
same reason as before: the random numbers are organised differently. That is
simulation noise, not a change of method.

## 0.2.1

Fixes for five problems found by an independent review of 0.2.0, all in
`beds`, and one of the same kind found in `compare` while fixing them. Anyone
combining scenarios, forecasting from today's patients, or using refit ranges
should upgrade.

- **Renaming a scenario could change its result.** Where two long-stay caps
  could apply to the same patient, the second was judged on stays the first
  had already cut, and which went first depended on the alphabetical order of
  their names. In one case the answer moved by 30 beds. Now each cap is judged
  on the stay before any cap and the shorter target wins, and a scenario's
  name plays no part in ordering or in random numbers.
- **Refits changed who was in hospital today.** With `start_from="current"`,
  reshuffling the data also reshuffled the patients currently in a bed, giving
  ranges such as 16 to 257 around a known 75. Those patients, and how long
  each has been in, are now the same in every refit; only arrivals and lengths
  of stay are refitted.
- **A flag column could overwrite the tool's own columns.** A flag called
  `finished` emptied the hospital, and one called `day` crashed. A caller's
  columns are now held under names of their own and cannot collide. `compare`
  had the same fault for an adjustment column called `group` or `outcome`.
- **A change that affected nobody could change the answer** by a few beds,
  because it used up random numbers that other draws depended on. Arrivals,
  the choice of stay, patients already in hospital, and each change now have
  separate random numbers, so a scenario can only alter what it actually
  changes.
- **Refits could crash on sparse data** with a message suggesting the table
  was empty. Reshuffled copies that cannot be fitted are now skipped and
  counted; if too few are usable, the bed numbers are returned without a
  range and a check fails to say so.

### Also changed

- **Refit ranges include far less simulation noise.** Every refit is now
  simulated with the same random numbers, so two refits differ mainly because
  their data differ. Identical weeks reshuffled used to give a range of 99 to
  107; they now give a range a bed or two wide. (This entry first said the
  noise was removed. Common random numbers reduce it a great deal; they do not
  guarantee its removal.)
- The reported range was widened where needed to take in the bed number
  itself. That was a mistake, undone in 0.2.2.
- The result says how many refits a range rests on and that 20 is a rough
  guide: use 100 before relying on a range and 500 or more for a formal report.
- Because the random numbers are organised differently, **bed numbers for a
  given seed differ slightly from 0.2.0**. That is simulation noise, not a
  change of method.

## 0.2.0

Shared foundations: no new questions answered, but the ground the next tools
will stand on, and bed numbers that come with a range by default.

### Added

- **Excel export.** `result.to_excel("file.xlsx")` on any result saves the
  headline, the full table, the assumptions, the checks and every detail
  table, each on its own sheet. Needs `pip install "hospitools[excel]"`.
- **Scenarios with dates.** `Scenario(..., starts="2027-10-01", ends=...)`
  applies a change only to patients admitted between those dates.
- **Combined scenarios.** `Scenario.combine("name", a, b)` runs several changes
  together, each keeping its own groups and dates. The order they are given in
  does not change the result.

### Changed

- **`beds` reports a range by default** (`refits=20`). Bed numbers now come
  with how far they could move because the data are one sample of what the
  hospital can do. `refits=0` gives the old behaviour.
- **`beds` is faster:** about 1.5 seconds without refits for a full-size
  hospital (was about 3), and about 7 with the default 20 refits (30 refits
  used to take a minute). Two changes did it. Stays are drawn with the alias
  method instead of a search. And the simulation warms up for as many nights
  as the longest stay instead of always 365, which is exact, since nobody
  admitted longer ago than the longest stay can still be in a bed.
- Because of both, **bed numbers for a given seed differ slightly from
  0.1.3**. The difference is simulation noise, not a change of method.
- `Scenario` now lives in `hospitools.scenarios` (still imported as
  `ht.Scenario`), ready for other simulators to accept the same object. A
  simulator refuses by name a kind of change it cannot make.
- Some error messages name your column where they used to describe the
  problem in general terms: `'discharged' is before 'admitted' at rows [...]`.

### Internal

- One shared reading of tables (`_core.read_intervals`) and one definition of
  periods and steps, used by `occupancy`, `forecast` and `beds`. The
  conventions are in `dev/core-conventions.md`. None of it is public yet.

## 0.1.3

A hardening pass: every tool was run against about 170 deliberately awkward
tables, and each case is now a test. The rule applied throughout is that a
tool gives the right answer, fails a named check, or refuses by name. It never
guesses quietly.

### Dates

- **Day and month are never guessed.** Text such as `03/04/2026` was read
  month-first or day-first depending on what the first row happened to look
  like. It is now read only when the column itself settles the order (some
  value has a number above 12 in one position), and refused otherwise with
  the one line needed to convert it.
- **Numbers are not dates.** A column of numbers used as a date was read as
  nanoseconds since 1970. It is refused, with the conversion for Excel day
  numbers.
- **Time zones.** Dates carrying a zone crashed `beds`. They are now read as
  the clock time in their zone, and the result says so. One column with a zone
  and one without is refused. `period_start` and `period_end` may carry a zone.
- A blank date cell is an empty date, so a blank discharge is an open stay.
- Dates held in pyarrow form are read on every supported version of pandas
  (before pandas 3 they were not recognised as dates).

### Arguments

- Whole-number arguments (`horizon`, `runs`, `refits`, `seed`, `resamples`,
  `days`) accept `30.0`, and refuse `30.5`, `None` and negatives by name
  instead of failing inside numpy.
- `Scenario` checks its own contents: `long_stay` must be three sensible
  values, a name is required, `baseline` is reserved, and two scenarios may
  not share a name.
- `occupancy` refuses a `freq` that is not a fixed step. `compare` refuses
  adjusting for the outcome or the group, and accepts `reference="3"` for a
  group numbered 3. Unreadable `period_start`, `period_end` and `holidays`
  are refused by name.
- Infinite values are refused in `forecast` and `compare`. `forecast` refuses
  a value column of dates.

### New checks

- **An extract duplicated by a join:** rows identical in every column are
  flagged in `occupancy`, `beds` and `compare`.
- **A table of totals counted as events:** if no day has more than one row,
  `forecast` says to pass `value=`.
- **Daily data forecast by the hour**, and **a period that is mostly empty**,
  are flagged in `forecast`.
- `beds` and `forecast` say how many rows fell outside the period.

### Reproducibility

- `beds` and `compare` gave slightly different numbers when the same rows
  were in a different order. They no longer do. As a result, bed numbers for a
  given seed can differ a little from 0.1.2; the difference is simulation
  noise, not a change of method.

### Housekeeping

- `length_of_stay` reads dates held as text.
- The example notebook is run as a test.
- The tests now also run against pandas 2.0 and 2.2, not only the newest.

## 0.1.2

- **`compare`: numbers stored as text work again.** A column such as
  `"1", "2", "3"`, as read from a CSV, was rejected in 0.1.1. It is read as
  numbers, and blank cells count as missing.
- **`forecast`: the interval is described honestly when there was no
  backtest.** With too little history the assumptions still said the interval
  came from the backtest. They now say where it came from and that it is
  likely too narrow.
- **Yes/no columns: blank cells count as no.** Empty strings and cells holding
  only spaces were rejected, though the documentation said empty counts as no.

## 0.1.1

Fixes for five problems found by an independent review of 0.1.0. Anyone using
`beds` with flag columns, or grouped tools on data with missing groups, should
upgrade.

- **`beds`: text flags were misread.** A flag column holding "N" (or any other
  text) counted as true for every patient, so a divert scenario removed
  everyone. Flags are now read as yes/no (true/false, 1/0, Y/N, yes/no); empty
  values count as no and are reported; anything else is an error.
- **`occupancy`, `beds`: stays with no group were silently dropped.** They are
  now kept under `(missing)`, so totals are right, and a check fails to say so.
  `beds` also refuses rows with no start time instead of dropping them.
- **`beds`: nights were labelled a day early.** A patient admitted on Monday
  and discharged on Tuesday is now counted at 00:00 on Tuesday, as `occupancy`
  does. The numbers are unchanged; the `time` column moves forward one day.
- **`forecast`: exactly the minimum history crashed** with an `IndexError`.
- **`forecast`: a method that was not asked for could be used.** With too
  little history to backtest, `methods=["smoothing", "regression"]` returned
  recent average. It now uses the simplest of the methods asked for, or says
  clearly that there is too little history for it.
- **`compare`:** yes/no text is read properly; a number column with two values
  (1 and 2 nights) is no longer mistaken for a share; and the stated
  assumptions are more careful about what adjustment and bootstrap ranges can
  and cannot promise.

## 0.1.0

The first usable release: four tools, each tested by recovering the known
numbers behind a synthetic hospital.

### Tools

- `occupancy`: beds occupied by hour or day, by group, with a check for stays
  missing from the start of an extract.
- `forecast`: hourly, daily or weekly forecasts of counts, sums, averages or
  balances. Three built-in methods, with gradient boosting and Prophet as
  optional extras; the method is chosen by backtest, preferring a simpler one
  that is within 3% of the best. Bank holidays for England and Wales or your
  own dates. `under_cost` for when running short costs more than having spare.
- `beds`: core and escalation beds from simulated admissions and resampled
  stays, including patients still in hospital. Steady-state or
  start-from-today. Scenarios for admissions, stay length, diverted patients
  and long stays. Optional ranges from refitting to reshuffled data.
- `compare`: differences between groups as a size and a range, for amounts
  and yes/no outcomes, with optional adjustment for casemix.

### Foundations

- Tools take any table and ask for columns by role.
- Every tool returns the same `Result`: headline, table, assumptions, checks,
  detail tables and a chart.
- Charts in matplotlib or plotly, with titles, labels and brand colours
  (`set_style(primary=..., secondary=...)`).
- A synthetic hospital with linked ED attendances and inpatient stays, built
  from known parameters, with bank holidays.
- `calendars.bank_holidays` for England and Wales, worked out by rule.

## 0.0.1

Column mapping and checks only. Published to reserve the name.
