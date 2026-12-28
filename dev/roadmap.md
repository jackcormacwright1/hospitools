# Roadmap

Status at the time of writing: 0.8.3 is on PyPI; 0.8.4 is built and waiting to be released.

Two rules shape everything below.

1. **Uncertainty comes with the tool.** A simulator answer without a range for
   what the data cannot tell us is falsely precise. Every simulator supports
   parameter uncertainty (`refits`) from its first release, and none reaches
   1.0 without it.
2. **Design for integration now.** The whole-hospital model is a 2.0 question,
   but the things it would need (one meaning of time, one shape for patients
   and events, one description of resources, one kind of scenario) are agreed
   and used from 0.2. See [core-conventions.md](core-conventions.md).

Numbering: the third number is fixes only; the second adds tools without
breaking anything; the first changes when existing code would break or the
promise to users changes.

## 0.1.3: hardening (released)

- [x] Every tool run against awkward tables, each case kept as a test
- [x] Dates never guessed: ambiguous day/month text, numbers and mixed time zones are refused
- [x] Arguments checked before any work is done
- [x] New checks for duplicated extracts, mostly-empty series, totals counted as events, daily data forecast hourly
- [x] Same data in a different row order gives the same answer
- [x] Example notebook run as a test
- [ ] The independent reviewer's own regression tests, if they can be obtained

## 0.2.0: shared foundations

No new questions answered; the ground the simulators will stand on.

- [x] Conventions for time, patients and events and scenarios written down and applied to the existing tools (core-conventions.md). Resources are written down and wait for the first tool that has them
- [x] One `Scenario` that every simulator accepts, with dates and combining
- [x] `refits` fast enough in `beds` to be on by default, and the shape of the answer defined for every simulator to come
- [x] `result.to_excel(path)`: results, assumptions and checks in one workbook
- [ ] Independent validation on real hospital data begins, under that organisation's governance and outside this repository, following validation-protocol.md. Only the write-up comes back here. It is listed this early on purpose: it is the item most likely to change everything after it

## 0.2.1: review fixes (released)

- [x] Five faults in `beds` found by independent review of 0.2.0, and one of the same kind in `compare`, each with a regression test
- [x] Refit ranges no longer count simulation noise as uncertainty

## 0.2.2: review fixes (released)

- [x] Three faults in `beds` found by independent review of 0.2.1, each with a regression test
- [x] Refit ranges built from paired differences and never adjusted afterwards
- [x] Random numbers drawn backwards in time, so the warm-up length cannot change an answer

## 0.2.3: review fixes (released)

- [x] Patients whose discharge cannot be estimated are kept in a bed, patient by patient, and left out of stay-shortening scenarios

## 0.3.0: uncertainty for decisions (released)

- [x] A range for what each scenario saves, from paired refits, and the share of refits reaching a target saving
- [x] Every result records how it was made (`.settings`)
- [x] A workbook that can be audited on its own: Parameters and Scenario definitions sheets
- [x] How settled the ranges are, from two halves of the refits
- [x] No stand-in number shown as an estimate in the streams table

## 0.3.1: review fixes (released)

- [x] A scenario that changes admissions keeps the baseline's patients, so nights before a change are identical and savings are not chance
- [x] The share of refits reaching a target is given as a plain count and as the centred figure, each named for what it is
- [x] `target_saving` moved to the end of the arguments; a test fixes every tool's argument order
- [x] `.settings` records the resamples really used, and a custom holiday calendar date by date
- [x] A scenario for an empty list of groups is refused

## 0.3.2: review fix (released)

- [x] A saving's range and target share are the refits exactly as they came out; the centred figure is removed
- [x] A check that every saving has a sign its scenario can produce, and one that each saving agrees with its range

## 0.4.0: a proper kit (released)

- [x] `ht.help()`, `ht.demo()` and `python -m hospitools`: the package explains itself, with tutorials shipped inside it
- [x] `spc`: process control charts
- [x] `event_times`: time-to-event summaries with the ones who have not got there yet
- [x] `queue`: Erlang's formulas, as a quick answer and a check on every simulator
- [x] Capacity and percentages in `occupancy`
- [x] Outside drivers in `forecast`, with future values supplied by the caller

## 0.4.1: outputs people can use (released)

- [x] A daytime peak in `beds`, learned from the times of day in the data, refused when the times are not real. Full hourly simulation waits for the ED simulator, where timestamps can be trusted
- [x] `group=` in `forecast`; a range for a total
- [x] Known step changes in `forecast`: learned from history, or stated as an assumption
- [x] A scenario's size as a range (`stay=(0.85, 0.95)`), drawn afresh in each refit
- [x] The shape of a week, by weekday and hour, in `occupancy`
- [x] `spc` for rates (a count over a denominator) and for numbers that drift

## 0.4.2: review fixes (released)

- [x] `event_times` gives no figure beyond the time a group was followed for
- [x] Capacity is checked for each group, not only the whole
- [x] The driver effects reported are the ones the forecast used
- [x] Hourly changes are kept apart to the hour; one change date on its own is accepted
- [x] A group called "all" is refused where a result has a row for the whole
- [x] Random numbers are chosen by a stream's data, never by a name

## 0.4.3: review fixes (released)

- [x] An admission type's busy and quiet spells are chosen by its data, not by where its name falls in the alphabet
- [x] Two wards with the same history get separate random numbers
- [x] The number of redraws in `compare` depends only on the two groups compared

## After 0.4.2, from review

Done in 0.5.0:

- [x] p-charts and u-charts in `spc`: limits that vary with the denominator, with Laney's correction
- [x] Numbers still being followed, at chosen times, in `event_times`, so the evidence behind the tail of a curve can be seen
- [x] Group forecasts made to add up to the whole, and a forecast scaled to an agreed total

Still to do:

- Forecast changes that apply to one group and not the whole
- Scenario savings, and ranges, at the daytime peak in `beds`
- Competing ways of leaving in `event_times`: treated, discharged, removed from a list

Also left over:

- Steadier holiday effects when a holiday has been seen once or twice
- Ranges from refitting, and scenario savings, for the daytime peak in `beds`

## 0.5.0: emergency department (released)

- [x] `ed` simulator: arrivals by hour of the week, streams, staffing by hour, time in department
- [x] Ships with `refits`, and with `queue` as its independent check, run every time
- [x] `Scenario(staff=...)` and `Scenario(capacity=...)`: the first capacity changes
- [x] `seen=`: capacity learned from first-seen times, so the minutes need not be known
- [x] `synthetic.make_ed`: a department with a real queue, simulated by different code, so that the true effect of a change is known
- [x] Printing rounds; chart legends fit; whole-number axes; the review's three higher-priority items

Left out of `ed` on purpose, in rough order of how much they matter:

- Seeing the sickest first (priority by stream). Everyone is seen in order of arrival
- A second resource: cubicles, or a bed for patients being admitted (that link is 0.9.0)
- Capacity learned for each day of the week, not only each hour of the day
- Evidence on whether a new clinician works at the rate of those already there: periods when staffing changed for reasons other than demand
- Clinician time that varies less, or more, than its average
- Growth, season and bank holidays in the arrivals (take them from `forecast`)
- Scenarios that change the minutes, or the time needing no clinician

## 0.5.1: review fixes (released)

Six faults from review of 0.5.0, and two from a late review of 0.4.3: see the changelog.

## 0.5.2: review fixes (released)

Four faults from review of 0.5.1: see the changelog.

## 0.5.3: review fix (released)

The mix of streams in each reshuffled copy: see the changelog. The reviewer's advice after it: `ed` has gone as far as
synthetic data can take it, and the next confidence comes from real data. Move on to 0.6.0.

## After 0.5.0, from review: what `ed` needs before it grows

In the reviewer's order:

1. Out-of-sample validation: fit on earlier weeks, predict later weeks with the rota actually worked
2. Clinical priority: acuity sets a patient's place in the queue as well as their clinician time
3. Capacity that is not clinicians: cubicles and treatment spaces, and boarding while waiting for a bed
4. Staffing optimisation: given so many extra clinician-hours, the rotas that cut waits most

## The order from 0.6.0, agreed December 2026

The first plan went theatres, waiting lists, presets, linking. It was changed
for two reasons. The kit was strong on "model this service" and thin on what
analysts are asked every month: did it work, will we hit the target, is this
table any good. And presets and documentation are better written last, when
the whole set of tools is there to be described.

| Release | Contents |
|---|---|
| 0.6.0 | `impact`, `trajectory`, `data_quality`; noise and mess in the synthetic hospital |
| 0.7.0 | Waiting lists: pathways, the three orders, removals, thresholds, forecast, activity search |
| 0.7.1 | Review fixes for waiting lists |
| 0.7.2 | Waiting lists: booked and unavailable patients, input from counts; review fixes |
| 0.7.3 | Review fixes for bookings, availability and counts |
| 0.8.0 | Sessions: theatre lists, booking rule and guide, sessions needed |
| 0.8.1 | Review fixes for sessions |
| 0.8.2 | Sessions: bookings that do not go ahead, extra bookings, costs; review fixes |
| 0.8.3 | Review fixes for sessions: cases put off are booked again |
| 0.8.4 | Review fixes for sessions: one decision on what can be done, used everywhere |
| 0.8.5 | Sessions: a whole-number rota, several lengths, staff |
| 0.8.6 | Pathways: demand and capacity by stage, to sessions and staff |
| 0.8.7 | Clinics: templates, staff, overdue follow-ups |
| 0.9.0 | A write-up from any result, and a local app for people who do not use Python |
| 0.10.0 | Tools that feed each other |
| 0.11.0 | Presets, documentation and the interface review: the release candidate |

## 0.6.0: the monthly questions (released)

- [x] `impact`: did the change work? One model with a step at the date, a level that is allowed to wander, and placebo tests
- [x] `trajectory`: will we hit the target by the date, and what would it take?
- [x] `data_quality`: every fault the tools look for, and some they cannot, in one report that refuses nothing
- [x] `make_hospital(noise=, mess=)`: a less regular hospital and less tidy recording, both off by default, both recorded

Left out of these on purpose:

- A month as the step. `forecast`, `impact` and `trajectory` work by hour, day or week; a monthly target is judged over four weeks. Monthly returns are common enough that this should follow
- `impact` for several groups at once, and for a change that came in gradually (one step is fitted)
- `impact` with a comparison group chosen for you. A comparator is given as a driver
- `trajectory` with a plan's effect built in. The forecast is the present course only
- `data_quality` for the meaning of values: a reused ward code, a changed definition

## 0.6.1: review fixes (released)

- [x] `trajectory`: the course needed meets a target judged over a window
- [x] `impact`: a driver that changes with the change is refused; one that nearly does fails a check
- [x] `data_quality`: empty weeks at either end of a stated period; yes-and-no columns
- [x] `trajectory`: reaching the target exactly meets it

## 0.6.2: review fixes (released)

- [x] `impact`: one scale for every fit, so a driver's units decide nothing
- [x] `trajectory`: the course needed stops at nothing for a list and at 1 for a share
- [x] `data_quality`: runs of missing weeks of any length
- [x] `impact`: a series with nothing left over is refused

## 0.6.3: review fixes (released)

- [x] A chance is always between 0 and 1
- [x] A share is held between 0 and 1 in `forecast`, `trajectory`, `impact` and `spc`
- [x] A target no share can meet is refused

Still open after this round: near 0 or 1 the chance in `trajectory` treats a miss
on either side alike, though a share has less room on one side. A proper fix
works on a scale where the limits are far away (log-odds), and is for a later
release.

Carried into 0.7.0 from these rounds: a list size cannot be negative, a
share cannot pass 1, and no answer may depend on the units a column is
recorded in. The waiting-list tool is tested for all three from the start.

## 0.7.0: waiting lists (released)

- [x] `waiting_list`: the list rolled forward by weeks waited, from one row per pathway, with two dates (joined the list, clock started)
- [x] The order of treatment learned from exposure (treated ÷ waiting at each length of wait), and used only to share out a number of treatments that is fixed separately
- [x] Three orders: as now, longest first, priority then longest
- [x] Removals without treatment as a separate way of leaving
- [x] Approaching thresholds: already over, crossing within 4 and 13 weeks
- [x] A target with a chance: the activity that meets it with a stated confidence, and the activity that holds the list level (what would hold the target afterwards was claimed in 0.7.0 and withdrawn in 0.7.1: it needs a forecast of its own)
- [x] Four new `Scenario` settings: `treatments`, `removals`, `validation`, `order`
- [x] A synthetic list made patient by patient by separate code, with known rates, and a way to change them part-way through
- [x] Permanent properties, each a test: every week reconciles; nobody is treated who is not there; with no exits everyone ages a week; the order never changes the size of the list; an impossible target is said to be impossible; never negative; same answer in any row order

Different from the first plan, and why:

- Parameter uncertainty is in every run (each re-reads the history from its own resampling of the weeks) and not a separate `refits` argument. It costs nothing extra here, so there is no reason to let it be turned off.
- Additions have no season. The first plan said they would. Resampling recent weeks was the honest first version: a season needs at least two years of pathways, which most extracts of a list do not hold. A driver or a forecast of additions can be passed in once tools feed each other (0.10.0).

## 0.7.1: review fixes (released)

- [x] Seven faults in `waiting_list` and one in the synthetic list, found by independent review of 0.7.0, each with a regression test
- [x] Bands of weeks waited made by joining neighbours that agree, so weeks in which nobody is treated are kept apart
- [x] The search tries down to no treatments

Carried forward from this round: what would keep a target met after the date; a service that treats after a set time (the number treated then follows the list, and is not a number of places).

Raised by a second review and not done here, with where each goes:

- `Scenario` now carries settings for three simulators in one flat class, and sessions and clinics will add more. Before 0.8.0 adds any: decide how settings are grouped by simulator (documented sections at least; constructors per simulator if that reads better), keeping every existing call working.
- A linter and a type checker in the tests on GitHub, and a `py.typed` marker: with the interface review in 0.11.0. The workflow file is edited on the GitHub website.
- The larger modules (`beds`, `ed`, `forecast` at about 1,300 lines, `waiting_list` at 900) stay as they are; `waiting_list` is split when booked dates and counts go in, if it passes about 1,200.

## 0.7.2: waiting lists, second part (released)

- [x] `booked`: treated in the week of the date, out of the draw, and using one of that week's treatments unless told otherwise
- [x] `available_from`: not in the draw before the week of the date; pick rates learned only from those who could have been picked
- [x] `waiting_list_counts`: weekly counts with a snapshot of the list by weeks waited, longest first, long waits read as a floor
- [x] Five faults found by review of 0.7.1, each with a test: a share met exactly; the activity found rounded; a longer forecast changing earlier weeks; groups with the same size renamed; exits after the extract with no outcome

Decided: a booked treatment uses one of its week's treatments by default. The activity learned from the history already includes everyone who was booked, so adding the booked on top would count them twice.

Still deferred: a changing mix of additions by age and priority; removals aimed at an age or a group; groups that share capacity; cancelled and moved bookings; counts with groups, or with a snapshot in bands; successive snapshots, from which the order of treatment could be learned without pathways.

## 0.7.3: review fixes (released)

- [x] Six faults in what 0.7.2 reported or checked, each with a test: held arrivals missing from reported additions; bookings hiding the total activity needed; the profile's denominator; booked before available; an impossible snapshot; a snapshot part-way through a week

Carried to sessions: the split of activity needed into already booked and the rest is the figure a theatre plan takes from a waiting list.

## 0.8.0: sessions (released)

The six questions an analyst is asked in a row: how many will be waiting; how many treatments that needs; how many are already booked (`waiting_list`); how many sessions the rest takes; how likely they are to overrun; which mixes of cases use the time best (`sessions`).

- [x] `sessions`: lists as they ran, durations by procedure, the booking rule with its whole trade-off, a booking guide, sessions needed for an amount of activity
- [x] A replay of the lists as they were really booked, as a check on the chances of overrun
- [x] Recommended booking times by procedure, against the times now planned
- [x] `Scenario`: `turnaround` and `late_start`, and nothing else. What is compared is otherwise the booking rule, and the result shows every buffer, so there is no `rules=` argument
- [x] A synthetic theatre table made by separate code

Decided: `Scenario` stays one flat class with its settings documented by simulator. Sessions added two. If clinics need more than two or three, constructors per simulator are reconsidered then.

## 0.8.1: review fixes (released)

- [x] The booking rule carries forward the case that does not fit: nothing is dropped, and the cases booked are in the proportions of the work. A permanent property, tested
- [x] "Booked as now" from sessions of the length planned for; identical pools told apart; no figure for a rule that misses its risk or cannot book all the work; the guide and replay with any number of cases; booked times compared case by case

Carried forward from this round: the activity needed may be a different mix of procedures from the table's (take the mix from the waiting list: 0.10.0).

## 0.8.2: sessions, second part (released)

- [x] One row per booking with its outcome; absence learned by procedure, or given as an assumption; deferred cases kept apart from chance
- [x] Extra bookings, a stopping rule, and every way of booking compared on the same work: booked, completed, absent, deferred, overrun, minutes over and unused
- [x] Costs where supplied, and never by default
- [x] Nine faults found by review of 0.8.1, the first being that the seed could change what was booked

From the reviewer's plan and not done: replacement patients and the time a cancellation loses; whole sessions lost; a whole-number rota with the chance it completes the work; a test on sessions held back by date; a required mix of completions given by the user; the cost of a deferred case.

## 0.8.3: review fixes (released)

- [x] A case put off by the stopping rule is booked again until it is done: the mix of work completed is preserved. A permanent property, tested
- [x] Work that cannot be done is refused, with a check: a procedure the stopping rule never lets start, and a procedure never completed
- [x] Unchanged booking under a scenario keeps the lists; absence relearned in every reading; one chart line for each number of extra bookings

## 0.8.4: review fixes (built, not yet released)

- [x] Unchanged booking under a stopping rule: the baseline's day decides which cases are booked again, so the lists compared stay the same lists
- [x] A line of work not followed to its end is marked, left out of the recommendation and given no sessions or cost, with a check
- [x] A procedure longer than the session withholds everything, in the headline and in every table alike
- [x] Synthetic bookings carry an identifier, so two missed bookings alike in all else are not taken for copies

## 0.8.5: sessions, third part

- [ ] A whole-number rota: the chance that 16, 17 or 18 sessions a week complete the work, and what each costs
- [ ] Sessions of several lengths planned together, from a workload by procedure; a required mix of completions given by the user
- [ ] Any pattern of sessions, taken from the table and never from a fixed list: half days, all days, long days (to 18:30, say), each with its own planned start and end. The user says how many of each kind a week can be had; the plan says which work goes where, so a case too long for a half day is booked into a day long enough
- [ ] Gaps and late starts learned by kind of session, not pooled across them
- [ ] Planned breaks as an input with no default, taken out of the turnaround between cases; a check that fails when the gaps look like turnarounds and breaks mixed
- [ ] Surgeon and anaesthetist sessions from theatre sessions, and back
- [ ] From the reviewer's 0.8.2 plan, still not done: replacement patients and the time a cancellation loses; whole sessions lost; a test on sessions held back by date; the cost of a deferred case

## 0.8.6: pathways (demand and capacity)

- [ ] `ht.pathway`: a pathway given as a table of stages (what share of patients go on to each, how many contacts each has, how long each takes, who delivers it, how long after the stage before), and the demand entering it. Gives activity by stage, minutes, sessions and whole-time equivalents by staff group, a week and a year
- [ ] Shares, contacts per patient and lags learned from a table of activity where there is one, with ranges, and given by hand where there is not; routes that overlap; bookings that do not go ahead booked again
- [ ] Timing: later stages arrive weeks after the referral, so a change in demand or a transfer of activity reaches each stage when it would
- [ ] Demand as a range and not one percentile: the year's total and the busy week kept apart
- [ ] Checks: shares that pass 100% where routes cannot overlap, more leaving a stage than entered it, a stage with no time or no one to deliver it
- [ ] Theatre cases from a pathway handed to `sessions`, and its sessions to the staff conversion

## 0.8.7: clinics

- [ ] Templates from pathways: firsts and follow-ups a week by stream, for baseline demand and for catching up, with the follow-ups that catching up will generate later
- [ ] Did-not-attends and overbooking; slots held for urgent work sized to a busy week
- [ ] To staff and from staff: sessions a week and whole-time equivalents by group, from inputs with no defaults
- [ ] Overdue follow-ups under each template; the share of templated sessions that really run; what pooling lists would do

Theatres are finished before clinics, as the review of 0.8.2 recommends: the rota question completes the run from waiting list to sessions to cost.

Not in any of these: which patients to book (it needs the waiting list and the sessions together: 0.10.0), the order of cases, emergencies interrupting a list, recovery and ward beds, the national capped measure of utilisation.

## 0.9.0: a write-up and a way in

- A one-page report, Word or HTML, from any result: headline, chart, assumptions and checks in plain words
- Small-number suppression as an option on every output
- A local app: load a table, pick the columns, get the result. Nothing leaves the machine. It runs the tools; it is not a dashboard

## 0.10.0: tools that feed each other

- A forecast driving `beds`; `ed` admissions driving `beds`; additions to a list driving `sessions`
- Beds with a capacity limit, so patients wait
- This is the test of the 0.2 conventions: if linking two tools needs glue code, the conventions were wrong

## 0.11.0: presets, documentation, release candidate

- Optional presets that map published specifications onto the tools' column roles (data-standards.md)
- Scotland and Northern Ireland bank holidays
- Documentation site with one page per question an analyst asks
- Interface review: every argument name and result column; anything to be renamed is renamed here, with warnings
- Validation write-up published

## Carried over, with no release yet

Everything below was in an earlier plan and is in none of the releases above.
It is kept here so that it is dropped on purpose or not at all.

From review, still to do:

- Forecast changes that apply to one group and not the whole
- Scenario savings, and ranges from refitting, at the daytime peak in `beds`
- Competing ways of leaving in `event_times`: treated, discharged, removed from a list
- Steadier holiday effects when a holiday has been seen once or twice
- For `ed`, in the reviewer's order: out-of-sample validation; clinical priority; capacity that is not clinicians; staffing optimisation. And the rest of the list under 0.5.0

From new-tools.md and refinements.md:

- `compare`: adjusted medians; matching in place of strata
- `event_times`: two groups' curves compared with a range
- `queue`: service times that vary more or less than the textbook case; a rate that changes through the day
- `beds`: ward moves, a capacity limit, year-by-year projection, discharge-ready days, changes that reach patients already in a bed
- Funnel plots: many sites or consultants against the average, with limits that widen for small units
- Standard gap figures by deprivation and other groups
- Charts: more than one standard chart per tool, number formats, fonts, a dark theme
- Inputs: the clocks changing in hourly series; a check for impossible values in `forecast` and `compare`
- Package: a type checker and a linter in CI

## 1.0.0: stable

The same contents as 0.11 with a promise attached: code written against 1.x
keeps working until 2.0. Conditions:

- Every tool validated against real data at one organisation or more
- Every simulator reports parameter uncertainty
- Interface frozen
- One outside user or more has reported back

## 1.x: depth

- `associate` and `categorise`
- Speed: parallel backtests and refits
- Worked case studies, each a full operational question end to end

## 2.0.0: one hospital, one model

Describe the hospital once and ask questions of the whole: the emergency
department feeds beds, full beds hold patients in the department, theatres
compete with emergencies for beds, discharges set the pace of the waiting
list. Scenarios run across the system. This breaks the tool-per-table
interface, which is why it is a major version. It may never be the right
move: separate tools are easy to trust and explain, and a whole-hospital model
is neither. Decide after 0.10 shows how well the tools link.

## 3.0.0: beyond one hospital

Speculative. Either systems (several sites plus community and social care
capacity) or a platform (a stable interface for other people's tools).

## Not planned

- Anything that needs real patient data in the repository or the tests
- A dashboard application. (The local app in 0.9.0 runs a tool on a table and shows the result. It keeps no data and monitors nothing.)
- Machine-learning prediction for individual patients
