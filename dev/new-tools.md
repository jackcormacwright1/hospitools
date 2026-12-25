# Tools still to build

Each tool is written up the same way before any code: the question it answers,
what the user passes in, the method in a paragraph, and how it will be tested
against the synthetic hospital. If the test cannot be stated, the tool is not
ready to build.

## Analysers

### compare: refinements

Built in 0.1. Still to add:

- Counts over time compared before and after a change: now `impact`.
- Adjusted medians, not only adjusted averages.
- A before-and-after mode that warns when the two periods cover different seasons: now `impact`, which checks it.
- Matching as an alternative to strata when there are many adjustment columns.

### event_times, spc, queue

Built in 0.4.0. Still to add:

- `event_times`: comparing two groups' curves with a range for the difference; competing ways of leaving (treated, removed, died).
- `spc`: rates over a denominator (p and u charts); a chart of week-to-week changes for numbers that drift; limits that ignore the points already marked.
- `queue`: service times that vary more or less than the textbook case; a rate that changes through the day.

### associate

- **Question:** which factors go with this outcome, and how strongly?
- **In:** an outcome column and candidate columns.
- **Method:** a regression matched to the outcome type, reported as plain effect sizes ("each extra decade of age goes with 0.8 more nights"), with a clear statement that association is not cause.
- **Test:** a synthetic outcome built from known effects.

### categorise

- **Question:** what natural groups are in these patients or these days?
- **In:** columns to group on.
- **Method:** standardise, cluster, and describe each group by what makes it different. Report how stable the groups are when the data are resampled.
- **Test:** synthetic data with planted groups.
- **Doubt:** the least clear need of the four. Build last, and only if a real question turns up.

### impact, trajectory, data_quality

Built in 0.6.0. Still to add:

- A month as the step, in all three and in `forecast`.
- `impact`: several groups at once; a change that came in gradually; a comparator found for you.
- `trajectory`: a plan's expected effect built in, so the chance is for the plan and not only the present course.
- `data_quality`: a `fix=` that returns the table with the mechanical faults mended (copies dropped, spellings joined), listed.

## Simulators

### ed

Built in 0.5.0. What it does not do yet is listed in the roadmap under 0.5.0.

### sessions

- **Question:** how should cases be booked into theatre lists to use the time without running over?
- **In:** past cases with planned and actual durations; a session template.
- **Method:** port of the theatre scheduling model: sample durations, simulate a list, report utilisation, overrun risk and cancellations for a booking rule.
- **Test:** a synthetic theatre table added to the hospital, with known duration distributions.

### waiting_list

- **Question:** where will the list be in a year, and what activity clears the backlog?
- **In:** referrals (clock start, clock stop if any, priority).
- **Method:** stock and flow by weeks waited: additions, removals for treatment, removals for other reasons. Scenarios change activity or demand.
- **Test:** a synthetic list with known rates.

### clinics

- **Question:** is there enough clinic capacity, and what do did-not-attends and follow-ups do to it?
- **In:** appointments with type and outcome.
- **Method:** demand for first and follow-up slots from referral rates and follow-up ratios, against templates.

## Order

waiting_list, then sessions with clinics as a second mode. See the roadmap for why the order changed.
