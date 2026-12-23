# Tools still to build

Each tool is written up the same way before any code: the question it answers,
what the user passes in, the method in a paragraph, and how it will be tested
against the synthetic hospital. If the test cannot be stated, the tool is not
ready to build.

## Analysers

### compare (next)

- **Question:** is this group different from that one, by how much, and could it be chance?
- **In:** a table, an outcome column, a group column; optionally columns to adjust for.
- **Method:** pick by outcome type. Yes/no outcome: difference in proportions. Skewed amounts such as length of stay: difference in medians and means with a bootstrap range. Counts over time: rate ratio. Report the size of the difference first and the range second; no bare p-values. With adjustment columns, compare within strata and combine.
- **Test:** two synthetic groups with a known difference are recovered; two with none are reported as no clear difference about 95 times in 100.
- **Watch for:** many groups compared at once (say how many comparisons were made); before-and-after comparisons where the season differs.

### event_times

- **Question:** how long until something happens, when some people have not got there yet?
- **In:** start and end columns (end empty if not yet), optional group.
- **Method:** Kaplan-Meier curves, medians and percentiles with ranges; the share still waiting at fixed times. Reuses the weights already in `beds`.
- **Test:** recovers the length-of-stay medians in the truth from an extract with open stays.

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

## Simulators

### ed

- **Question:** what does time in department look like under this demand and this staffing?
- **In:** attendances with arrival and departure, acuity; a staffing table by hour.
- **Method:** discrete-event simulation: arrivals by hour of week, streams by acuity, clinicians as the resource, boarding time for admitted patients driven by bed availability. Start from the earlier SimPy model.
- **Test:** the synthetic ED's time in department is reproduced; adding a clinician at the peak shortens waits by a predictable amount in a simple case with a known queueing answer.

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

### queue

- **Question:** what does queueing theory say, before simulating anything?
- **In:** an arrival rate, a service time, a number of servers.
- **Method:** Erlang formulas. Used as a quick answer and as a check on every simulator.
- **Test:** against published tables.

## Order

compare, then event_times (small, reuses code), then ed and sessions (both
have earlier models to port), then waiting_list.
