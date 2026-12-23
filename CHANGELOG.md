# Changelog

## 0.1.2 (not yet released)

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
