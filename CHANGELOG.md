# Changelog

## 0.2.0 (not yet released)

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
