# Changelog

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
