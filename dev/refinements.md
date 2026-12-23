# Refinements to existing tools

Each item says what is wrong or missing, why it matters, and what to do.

## forecast

| Item | Why it matters | What to do |
|---|---|---|
| Christmas from two or three examples is rough | Estimated at -14% when the truth was -20% | Shrink a holiday's effect towards the all-holiday average when it has fewer than four examples |
| One effect for every bank holiday | Easter Monday and August bank holiday may differ | Allow named holidays in the England preset to be grouped by the user; keep one effect as the default |
| Days around a holiday | The days after Christmas and a bank holiday Tuesday behave differently too | Optional window: `holiday_window=(1, 1)` adds before and after effects |
| School holidays | Paediatric and ED demand follows them | Accept them through `holidays=`; document how. No built-in calendar: they vary by local authority |
| No outside drivers | Temperature, flu and local events move demand | `drivers=` argument: a table of dated values known into the future; regression and boosting can use them |
| Intervals are for each step, not for a total | A 28-day total has a narrower relative range than a day | Report an interval for the total from backtest errors of fold totals |
| Level shifts | A service change makes old history misleading | Check for a step change in the last year and suggest `period_start` |
| Counts near zero | Symmetric intervals are wrong for small counts | Use a count-based interval when the mean is under about 10 |
| Scotland and Northern Ireland holidays | The package says "hospital", not "England" | Add both calendars to `calendars.py` with the same tests against published dates |
| Many series at once | Analysts forecast by site or specialty | `group=` argument returning one result table with a group column |
| Prophet and boosting are slow | 1 to 5 seconds against a hundredth | Fit backtest folds in parallel; cap boosting rows harder for hourly data |

## beds

| Item | Why it matters | What to do |
|---|---|---|
| Midnight census only | Daytime peak is what breaks a ward | Simulate admission and discharge hours from the data and report the peak hour as well |
| Seasonality is one smooth wave | Elective activity follows months and holidays, not a wave | Monthly factors for a split marked elective; no elective admissions on bank holidays |
| Unlimited beds | A full hospital queues patients; demand is not what is recorded | Optional `capacity=`: admissions wait or are diverted when full, and the result reports waits |
| Multi-year projection | The original model had it | Now expressible as dated scenarios (`starts=`); add a helper that builds a year-by-year growth scenario and reports each year |
| Scenario refits are slow | Each scenario is simulated on every refit: about 19 seconds for four scenarios and 20 refits | Run refits in parallel; reuse arrivals across scenarios that only change lengths of stay |
| Uncertainty about the scenario itself | A saving's range assumes stays really do get 10% shorter | Let a scenario's size be a range (`stay=(0.85, 0.95)`), drawn afresh in each refit |
| Remaining stay of the longest-stay patients | Kept in a bed throughout when fewer than five finished stays are as long as theirs; conservative, and crude over a long horizon | Borrow from similar groups or fit a tail to the longest stays, and show the result is better calibrated before adopting it |
| Changes to patients already in hospital | A dated change only affects patients admitted from that date | Apply duration changes to the remaining stay of patients in a bed on the start date |
| Scenarios from the original model | Discharge-ready days and virtual wards are common questions | Add `ready_days=` (a column of days waiting after ready) and `early_discharge=(flag, days, share)` |
| Discharge targets | Turns a stay reduction into a number per week | Port `discharge_targets` as a details table |
| Patients move between wards | A stay is treated as being in one group | Accept ward-stay rows (one per ward episode) as well as spells |
| Left-truncated stays are unused | Stays that began before the period carry information about long stays | Use them in the Kaplan-Meier estimate with delayed entry |
| The original trimmed method | Useful to show a trust what its current method loses | Keep it in the research repo, not here; link to that repo from the docs |

## occupancy

| Item | Why it matters | What to do |
|---|---|---|
| No capacity line | Occupancy is usually read as a percentage | `capacity=` (a number or a table by group and date) and percentage columns |
| Midnight and peak together | Midnight flatters a ward | Report daily peak beside the midnight figure when `freq="h"` |
| By weekday and hour summary | The heat map every ops meeting wants | A details table and a second standard chart |

## synthetic hospital

| Item | Why it matters | What to do |
|---|---|---|
| No surges | `beds` fits surges but the hospital has none to recover | Add an optional wandering multiplier to the truth, off by default |
| No flags | Scenario tests invent their own columns | Add `sdec_eligible`, `ready_date` and similar columns with known shares |
| No theatres, outpatients or waiting list | Needed before those tools can be tested | Add each table when its tool is built, driven by the same truth dictionary |
| No ward moves | Needed for ward-level occupancy | Optional ward-stay table |

## charts and results

| Item | Why it matters | What to do |
|---|---|---|
| One standard chart per tool | Some results have two obvious views | `result.plot(kind=...)`, with `result.charts` listing what is available |
| Number formats | Thousands separators and percentages in hover text and axes | A format on each chart layer |
| Fonts and logo | Brand schemes are more than colours | `set_style(font=...)`; no logo support, leave that to the user's template |
| Dark mode | plotly users ask for it | `set_style(theme="dark")` with colours chosen for a dark surface |

## inputs

| Item | Why it matters | What to do |
|---|---|---|
| Clocks changing | An hourly series has a 23-hour and a 25-hour day each year, which the tools ignore | Decide a convention (core-conventions.md) and apply it in hourly `forecast` and `occupancy` |
| A level added up by mistake | `forecast(value=...)` adds values up by default; beds occupied should be averaged | Flag a value column whose daily totals jump with the number of rows per day |
| Outliers | One impossible value (a spike of a million) passes every check | A check for values many times the usual range, in `forecast` and `compare` |
| Duplicates in date-only tables | Exact copies are only flagged when the table has other columns | Nothing reliable can be done; say so in the documentation |

## package

- Type hints checked with a type checker in CI
- A linter and formatter in CI (ruff)
- Test on the oldest supported pandas and numpy as well as the newest
- The example notebook run in CI, so it cannot go stale
