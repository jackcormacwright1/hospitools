# Validating on real data

How to test hospitools against a real hospital's data without any of that data
leaving the organisation or entering this repository. Nothing below needs to
be run by the package author: an analyst inside the organisation can do all of
it, and only the completed summary table at the end comes back.

## Ground rules

- The work is done inside the organisation, on its machines, under its own
  information governance approval. Get that approval first and record its
  reference in the write-up.
- No row-level data, no patient identifiers, no small numbers and no extracts
  leave. What comes back is the table in "What to report": a few dozen
  aggregate numbers.
- Nothing organisation-specific goes into this repository: no table names, no
  code lists, no site names unless the organisation agrees to be named.
- Record the hospitools version and the Python and pandas versions used.

## The idea

Every test has the same shape: **fit on an earlier period, predict a later
one, then compare with what really happened.** The later period must not be
shown to the tool. This is the same test the synthetic hospital allows, on
data where the truth was not chosen by the package author.

Use at least three years where possible: two to fit on, one to check against.
Repeat with the split moved by six months if there is enough data, because one
year can be unusual.

## Tests

### 1. Occupancy against the hospital's own census

- Run `occupancy` on a year of stays, selected as stays overlapping the year.
- Compare with the organisation's own recorded midnight bed state for the same
  nights.
- Report: mean difference, largest difference, and the share of nights within
  2% of each other.
- A gap here is about data definitions (which wards count, how transfers and
  leave are recorded), and has to be understood before anything else is
  trusted.

### 2. Forecast against what happened

- Daily emergency attendances and daily emergency admissions.
- For each of 12 start dates a month apart: fit on everything before, forecast
  28 days, compare.
- Run once with `holidays="england"` and once without, and once with
  `methods="all"`.
- Report: mean absolute error as a percentage of the mean; the share of actual
  days inside the 90% interval; which method was chosen how often.
- The claim being tested: the interval holds about 90% of days.

### 3. Beds against what happened

- Fit `beds` on year 1 (stays overlapping it, with patients still in hospital
  at its end left open). Simulate year 2.
- Compare with actual midnight occupancy in year 2: the mean, and the bed
  numbers that were in fact enough on 85% and 95% of nights.
- Report: simulated and actual for each of the three figures; whether each
  actual figure lies inside the refit range; the result of every check.
- Repeat by ward group, and with `split` set to emergency against elective.
- The claims being tested: the figures are within a few percent, and the
  ranges contain the truth most of the time.
- Important: a hospital that ran full in year 2 recorded what it could hold,
  not what was demanded. If escalation beds were open or patients waited in
  the emergency department, say so, because the comparison is then against a
  capped number.

### 4. Beds from today

- For each of 12 dates a month apart: `start_from="current"`, 28 nights.
- Report: the share of actual nights inside the band, by week ahead.

### 5. Compare against a known answer

- Pick a difference the organisation already knows and has measured another
  way (length of stay between two sites, admission rate by a triage category).
- Report: the published figure and the tool's figure with its range.

### 6. What broke

- Any input the tool refused, with the message.
- Any check that failed, and whether it was right to.
- Anything that had to be changed in the extract to make it run.
- Anything the result said that a local expert knew to be wrong.

This section matters most. A tool that is right on clean data and silently
wrong on real data is the failure this protocol exists to find.

## What to report

One row per test, and nothing more detailed than this:

| Test | Figure | Tool | Actual | Inside the range? | Checks failed |
|---|---|---|---|---|---|
| Occupancy | mean beds occupied | | | n/a | |
| Forecast, ED attendances | error as % of mean | | n/a | share of days: | |
| Beds, whole hospital | mean occupied | | | | |
| Beds, whole hospital | core beds (85%) | | | | |
| Beds, whole hospital | escalation beds (95%) | | | | |
| Beds from today | share of nights in band | | n/a | | |
| Compare | chosen difference | | | | |

Plus section 6 in prose, the versions used, and the governance reference.

## Afterwards

- Each thing that broke becomes an issue and a test, built from a synthetic
  table that reproduces the problem, never from the real data.
- The summary table goes into the documentation, with the organisation named
  only if it agrees.
- If a claim failed (an interval that held 70% of days, a bed number 10% out),
  the documentation says so until it is fixed.
