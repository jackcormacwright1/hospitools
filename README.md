# hospitools

Analysis and simulation tools for hospital operations, in Python.

**Status: early development.** The foundations are in place: flexible column
mapping, a shared result object, a synthetic hospital to test against, and a first
tool (bed occupancy). The interface may still change.

## Quick start

```python
import hospitools as ht

hospital = ht.synthetic.make_hospital(seed=1)      # a fake hospital: no patient data needed
result = ht.occupancy(hospital.spells, group="ward_group", period_start=hospital.start)

print(result)              # the headline numbers
result.summary()           # the same, as a table
result.to_frame()          # the full output, ready to export
result.assumptions         # what the tool assumed, in plain words
result.diagnostics()       # what it checked, and whether each check passed
result.plot()              # the standard chart (needs matplotlib)
```

Every tool returns the same kind of result object, so you read every answer the
same way.

## Use your own table

Every hospital names its columns differently, so tools ask for columns by name
and need only the few they use. Nothing else about your table matters.

```python
import pandas as pd
import hospitools as ht

stays = pd.DataFrame({
    "AdmDate": ["2026-01-01 09:00", "2026-01-02 14:30"],
    "DischDate": ["2026-01-03 11:00", None],          # empty = still in hospital
    "WardType": ["Surgical", "Medical"],
})

result = ht.occupancy(stays, start="AdmDate", end="DischDate", group="WardType", freq="h")
```

If your table should cover a set period, say when it starts with `period_start=`.
The tool then checks that patients already in a bed at that moment are in the
table. An extract selected on admission date leaves them out, which makes early
counts too low; the result tells you when that has happened and what to select
instead.

Problems are reported early and by name: a missing column, a value that is not a
date, or a discharge before its admission raises a `ColumnError` saying which
column and which rows.

## The synthetic hospital

`ht.synthetic.make_hospital()` returns linked tables generated from known
parameters:

- `hospital.ed_attendances`: one row per emergency department attendance.
- `hospital.spells`: one row per inpatient stay. Every emergency stay follows an
  attendance that ended in admission. The hospital is full from day one: stays
  already in progress at the start are included, with their earlier admission
  times, and patients still in hospital at the end have no discharge time.
- `hospital.truth`: the parameters everything was drawn from (demand, weekday
  and seasonal patterns, admission rates, length-of-stay distributions).

Because the truth is known, each tool is tested by checking that it recovers it.
Nothing in it is real patient data.

## Planned

Analysers (forecasting, association, classification, group comparison,
time-to-event) and simulators (beds, emergency department, theatre sessions,
waiting lists, clinics), all built on these foundations.

## Install

```
pip install hospitools            # core
pip install "hospitools[plot]"    # with charts
```

The version on PyPI is the first release (column mapping only). To use what is
described above before the next release, install from this repository:

```
pip install "git+https://github.com/jackcormacwright1/hospitools"
```

## Licence

MIT.
