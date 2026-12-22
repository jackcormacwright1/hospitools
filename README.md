# hospitools

Analysis and simulation tools for hospital operations, in Python.

**Status: early development.** This first release contains only the column-mapping
layer that the tools will be built on. The interface may change.

## The idea

Every hospital names its columns differently. `hospitools` asks for columns by
*role* (an admission time, a discharge time, a grouping) and you say which of
your columns plays each role. Nothing else about your table matters.

```python
import pandas as pd
import hospitools as ht

stays = pd.DataFrame({
    "AdmDate": ["2026-01-01 09:00", "2026-01-02 14:30"],
    "DischDate": ["2026-01-03 11:00", "2026-01-02 20:00"],
    "WardType": ["Surgical", "Medical"],
})

table = ht.resolve_columns(
    stays,
    roles=["admitted", "discharged", "group"],
    columns={"admitted": "AdmDate", "discharged": "DischDate", "group": "WardType"},
    datetimes=["admitted", "discharged"],
)
ht.check_interval(table, start="admitted", end="discharged")
print(ht.length_of_stay(table, start="admitted", end="discharged"))
```

Problems are reported early and by name: a missing column, a value that is not a
date, or a discharge before its admission raises a `ColumnError` saying which
column and which rows.

## Planned

Analysers (forecasting, association, classification, group comparison,
time-to-event) and simulators (beds, emergency department, theatre sessions,
waiting lists, clinics), all sharing this input layer and a common result object.

## Install

```
pip install hospitools
```

## Licence

MIT.
