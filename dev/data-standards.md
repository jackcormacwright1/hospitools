# National datasets

The rule: tools take any table and ask for columns by role. A preset is only a
ready-made mapping from a standard's field names to those roles, plus a few
derivations. Nobody should need a preset to use the package.

## Shape

```python
spells = ht.presets.admitted_care(raw_table)        # returns a table with hospitools' column names
ht.beds(spells, group="ward_group", split="admission_method")
```

Each preset is a dictionary of field names and a short function for derived
columns (emergency or elective from the admission method code, for example).

## Presets to write

| Preset | Source | Feeds |
|---|---|---|
| Admitted patient care | The commissioning dataset for admitted care | occupancy, beds, compare |
| Emergency care | The emergency care dataset | forecast, ed |
| Outpatients | The commissioning dataset for outpatients | clinics |
| Waiting lists | Referral-to-treatment patient-level extracts | waiting_list |
| Federated platform | The canonical data model, where a trust uses it | all |

## Before writing any of them

- Check the current version of each specification and write field names from the published document, with the version in the docstring. Do not write them from memory.
- Use only published specifications. Nothing from any trust's own warehouse, table names or code lists.
- Test each preset on a synthetic table shaped like the standard, generated from the synthetic hospital.
- Local extracts differ from the standard. A preset must fail with a message naming the missing field, never guess.
