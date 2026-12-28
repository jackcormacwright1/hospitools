# hospitools in one minute

Tools for the questions a hospital analyst gets asked. Give a tool a table
and say which columns to use. It gives back an answer, what it assumed, and
what it checked.

## Questions it answers

| Question | Tool |
|---|---|
| How full were we, and how often were we over 92%? | `occupancy` |
| How many attendances, admissions or referrals should we expect? | `forecast` |
| How many beds do we need, and what would shorter stays or more demand do? | `beds` |
| Has this number really changed, or is it ordinary variation? | `spc` |
| How long do stays or waits take, counting those not finished yet? | `event_times` |
| Is this ward, site or period different from that one, and by how much? | `compare` |
| How long is the wait, and how many staff or beds does a target need? | `queue` |
| What would one more clinician do to time in the emergency department? | `ed` |
| Did the change work, or would the number have moved anyway? | `impact` |
| Will we hit the target by the date, and what would it take? | `trajectory` |
| Is this table fit to use? | `data_quality` |
| Where will the waiting list be, and what activity reaches a target? | `waiting_list`, `waiting_list_counts` |
| How many theatre sessions does that take, and how should lists be booked? | `sessions` |

## What you need to bring

One table, with whatever column names you have.

| Tool | One row per | Columns it uses |
|---|---|---|
| `occupancy`, `beds`, `event_times`, `waiting_list` | stay, wait or pathway | when it started; when it ended (empty if it has not); optionally a group such as ward |
| `forecast`, `spc`, `impact`, `trajectory` | event (an attendance, a fall), or a dated measurement | a date or time; optionally a number |
| `compare` | anything | an outcome (a number, or yes/no); a group |
| `queue` | no table | an arrival rate and how long one takes |
| `ed` | attendance | arrived; left; ideally first seen. You also give the rota, or rough clinician minutes |
| `data_quality` | anything dated | a start; optionally an end, an identifier, a group, a number |
| `sessions` | case | its session; start; end; the session's planned start and end |

Two things matter most:

- **Keep the rows that have not finished.** Patients still in hospital, and
  waits still going on, are mostly the long ones. Leave their end empty.
- **Know when the extract was taken.** Rows with no end count as open then.

Nothing leaves your machine.

## When it will not work

- **You only have totals.** `occupancy`, `beds` and `event_times` need one row
  per stay. `forecast` and `spc` are happy with one total per day.
- **Your extract was selected on admission date.** Stays already in progress
  at the start are missing, so early occupancy is too low. Select stays that
  overlap the period.
- **Your times are dates only.** Fine for counts at midnight and lengths
  in days. Hourly occupancy needs real times.
- **There is too little history.** A forecast needs four weeks of days; a
  control chart about fifteen points; a seasonal pattern a full year.
- **You want to know what caused a change.** `impact` measures what was
  different after a date, not why.
- **Your attendances have no first-seen time.** `ed` then leans on the
  rota and clinician minutes you give.
- **Not built yet:** clinics.

## Start

```python
import hospitools as ht

ht.demo("hospitools-demo")     # tutorial notebooks and example data in a new folder
ht.help("guide")               # each tool in more detail: inputs, outputs, limits
ht.help("beds")                # one tool
```
