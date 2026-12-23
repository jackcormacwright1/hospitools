# Roadmap

Status at the time of writing: 0.1.3 is on PyPI. 0.2.0 is built and waiting
to be released, apart from real-data validation, which is ongoing work
outside this repository.

Two rules shape everything below.

1. **Uncertainty comes with the tool.** A simulator answer without a range for
   what the data cannot tell us is falsely precise. Every simulator supports
   parameter uncertainty (`refits`) from its first release, and none reaches
   1.0 without it.
2. **Design for integration now.** The whole-hospital model is a 2.0 question,
   but the things it would need (one meaning of time, one shape for patients
   and events, one description of resources, one kind of scenario) are agreed
   and used from 0.2. See [core-conventions.md](core-conventions.md).

Numbering: the third number is fixes only; the second adds tools without
breaking anything; the first changes when existing code would break or the
promise to users changes.

## 0.1.3: hardening (released)

- [x] Every tool run against awkward tables, each case kept as a test
- [x] Dates never guessed: ambiguous day/month text, numbers and mixed time zones are refused
- [x] Arguments checked before any work is done
- [x] New checks for duplicated extracts, mostly-empty series, totals counted as events, daily data forecast hourly
- [x] Same data in a different row order gives the same answer
- [x] Example notebook run as a test
- [ ] The independent reviewer's own regression tests, if they can be obtained

## 0.2.0: shared foundations

No new questions answered; the ground the simulators will stand on.

- [x] Conventions for time, patients and events and scenarios written down and applied to the existing tools (core-conventions.md). Resources are written down and wait for the first tool that has them
- [x] One `Scenario` that every simulator accepts, with dates and combining
- [x] `refits` fast enough in `beds` to be on by default, and the shape of the answer defined for every simulator to come
- [x] `result.to_excel(path)`: results, assumptions and checks in one workbook
- [ ] Independent validation on real hospital data begins, under that organisation's governance and outside this repository, following validation-protocol.md. Only the write-up comes back here. It is listed this early on purpose: it is the item most likely to change everything after it

## 0.2.1: review fixes (built, not yet released)

- [x] Five faults in `beds` found by independent review of 0.2.0, and one of the same kind in `compare`, each with a regression test
- [x] Refit ranges no longer count simulation noise as uncertainty

## 0.2.2: review fixes (built, not yet released)

- [x] Three faults in `beds` found by independent review of 0.2.1, each with a regression test
- [x] Refit ranges built from paired differences and never adjusted afterwards
- [x] Random numbers drawn backwards in time, so the warm-up length cannot change an answer

## 0.3.0: outputs people can use

Two items raised by the same review come first, because they change what a
decision can rest on:

- **A range for what each scenario saves.** Run the baseline and the scenario on each refit, on the same random numbers, and report the spread of the difference: beds saved, its range, and the share of refits in which it saves at least a stated number of beds. "22 beds saved (14 to 31)" is a basis for an investment; "22" is not
- **A workbook that can be audited on its own.** Two more sheets in `to_excel`: Parameters (package version, date run, seed, runs, refits, horizon, cover, which columns were used) and Scenario definitions (each change, its size, flag, groups and dates). A result needs to carry its own settings for this
- A check on whether enough refits were run: report how much a range moves between two halves of the refits

- Capacity lines and percentages in `occupancy`; weekday-by-hour summary
- Hourly demand and daytime peak in `beds`
- `group=` in `forecast`; an interval for a total; outside drivers; steadier holiday effects
- `event_times`: time-to-event summaries with patients who have not got there yet

## 0.4.0: emergency department

- `ed` simulator: arrivals by hour, acuity streams, staffing by shift, time in department
- Ships with `refits`, and with `queue` (analytic queueing answers) as its independent check

## 0.5.0: theatres

- `sessions`: list booking, utilisation, overrun risk. With `refits`

## 0.6.0: waiting lists and clinics

- `waiting_list` and `clinics`. With `refits`

## 0.7.0: national datasets

- Optional presets that map published specifications onto the tools' column roles (data-standards.md)
- Scotland and Northern Ireland bank holidays

## 0.8.0: tools that feed each other

- A forecast driving `beds`; `ed` admissions driving `beds`
- Beds with a capacity limit, so patients wait
- This is the test of the 0.2 conventions: if linking two tools needs glue code, the conventions were wrong

## 0.9.0: release candidate

- Validation write-up published
- Interface review: every argument name and result column; anything to be renamed is renamed here, with warnings
- Documentation site with one page per question an analyst asks

## 1.0.0: stable

The same contents as 0.9 with a promise attached: code written against 1.x
keeps working until 2.0. Conditions:

- Every tool validated against real data at one organisation or more
- Every simulator reports parameter uncertainty
- Interface frozen
- One outside user or more has reported back

## 1.x: depth

- `associate` and `categorise`
- One-page reports from any result
- Speed: parallel backtests and refits
- Worked case studies, each a full operational question end to end

## 2.0.0: one hospital, one model

Describe the hospital once and ask questions of the whole: the emergency
department feeds beds, full beds hold patients in the department, theatres
compete with emergencies for beds, discharges set the pace of the waiting
list. Scenarios run across the system. This breaks the tool-per-table
interface, which is why it is a major version. It may never be the right
move: separate tools are easy to trust and explain, and a whole-hospital model
is neither. Decide after 0.8 shows how well the tools link.

## 3.0.0: beyond one hospital

Speculative. Either systems (several sites plus community and social care
capacity) or a platform (a stable interface for other people's tools).

## Not planned

- Anything that needs real patient data in the repository or the tests
- A dashboard application
- Machine-learning prediction for individual patients
