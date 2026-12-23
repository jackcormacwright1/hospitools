# Roadmap

Status at the time of writing: `occupancy`, `forecast` and `beds` are merged.
PyPI has 0.0.1 (column mapping only).

## 0.1.0: a first useful release

The aim is one analyst being able to answer three real questions on their own
table: how full were we, what is coming, how many beds do we need.

- [x] Column mapping, result object, synthetic hospital
- [x] `occupancy`
- [x] `forecast` (five methods, holidays, lopsided costs)
- [x] `beds` (steady and current starts, scenarios, refit ranges)
- [x] Charts in matplotlib and plotly, brand colours
- [ ] `compare`: is this group different from that one, and by how much (see new-tools.md)
- [ ] Example notebook that chains the tools on the synthetic hospital
- [ ] Documentation pass: every public function has a worked example in its docstring
- [ ] The short list in refinements.md marked "before 0.1"
- [ ] Release (release-checklist.md)

## 0.2.0: flow through the front door and theatres

- `ed`: emergency department simulator (arrivals by hour, acuity streams, staffing by shift, time in department)
- `sessions`: theatre list booking (port of the theatre scheduling model)
- `event_times`: time-to-event summaries with censoring (length of stay, time to discharge-ready, time in department)
- Hourly occupancy by ward with a daytime peak, to sit beside the midnight census in `beds`
- Presets for the national emergency care and admitted patient datasets (data-standards.md)

## 0.3.0: waiting lists and clinics

- `waiting_list`: stock-and-flow projection of a referral-to-treatment list, with clock rules kept generic
- `clinics`: outpatient capacity against demand, did-not-attend rates, follow-up ratios
- `queue`: analytic queueing answers (Erlang) as a fast check on any simulator
- `associate` and `categorise`: the remaining analysers (new-tools.md)

## 0.4.0 and after

- Linking tools: a forecast feeding `beds`, `ed` feeding `beds`
- Uncertainty everywhere: every simulator offers `refits`
- A documentation site with one page per question an analyst asks
- Reports: a result exported to a one-page HTML or Word summary

## Not planned

- Anything that needs real patient data in the repository or the tests
- A dashboard application. The package returns results and charts; dashboards belong in the user's own tools
- Machine-learning prediction for individual patients. This is a package for operational questions about services
