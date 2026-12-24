# Principles

## Every tool

1. **Answers one question an analyst is asked.** The docstring opens with it.
2. **Takes any table.** Columns are asked for by role, with defaults, through `resolve_columns`. No required schema.
3. **Returns a `Result`.** Headline numbers, a tidy table, assumptions in plain words, checks that pass or fail, extra tables in `details`, and a chart.
4. **States its assumptions.** Anything a reader would want to argue with is in `assumptions`, written for someone who is not a statistician.
5. **Checks its inputs and its own output.** A check that fails says what to do about it.
6. **Is tested by recovering the truth.** The synthetic hospital is built from known numbers; a tool passes when it gets them back.
7. **Reports honestly.** Whole beds, not 3.95 of one. Ranges that reflect what the data cannot tell us, not only simulation noise. No claim of a difference that is inside the noise.
8. **Never gives a silent wrong answer.** For any input a tool does one of three things: gives the right answer, fails a named check, or refuses with an error that names the problem. It never guesses (a date format, what "N" means, which rows to drop) without saying so. Every awkward input found is kept as a test in `tests/test_awkward_tables.py`.
9. **Gives the same answer for the same data.** Row order, index labels and how dates or categories are stored must not change a result.
10. **Names carry no meaning.** What a scenario, a column or a group is called must never change a number. Callers' column names are kept apart from the names tools use internally. Random numbers are chosen by what a thing is (its data, what a change does), never by what it is called nor by where its name falls in a sorted list, and no two things share them unless they are meant to move together. Things that cannot be told apart by their data are given separate numbers in name order, which may decide which gets which and nothing else; and a name a result uses itself ("all") is refused as a group's name.
11. **Randomness is partitioned.** Each source of chance (arrivals, lengths of stay, patients already present, each scenario change) has its own stream of random numbers, so that changing one thing cannot disturb the draws of another. Every scenario and every refit is compared on the same random numbers, and a stream is only ever asked for the same things in the same order: a draw whose use of random numbers depends on a scenario's value (a count at a changed rate) is not allowed.
12. **A reported range is never adjusted to look right.** If the answer falls outside its own range, the range stands and a check says so.
13. **Work done for accuracy cannot change the answer.** Simulating more nights beforehand, or adding a scenario that cannot reach the period, leaves every number exactly as it was.
14. **Everything observed is in the model.** Every row a caller supplies is either used or reported as left out; nobody in hospital is dropped because their group is unusual.
15. **What is observed is not resampled.** Uncertainty is estimated for what was estimated (rates, lengths of stay), never for what is known (who is in hospital today).
16. **What is known for certain is checked.** Where the answer's direction or size is fixed whatever the data (fewer patients cannot need more beds; a change that never reaches the period saves nothing), the tool checks its own output against it, in the main estimate and in every refit, and fails loudly. A correction that can break such a constraint is not applied.
16. **Stays light.** numpy and pandas in the base install. Anything heavier is an optional extra with a clear message when it is missing.

## Words

- Plain names for arguments: `start_from`, `under_cost`, `how`. No abbreviations a new analyst would have to look up.
- Headline keys are sentences a manager could read: "core beds (enough on 85% of nights)".
- British spelling in the interface (`colours`).

## Boundaries

- No real patient data anywhere in the repository, the tests or the examples.
- No trust's code, table names, configuration or branding.
- No "NHS" in names or presets. Colours are set by the user.

## Working routine

1. Write the tool up in new-tools.md: question, inputs, method, test.
2. Extend the synthetic hospital if the test needs new truth.
3. Branch, build, test with warnings as errors.
4. README section with an example that runs.
5. Pull request; CI must pass on the oldest and newest supported Python.
6. Update the changelog and remove the item from these plans.
