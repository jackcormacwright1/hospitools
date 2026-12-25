"""Compare groups: is this one different from that one, by how much, and could it be chance?

The answer is always a size and a range, never a bare p-value: "stays are 1.8
nights longer on average (somewhere between 1.2 and 2.4)". A difference is
called clear when the range does not include zero.
"""

from __future__ import annotations

import zlib

from collections.abc import Iterable
from statistics import NormalDist

import numpy as np
import pandas as pd

from hospitools.charts import Chart, Layer
from hospitools.columns import ColumnError, as_flags, copied_rows_check, finite_numbers, resolve_columns, whole_number
from hospitools.results import Check, Result

_MIN_ROWS = 30
_MAX_DRAWS = 40_000_000  # rows x resamples the bootstrap is allowed to draw
_ADJUSTED_RESAMPLES = 500  # the most resamples an adjusted difference uses


def _wilson(successes: int, n: int, z: float) -> tuple[float, float]:
    """A range for a proportion that behaves well for small groups and shares near 0 or 1."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _share_difference(a: np.ndarray, b: np.ndarray, z: float) -> tuple[float, float, float]:
    """Difference in shares (a minus b) with Newcombe's range, built from each group's Wilson range."""
    pa, pb = a.mean(), b.mean()
    la, ua = _wilson(int(a.sum()), len(a), z)
    lb, ub = _wilson(int(b.sum()), len(b), z)
    difference = pa - pb
    return difference, difference - np.sqrt((pa - la) ** 2 + (ub - pb) ** 2), difference + np.sqrt((ua - pa) ** 2 + (pb - lb) ** 2)


def _span(counts) -> int | str:
    """One number if every comparison used the same, otherwise the fewest and the most."""
    return min(counts) if len(counts) == 1 else f"{min(counts)} to {max(counts)}"


def _bootstrap(a: np.ndarray, b: np.ndarray, statistic, resamples: int, level: float, rng) -> tuple[float, float]:
    """Range for statistic(a) - statistic(b): redraw each group from itself many times and see how far it moves."""
    draws = np.empty(resamples)
    for i in range(resamples):
        draws[i] = statistic(a[rng.integers(0, len(a), len(a))]) - statistic(b[rng.integers(0, len(b), len(b))])
    tail = (1 - level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return float(low), float(high)


def _bands(values: pd.Series) -> tuple[pd.Series, str]:
    """Cut a number into about five bands of equal size, giving any value that fills a whole band one to itself.

    Counts with many zeros (previous admissions, cancellations) are the case that matters. Fifths of such a column
    all fall on zero, and cutting at them leaves one band holding everybody, which adjusts for nothing. So a value
    held by a fifth of the rows or more is a band of its own, and the rest are cut into what bands remain.
    """
    share = values.value_counts(normalize=True)
    own = sorted(share[share >= 0.2].index)
    labels = pd.Series(index=values.index, dtype=object)
    for value in own:
        labels[values == value] = f"{value:g}"
    rest = values[~values.isin(own)]
    described = [f"{value:g}" for value in own]
    if len(rest):
        if rest.nunique() > 1:
            cut = pd.qcut(rest, max(5 - len(own), 1), duplicates="drop")
            labels[rest.index] = cut.astype(str)
            described += [f"{band.left:g} to {band.right:g}" for band in cut.cat.categories]
        else:
            labels[rest.index] = f"{rest.iloc[0]:g}"
            described.append(f"{rest.iloc[0]:g}")
    return labels, ", ".join(described)


def _strata(data: pd.DataFrame, adjust: list[str]) -> tuple[pd.Series, dict]:
    """One label per row from the adjustment columns, and the bands any number was cut into.

    Numbers with many values are cut into fifths of the rows given. Those rows must be the two groups being
    compared and no others: bands learned from every group in the table move when a group is added, and the
    difference between two groups would then depend on a third.
    """
    parts, bands = [], {}
    for column in adjust:
        values = data[column]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and values.nunique() > 8:
            values, bands[column] = _bands(values)
        parts.append(values.astype(str))
    return (parts[0].str.cat(parts[1:], sep=" | ") if len(parts) > 1 else parts[0]), bands


def _standardised(values: np.ndarray, strata: np.ndarray, weights: dict) -> float:
    """The group's average if it had the shared mix of strata: each stratum's mean, weighted the same way."""
    frame = pd.Series(values).groupby(strata).mean()
    shared = frame.reindex(list(weights))
    present = shared.notna().to_numpy()
    w = np.array(list(weights.values()))[present]
    return float(np.sum(shared.to_numpy()[present] * w) / w.sum())


def _adjusted_difference(a, sa, b, sb, resamples, level, rng):
    """Difference in averages after giving both groups the same mix of strata, with a bootstrap range."""
    both = sorted(set(sa) & set(sb))
    if not both:
        raise ColumnError("the groups have nothing in common on the adjustment columns, so they cannot be adjusted")
    keep_a, keep_b = np.isin(sa, both), np.isin(sb, both)
    a, sa, b, sb = a[keep_a], sa[keep_a], b[keep_b], sb[keep_b]
    counts = pd.Series(np.concatenate([sa, sb])).value_counts()
    weights = {stratum: float(counts[stratum]) for stratum in both}
    difference = _standardised(a, sa, weights) - _standardised(b, sb, weights)
    draws = np.empty(resamples)
    for i in range(resamples):
        ia, ib = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
        draws[i] = _standardised(a[ia], sa[ia], weights) - _standardised(b[ib], sb[ib], weights)
    tail = (1 - level) / 2
    low, high = np.nanquantile(draws, [tail, 1 - tail])
    matched = (keep_a.sum() + keep_b.sum()) / (len(keep_a) + len(keep_b))
    return difference, float(low), float(high), float(matched)


def _plot(result: Result) -> Chart:
    table = result.table
    measure = table["measure"].iloc[0]
    rows = table[table["measure"] == measure]
    reference = rows["reference"].iloc[0]
    chart = Chart(
        title=f"Difference in {measure} of {result.headline['outcome']} from {reference}",
        ylabel=f"difference from {reference}",
        zero_line=True,
    )
    chart.layers = [Layer("points", "difference and its range", rows["group"].astype(str), rows["difference"], lower=rows["low"], upper=rows["high"], colour=0)]
    return chart


def compare(
    table: pd.DataFrame,
    outcome: str,
    group: str,
    reference=None,
    adjust: str | Iterable[str] | None = None,
    level: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> Result:
    """Compare an outcome between groups, giving the size of each difference and a range for it.

    Parameters
    ----------
    table
        One row per patient, stay, attendance or whatever is being compared.
    outcome
        The column to compare. A yes/no column (true/false, or two values)
        is compared as a share. A column of numbers is compared by its mean
        and its median.
    group
        The column that says which group each row is in.
    reference
        The group every other group is compared with. Defaults to the first
        in sorted order.
    adjust
        Columns to take account of, such as age or how the patient was
        admitted. Both groups are given the same mix of these before they are
        compared, so a difference that only reflects a different mix of
        patients disappears. Numbers are cut into fifths.
    level
        How sure the range is: 0.95 means the true difference should lie
        inside it 19 times in 20.
    resamples
        How many times the data are redrawn to find the range.
    seed
        The same seed gives the same answer.

    Examples
    --------
    >>> import hospitools as ht
    >>> hospital = ht.synthetic.make_hospital(seed=1, days=120, scale=0.3)
    >>> spells = hospital.spells.dropna(subset=["discharged"])
    >>> spells = spells.assign(nights=ht.length_of_stay(spells, "admitted", "discharged"))
    >>> result = ht.compare(spells, outcome="nights", group="ward_group", reference="Medical", resamples=200)
    >>> difference = result.to_frame()
    """
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    resamples = whole_number(resamples, "resamples", minimum=100)
    seed = whole_number(seed, "seed", minimum=0)
    adjust = [adjust] if isinstance(adjust, str) else list(adjust or [])
    if outcome in adjust or group in adjust:
        raise ValueError("adjust cannot include the outcome or the group column: adjusting for either removes the thing being compared")
    if outcome == group:
        raise ValueError("outcome and group are the same column")
    # the caller's adjustment columns are held under names of their own, so that one called "group" or
    # "outcome" cannot land on top of the columns being compared
    held = [f"adjust:{a}" for a in adjust]
    data = resolve_columns(table, ["outcome", "group", *held], {"outcome": outcome, "group": group} | dict(zip(held, adjust)))
    before = len(data)
    if not pd.api.types.is_numeric_dtype(data["outcome"]) and not pd.api.types.is_bool_dtype(data["outcome"]):
        # text read from a file: a blank cell is missing, and numbers may have arrived as text
        text = data["outcome"].astype("string").str.strip()
        data["outcome"] = data["outcome"].where(text != "")
        as_numbers = pd.to_numeric(text.where(text != ""), errors="coerce")
        if as_numbers.notna().sum() == data["outcome"].notna().sum() and as_numbers.notna().any():
            data["outcome"] = as_numbers.astype(float)
    data = data.dropna()
    dropped = before - len(data)
    if data.empty:
        raise ColumnError("no rows have an outcome, a group and every adjustment column")

    values = data["outcome"]
    positive = None
    if pd.api.types.is_bool_dtype(values):
        is_share, positive, y = True, True, values.to_numpy(dtype=float)
    elif pd.api.types.is_numeric_dtype(values):
        # numbers are a share only when they are 0s and 1s; two other values (1 and 2 nights) are still amounts
        is_share = bool(values.isin([0, 1]).all())
        positive, y = (1 if is_share else None), finite_numbers(values, outcome).to_numpy(dtype=float)
    else:
        is_share = True
        try:
            flags, _ = as_flags(values, outcome)  # Y/N, yes/no, true/false
            positive, y = "yes", flags.to_numpy(dtype=float)
        except ColumnError:
            if values.nunique() != 2:
                raise ColumnError(f"column {outcome!r} is neither yes/no nor numbers") from None
            positive = sorted(values.unique(), key=str)[-1]  # two other labels: say which one is counted
            y = (values == positive).to_numpy(dtype=float)
    groups = data["group"].to_numpy()
    names = sorted(pd.unique(groups), key=str)
    if len(names) < 2:
        raise ColumnError(f"column {group!r} has only one group: {names}")
    if reference is None:
        reference = names[0]
    elif reference not in names:
        same_text = [name for name in names if str(name) == str(reference)]  # "3" for a group numbered 3
        if not same_text:
            raise ValueError(f"reference {reference!r} is not one of the groups: {[str(n) for n in names]}")
        reference = same_text[0]
    others = [name for name in names if name != reference]

    def redraws(rows_compared: int) -> int:
        # How many times a comparison is redrawn depends on the two groups in it and on nothing else. It used to
        # depend on every row in the table, so adding a third group changed the range between the first two.
        return int(max(200, min(resamples, _MAX_DRAWS // max(rows_compared, 1))))

    used_counts, adjusted_counts = set(), set()
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    # the same rows in a different order must give the same ranges for the same seed
    order = np.argsort(y, kind="stable")
    y, groups = y[order], groups[order]
    held_values = data[held].iloc[order].reset_index(drop=True) if adjust else None
    b = y[groups == reference]
    rows, matched_shares, band_rows = [], [], []
    for name in others:
        a = y[groups == name]
        if adjust:
            # the bands for this comparison come from these two groups alone, so no other group can move them
            pair = (groups == name) | (groups == reference)
            labels, bands = _strata(held_values[pair], held)
            labels = labels.to_numpy()
            in_group = (groups == name)[pair]
            # rows with the same outcome are put in the order of their strata, so ties cannot depend on the order of the table
            first, second = np.lexsort((labels[in_group], a)), np.lexsort((labels[~in_group], b))
            a, strata_a, b_adjusted, strata_b = a[first], labels[in_group][first], b[second], labels[~in_group][second]
            band_rows += [{"group": name, "reference": reference, "adjusted for": adjust[held.index(column)], "bands": cut} for column, cut in bands.items()]
        # each group's random numbers come from its own values, so neither what a group is called nor which other
        # groups are in the table can change its range
        rng = np.random.default_rng([seed, zlib.crc32(np.ascontiguousarray(a, dtype="float64").tobytes())])
        resamples_used = redraws(len(a) + len(b))
        resamples_adjusted = min(resamples_used, _ADJUSTED_RESAMPLES)  # each one refits every stratum, so fewer
        used_counts.add(resamples_used)
        if adjust:
            adjusted_counts.add(resamples_adjusted)
        base = {"group": name, "reference": reference, "rows in group": len(a), "rows in reference": len(b)}
        if adjust:
            difference, low, high, matched = _adjusted_difference(a, strata_a, b_adjusted, strata_b, resamples_adjusted, level, rng)
            matched_shares.append(matched)
            label = "share (adjusted)" if is_share else "mean (adjusted)"
            rows.append(base | {"measure": label, "group value": np.nan, "reference value": np.nan, "difference": difference, "low": low, "high": high})
        if is_share:
            difference, low, high = _share_difference(a, b, z)
            rows.append(base | {"measure": "share", "group value": a.mean(), "reference value": b.mean(), "difference": difference, "low": low, "high": high})
        else:
            for label, statistic in (("mean", np.mean), ("median", np.median)):
                low, high = _bootstrap(a, b, statistic, resamples_used, level, rng)
                rows.append(base | {"measure": label, "group value": statistic(a), "reference value": statistic(b), "difference": statistic(a) - statistic(b), "low": low, "high": high})
    out = pd.DataFrame(rows)
    out["clear difference"] = (out["low"] > 0) | (out["high"] < 0)
    out = out[["group", "reference", "measure", "group value", "reference value", "difference", "low", "high", "clear difference", "rows in group", "rows in reference"]]
    out = out.sort_values("measure", key=lambda m: m.str.contains("adjusted").map({True: 0, False: 1}), kind="stable").reset_index(drop=True)

    summary = pd.DataFrame({"group": names, "rows": [int((groups == n).sum()) for n in names]})
    if is_share:
        summary["share"] = [y[groups == n].mean() for n in names]
    else:
        summary["mean"] = [y[groups == n].mean() for n in names]
        summary["median"] = [float(np.median(y[groups == n])) for n in names]

    main = out.iloc[0]
    main_rows = out[out["measure"] == main["measure"]]
    headline = {"outcome": outcome, "compared with": str(reference), "measure": main["measure"]}
    if len(others) == 1:
        headline[f"difference ({others[0]} minus {reference})"] = round(float(main["difference"]), 3)
        headline[f"{level:.0%} range"] = f"{main['low']:.3g} to {main['high']:.3g}"
        headline["clear difference"] = bool(main["clear difference"])
    else:
        headline["groups compared with it"] = len(others)
        headline["clear differences"] = int(main_rows["clear difference"].sum())
        biggest = main_rows.loc[main_rows["difference"].abs().idxmax()]
        headline["largest difference"] = f"{biggest['group']}: {biggest['difference']:.3g} ({biggest['low']:.3g} to {biggest['high']:.3g})"

    assumptions = [
        f"Every group is compared with {reference!r}. A difference is the group minus {reference!r}.",
        "A difference is called clear when its range does not include zero. An unclear difference is not "
        "proof of no difference: the range shows how large one could still be.",
        "This shows that groups differ, not why. Patients were not assigned to groups at random, so anything "
        "that differs between the groups could be the reason" + (", beyond what was adjusted for." if adjust else "."),
    ]
    if is_share:
        shown = "true" if positive is True else repr(positive)
        assumptions.append(f"The outcome is yes/no, compared as the share that is {shown}, in units of 1 (0.05 is five percentage points).")
    else:
        assumptions.append(
            f"Ranges for means and medians come from redrawing each group from itself {_span(used_counts)} times, "
            "which assumes no particular shape for the data and suits skewed amounts such as lengths of stay. "
            "It is approximate: with a small group, or a mean dominated by a handful of extreme values, "
            "the true range is wider than the one shown."
        )
    if adjust:
        assumptions.append(
            "Adjusted for " + ", ".join(adjust) + ": both groups are given the same mix of these before comparing. "
            "Rows with no counterpart in the other group are left out of the adjusted figure. "
            f"Its range comes from redrawing the data {_span(adjusted_counts)} times. "
            "Only averages are adjusted, not medians. Numbers are adjusted for in five bands, so differences "
            "within a band are not removed, and nothing that was not listed is adjusted for at all: "
            "an adjusted difference can still reflect casemix. The bands are fifths of the two groups being compared, "
            "taken together, so each comparison has its own and no other group in the table can move them"
            + (" (.details['adjustment bands'])." if band_rows else ".")
        )
    if dropped:
        assumptions.append(f"{dropped} rows with something missing were left out.")

    sizes = summary.set_index("group")["rows"]
    small = [str(n) for n in names if sizes[n] < _MIN_ROWS]
    comparisons = len(others)
    checks = [
        Check(
            "every group has enough rows",
            not small,
            f"smallest group has {int(sizes.min())} rows" + (f"; fewer than {_MIN_ROWS} in: {', '.join(small)}. Their ranges will be wide and rough" if small else ""),
        ),
        Check(
            "few enough comparisons to read one by one",
            comparisons <= 5,
            f"{comparisons} comparison{'s' if comparisons != 1 else ''}"
            + (f": by chance alone about {comparisons * (1 - level):.1f} would look clear even if no group differed" if comparisons > 5 else ""),
        ),
    ]
    if is_share:
        rare = [str(n) for n in names if min(y[groups == n].sum(), (1 - y[groups == n]).sum()) < 5]
        checks.append(Check("both answers occur in every group", not rare, "fewer than 5 of one answer in: " + ", ".join(rare) if rare else "at least 5 of each answer in every group"))
    if adjust:
        worst = min(matched_shares)
        checks.append(
            Check(
                "most rows have a counterpart to be adjusted against",
                worst >= 0.8,
                f"{worst:.0%} of rows are in a stratum that both groups share" + ("; the groups overlap too little for adjustment to be trusted" if worst < 0.8 else ""),
            )
        )
    if band_rows:
        one_band = sorted({f"{row['adjusted for']} ({row['group']} against {row['reference']})" for row in band_rows if ", " not in row["bands"]})
        checks.append(
            Check(
                "each number adjusted for is split into bands",
                not one_band,
                "every number adjusted for falls into at least two bands (.details['adjustment bands'])"
                if not one_band
                else "all in one band: " + "; ".join(one_band) + ". A single band adjusts for nothing, so the adjusted figure is the "
                "unadjusted one under another name. Pass the column as text to adjust for each value separately",
            )
        )
    copied = copied_rows_check(table, 2 + len(adjust))
    if copied:
        checks.append(copied)
    from hospitools._core import record_settings

    settings = record_settings(
        "compare", table, {"outcome": outcome, "group": group, "adjustment": ", ".join(adjust)},
        reference=str(reference), level=level, resamples=resamples, seed=seed,
        **({} if is_share else {"resamples used for means and medians": _span(used_counts)}),
        **({"resamples used for adjusted differences": _span(adjusted_counts)} if adjust else {}),
    )
    return Result("compare", headline, out, assumptions, checks, details={"groups": summary} | ({"adjustment bands": pd.DataFrame(band_rows)} if band_rows else {}), settings=settings, _plotter=_plot)
