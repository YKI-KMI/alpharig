"""How much money a signal can carry before it stops paying.

Alpha does not scale with size; the cost of extracting it does. The standard
shape is

    net(Q) = alpha * Q - c * Q ** (1 + gamma)

with ``alpha`` the per-unit gross return and ``c * Q ** gamma`` the per-unit
cost. Profit rises while marginal alpha exceeds marginal cost and falls after,
which fixes two sizes worth quoting:

* **Break-even** ``(alpha / c) ** (1 / gamma)`` — where net profit is zero.
* **Profit-maximum** ``(alpha / (c * (1 + gamma))) ** (1 / gamma)`` — where
  ``alpha = c * (1 + gamma) * Q ** gamma``.

The peak is always inside the break-even size, and the gap between them is the
room a strategy has before it starts paying for the privilege of existing.

Two limits sit on top of the arithmetic: a position may not exceed a declared
share of ADV (7.5% by default), and the answer is only meaningful per liquidity
bucket — capacity is set by the illiquid names, so a single book-wide number
hides where the constraint comes from.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

#: Default cap on a position as a share of its ADV.
DEFAULT_ADV_FRACTION = 0.075

#: Default ADV buckets, in currency: illiquid, mid, liquid.
DEFAULT_BUCKETS = (0.0, 1e7, 5e7, math.inf)
DEFAULT_BUCKET_LABELS = ("illiquid", "mid", "liquid")


def capacity_profit(
    size: float,
    alpha: float,
    cost_coefficient: float,
    gamma: float,
) -> float:
    """Net profit at a deployment size.

    Parameters
    ----------
    size:
        ``Q``, in whatever unit the capacity is measured in.
    alpha:
        Gross return per unit of ``Q``.
    cost_coefficient:
        ``c`` in ``c * Q ** gamma``.
    gamma:
        Cost curvature; must be positive.

    Returns
    -------
    float
        ``alpha * Q - c * Q ** (1 + gamma)``.

    Raises
    ------
    ValueError
        If ``alpha``, ``c`` or ``gamma`` is not positive.
    """
    _check(alpha, cost_coefficient, gamma)
    value = float(size)
    return float(alpha) * value - float(cost_coefficient) * value ** (1.0 + float(gamma))


def break_even_capacity(
    alpha: float,
    cost_coefficient: float,
    gamma: float,
) -> float:
    """Size at which net profit is zero.

    Parameters
    ----------
    alpha:
        Gross return per unit of size.
    cost_coefficient:
        ``c`` in ``c * Q ** gamma``.
    gamma:
        Cost curvature.

    Returns
    -------
    float
        ``(alpha / c) ** (1 / gamma)``.

    Raises
    ------
    ValueError
        If ``alpha``, ``c`` or ``gamma`` is not positive.
    """
    _check(alpha, cost_coefficient, gamma)
    return (float(alpha) / float(cost_coefficient)) ** (1.0 / float(gamma))


def profit_max_capacity(
    alpha: float,
    cost_coefficient: float,
    gamma: float,
) -> float:
    """Size at which net profit peaks.

    Parameters
    ----------
    alpha:
        Gross return per unit of size.
    cost_coefficient:
        ``c`` in ``c * Q ** gamma``.
    gamma:
        Cost curvature.

    Returns
    -------
    float
        ``(alpha / (c * (1 + gamma))) ** (1 / gamma)``.

    Raises
    ------
    ValueError
        If ``alpha``, ``c`` or ``gamma`` is not positive.
    """
    _check(alpha, cost_coefficient, gamma)
    return (float(alpha) / (float(cost_coefficient) * (1.0 + float(gamma)))) ** (
        1.0 / float(gamma)
    )


def adv_limit(adv: float, fraction: float = DEFAULT_ADV_FRACTION) -> float:
    """Largest position a name's liquidity allows.

    Parameters
    ----------
    adv:
        Average daily volume in currency.
    fraction:
        Share of ADV a position may hold.

    Returns
    -------
    float
        ``adv * fraction``.

    Raises
    ------
    ValueError
        If ``adv`` is negative or ``fraction`` is outside ``(0, 1]``.
    """
    if float(adv) < 0.0:
        raise ValueError("adv must be non-negative")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    return float(adv) * float(fraction)


def cap_to_adv(
    positions: pd.Series,
    adv: pd.Series,
    fraction: float = DEFAULT_ADV_FRACTION,
) -> pd.Series:
    """Clip each position to its ADV limit, keeping the sign.

    Parameters
    ----------
    positions:
        Desired position per name, in currency.
    adv:
        Average daily volume per name, same index.
    fraction:
        Share of ADV a position may hold.

    Returns
    -------
    pd.Series
        Capped positions.

    Raises
    ------
    ValueError
        If ``adv`` is missing a name in ``positions``.
    """
    values = pd.Series(positions, dtype=float)
    volume = pd.Series(adv, dtype=float).reindex(values.index)
    if volume.isna().any():
        missing = list(volume.index[volume.isna()])
        raise ValueError(f"no ADV for names: {missing}")
    limit = volume * float(fraction)
    return values.clip(lower=-limit, upper=limit)


def bucket_capacity(
    positions: pd.Series,
    adv: pd.Series,
    fraction: float = DEFAULT_ADV_FRACTION,
    buckets: tuple[float, ...] = DEFAULT_BUCKETS,
    labels: tuple[str, ...] = DEFAULT_BUCKET_LABELS,
) -> pd.DataFrame:
    """Capacity report by liquidity bucket.

    Parameters
    ----------
    positions:
        Desired position per name, in currency.
    adv:
        Average daily volume per name, same index.
    fraction:
        Share of ADV a position may hold.
    buckets:
        ADV bucket edges, ascending.
    labels:
        Bucket names, one fewer than ``buckets``.

    Returns
    -------
    pd.DataFrame
        One row per bucket: ``names``, ``gross`` (desired), ``capacity``
        (``fraction`` of the bucket's ADV), ``capped_gross`` (after the limit)
        and ``utilisation`` (``gross / capacity``; above one means the bucket
        is over its limit).

    Raises
    ------
    ValueError
        If an ADV is missing or the labels do not match the edges.
    """
    values = pd.Series(positions, dtype=float)
    volume = pd.Series(adv, dtype=float).reindex(values.index)
    if volume.isna().any():
        missing = list(volume.index[volume.isna()])
        raise ValueError(f"no ADV for names: {missing}")
    if len(labels) != len(buckets) - 1:
        raise ValueError("need one label per bucket interval")

    capped = cap_to_adv(values, volume, fraction)
    assigned = pd.cut(volume, bins=list(buckets), labels=list(labels), right=False)
    frame = pd.DataFrame(
        {"desired": values.abs(), "capped": capped.abs(), "bucket": assigned},
        index=values.index,
    )
    rows = []
    for label, group in frame.groupby("bucket", observed=False):
        capacity = float(fraction) * float(volume.loc[group.index].sum())
        gross = float(group["desired"].sum())
        rows.append(
            {
                "bucket": str(label),
                "names": int(len(group)),
                "gross": gross,
                "capacity": capacity,
                "capped_gross": float(group["capped"].sum()),
                "utilisation": gross / capacity if capacity > 0.0 else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("bucket")


def _check(alpha: float, cost_coefficient: float, gamma: float) -> None:
    """Reject a capacity curve that has no interior maximum."""
    if float(alpha) <= 0.0:
        raise ValueError("alpha must be positive")
    if float(cost_coefficient) <= 0.0:
        raise ValueError("cost_coefficient must be positive")
    if float(gamma) <= 0.0:
        raise ValueError("gamma must be positive")


def capacity_table(
    alpha: float,
    cost_coefficient: float,
    gamma: float,
    sizes: object = None,
) -> pd.DataFrame:
    """Net profit across a range of sizes, with both landmarks marked.

    Parameters
    ----------
    alpha:
        Gross return per unit of size.
    cost_coefficient:
        ``c`` in ``c * Q ** gamma``.
    gamma:
        Cost curvature.
    sizes:
        Sizes to evaluate; defaults to 40 points from zero to twice the
        break-even size.

    Returns
    -------
    pd.DataFrame
        ``size`` and ``net`` columns.
    """
    reach = break_even_capacity(alpha, cost_coefficient, gamma)
    grid = (
        np.linspace(0.0, 2.0 * reach, 40)
        if sizes is None
        else np.asarray(sizes, dtype=float)
    )
    net = alpha * grid - cost_coefficient * grid ** (1.0 + float(gamma))
    return pd.DataFrame({"size": grid, "net": net})
