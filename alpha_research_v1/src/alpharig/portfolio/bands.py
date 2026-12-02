"""No-trade bands: when a gap is not worth paying to close.

Rebalancing every date to the target book is a decision to pay the spread for
every small change in a score. The band says the opposite: leave the position
alone until the gap is large enough that the holding loss it causes exceeds the
cost of closing it, and then close only down to the point where the two are
equal.

With a quadratic holding cost ``0.5 * a * gap**2`` (``a`` = curvature) and a
linear trade cost ``c`` per unit, the marginal condition is

    a * remaining_gap = c        ->        remaining_gap = c / a

so the band is ``c / a`` and the trade is ``gap - c / a``: the band edge, not
the target. Trading all the way to the target is available as ``full=True``,
and it is worse whenever the gap sits beyond the band — the last ``c / a`` of
the gap costs more to close than it saves.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def holding_cost(gap: float, curvature: float) -> float:
    """Quadratic cost of holding a position ``gap`` away from its target.

    Parameters
    ----------
    gap:
        Distance between the target and the held position, in whatever unit
        the two share (shares, notional, weight).
    curvature:
        ``a``: how fast the holding loss grows with the gap.

    Returns
    -------
    float
        ``0.5 * a * gap**2``.

    Raises
    ------
    ValueError
        If ``curvature`` is not positive.
    """
    if float(curvature) <= 0.0:
        raise ValueError("curvature must be positive")
    return 0.5 * float(curvature) * float(gap) ** 2


def cost_band(cost_per_unit: float, curvature: float) -> float:
    """Band implied by a linear trade cost and a quadratic holding cost.

    Parameters
    ----------
    cost_per_unit:
        ``c``: cost of trading one unit.
    curvature:
        ``a``: curvature of the holding cost.

    Returns
    -------
    float
        ``c / a``, the gap at which closing one more unit stops paying.

    Raises
    ------
    ValueError
        If the cost is negative or the curvature is not positive.
    """
    if float(cost_per_unit) < 0.0:
        raise ValueError("cost_per_unit must be non-negative")
    if float(curvature) <= 0.0:
        raise ValueError("curvature must be positive")
    return float(cost_per_unit) / float(curvature)


def band_trade(
    target: float,
    held: float,
    band: float,
    full: bool = False,
) -> float:
    """Units to trade from ``held`` towards ``target`` under a no-trade band.

    Parameters
    ----------
    target:
        Desired position.
    held:
        Position actually held.
    band:
        Gap below which nothing is traded. Zero means trade on any gap.
    full:
        Trade the whole gap instead of stopping at the band edge.

    Returns
    -------
    float
        Signed trade size; zero inside the band.

    Raises
    ------
    ValueError
        If ``band`` is negative.
    """
    if float(band) < 0.0:
        raise ValueError("band must be non-negative")
    gap = float(target) - float(held)
    if abs(gap) <= float(band):
        return 0.0
    if full:
        return gap
    return math.copysign(abs(gap) - float(band), gap)


def apply_band(
    targets: pd.Series,
    initial: float = 0.0,
    band: float = 0.0,
    full: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Walk a target series through the band rule.

    Parameters
    ----------
    targets:
        Desired position per date, in order.
    initial:
        Position held before the first date.
    band:
        No-trade band.
    full:
        Trade to the target rather than to the band edge.

    Returns
    -------
    tuple of pd.Series
        ``(held, trades)`` indexed like ``targets``.
    """
    values = pd.Series(targets, dtype=float)
    held = np.empty(len(values), dtype=float)
    trades = np.empty(len(values), dtype=float)
    position = float(initial)
    for offset, target in enumerate(values.to_numpy(dtype=float)):
        if math.isnan(target):
            trades[offset] = 0.0
        else:
            trades[offset] = band_trade(target, position, band, full=full)
            position += trades[offset]
        held[offset] = position
    return (
        pd.Series(held, index=values.index, name="held"),
        pd.Series(trades, index=values.index, name="trade"),
    )


def apply_band_frame(
    targets: pd.DataFrame,
    band: float,
    full: bool = False,
) -> pd.DataFrame:
    """Apply the band rule to every name of a target-weight panel.

    Parameters
    ----------
    targets:
        Dates x names desired weights.
    band:
        No-trade band in weight units.
    full:
        Trade to the target rather than to the band edge.

    Returns
    -------
    pd.DataFrame
        Dates x names weights actually held. A name with no target on a date
        keeps the weight it had.
    """
    values = targets.astype(float)
    held = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    position = pd.Series(0.0, index=values.columns)
    for date in values.index:
        desired = values.loc[date]
        trade = pd.Series(
            [
                band_trade(target, current, band, full=full)
                for target, current in zip(desired, position)
            ],
            index=values.columns,
            dtype=float,
        ).where(desired.notna(), 0.0)
        position = position + trade.fillna(0.0)
        held.loc[date] = position
    return held
