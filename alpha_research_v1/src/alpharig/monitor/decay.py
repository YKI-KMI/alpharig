"""How fast an edge fades, measured before the P&L says so.

An IC that falls from 0.055 to 0.019 over fifteen months is decaying at

    lambda = ln(0.055 / 0.019) / 15 = 0.0709 per month

which is a half-life of ``ln 2 / lambda = 9.8`` months. That number is worth
having before the P&L turns down, because the P&L is the last thing to know:
costs, a regime change and a crowded factor all move it, and by the time it
has moved the model has already been paid for months of nothing.

Two views are kept apart. :func:`decay_curve` says what the IC *was* at 1, 2,
3... whole months after each training end. :func:`fit_decay` puts an
exponential through that curve and returns the rate, the half-life and a
quality figure. A third fact matters and is not in either: whether the decay
was gradual or one bad month, which :attr:`DecayFit.collapse` reports so a
cliff is not described as a half-life.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

#: How a curve fell: smoothly, or mostly in one step.
Collapse = Literal["graceful", "abrupt"]


def decay_rate(ic_start: float, ic_end: float, months: float = 1.0) -> float:
    """Exponential decay rate between two ICs.

    Parameters
    ----------
    ic_start:
        IC at the earlier point. Must be positive: a log ratio is undefined
        otherwise, and a negative IC has no meaningful half-life.
    ic_end:
        IC at the later point. Must be positive.
    months:
        Months between the two points. Must be positive.

    Returns
    -------
    float
        ``ln(ic_start / ic_end) / months``: positive when the IC fell, zero
        when it was flat and negative when it improved.
    """
    if float(ic_start) <= 0.0 or float(ic_end) <= 0.0:
        raise ValueError("decay is measured between positive ICs")
    if float(months) <= 0.0:
        raise ValueError("months must be positive")
    return math.log(float(ic_start) / float(ic_end)) / float(months)


def half_life(rate: float) -> float:
    """Months for the IC to halve at a constant decay rate.

    Parameters
    ----------
    rate:
        Decay rate per month, as returned by :func:`decay_rate`.

    Returns
    -------
    float
        ``ln 2 / rate``, or infinity when the rate is zero or negative: a flat
        or improving curve has no half-life, and saying so is more useful than
        returning a negative number.
    """
    if float(rate) <= 0.0:
        return math.inf
    return math.log(2.0) / float(rate)


def decay_curve(
    ic: pd.Series,
    training_ends: object,
    months: int = 12,
    min_dates: int = 3,
) -> pd.Series:
    """Mean IC by whole months since the most recent training end.

    Each scored date is attributed to the latest training end at or before it,
    so a date can never be counted against a model that had not been fitted
    yet. The training month itself (offset zero) is excluded: it is in-sample
    by construction, and including it would make every curve start high.

    Parameters
    ----------
    ic:
        Per-date IC series, indexed by date. Dates before every training end
        are ignored.
    training_ends:
        Dates on which a model was fitted, in any order.
    months:
        Largest offset reported, in whole months.
    min_dates:
        Dates a month needs before its mean is reported.

    Returns
    -------
    pd.Series
        Mean IC indexed by months after the training end, ascending.

    Raises
    ------
    ValueError
        If ``ic`` has no dated index, ``months`` or ``min_dates`` is not
        positive, no training end is supplied, or no month has enough dates.
    """
    if int(months) < 1:
        raise ValueError("months must be positive")
    if int(min_dates) < 1:
        raise ValueError("min_dates must be positive")
    ends = pd.DatetimeIndex(pd.to_datetime(list(training_ends)))  # type: ignore[arg-type]
    if len(ends) == 0:
        raise ValueError("at least one training end is required")
    ends = ends.sort_values()
    values = pd.Series(ic, dtype=float).dropna().sort_index()
    if not isinstance(values.index, pd.DatetimeIndex):
        raise ValueError("ic must be indexed by date")

    buckets: dict[int, list[float]] = {}
    for date, value in values.items():
        prior = ends[ends <= date]
        if len(prior) == 0:
            continue
        end = prior[-1]
        offset = (date.year - end.year) * 12 + (date.month - end.month)
        if 1 <= offset <= int(months):
            buckets.setdefault(int(offset), []).append(float(value))

    rows = {
        offset: float(np.mean(sample))
        for offset, sample in buckets.items()
        if len(sample) >= int(min_dates)
    }
    if not rows:
        raise ValueError(
            "no month after a training end has enough scored dates to report"
        )
    return pd.Series(rows, name="mean_ic", dtype=float).sort_index()


@dataclass(frozen=True)
class DecayFit:
    """An exponential fitted through a decay curve.

    Attributes
    ----------
    rate:
        ``lambda`` per month. Negative when the fitted IC improves.
    ic0:
        Fitted IC at month zero.
    r2:
        Coefficient of determination of the fit in log space.
    n_points:
        Months the fit used.
    collapse:
        ``"abrupt"`` when one month carries at least half of the total
        decline, ``"graceful"`` otherwise.
    """

    rate: float
    ic0: float
    r2: float
    n_points: int
    collapse: Collapse

    @property
    def half_life(self) -> float:
        """Months for the fitted IC to halve; infinity when it is not falling."""
        return half_life(self.rate)

    def describe(self) -> str:
        """One line for a report header."""
        return (
            f"decay {self.rate:+.4f}/month, half-life {self.half_life:.1f} "
            f"months ({self.collapse}), r2 {self.r2:.3f} on {self.n_points} months"
        )


def fit_decay(ics: pd.Series) -> DecayFit:
    """Fit ``IC(t) = ic0 * exp(-rate * t)`` to a decay curve.

    The fit is least squares on ``log IC`` against the index, so it weights a
    proportional fall equally at every level instead of letting the first
    month dominate.

    Parameters
    ----------
    ics:
        Mean IC indexed by months after the training end (or any numeric time
        axis in months).

    Returns
    -------
    DecayFit
        Rate, half-life, fit quality and collapse type.

    Raises
    ------
    ValueError
        If fewer than two points are supplied, a value is not positive, or the
        index is not numeric.
    """
    values = pd.Series(ics, dtype=float).dropna().sort_index()
    if len(values) < 2:
        raise ValueError("a decay fit needs at least two months")
    if (values <= 0.0).any():
        raise ValueError(
            "the exponential fit needs positive ICs; report the raw curve instead"
        )
    try:
        time = np.asarray(values.index, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("the decay curve's index must be a numeric time axis") from error

    logged = np.log(values.to_numpy(dtype=float))
    slope, intercept = np.polyfit(time, logged, 1)
    predicted = intercept + slope * time
    residual = float(np.sum((logged - predicted) ** 2))
    total = float(np.sum((logged - logged.mean()) ** 2))
    r2 = 1.0 - residual / total if total > 0.0 else 1.0

    decline = float(values.iloc[0] - values.iloc[-1])
    steps = np.diff(values.to_numpy(dtype=float))
    largest = float(-steps.min()) if len(steps) else 0.0
    collapse: Collapse = (
        "abrupt" if decline > 0.0 and largest >= 0.5 * decline else "graceful"
    )
    return DecayFit(
        rate=float(-slope),
        ic0=float(np.exp(intercept)),
        r2=float(r2),
        n_points=int(len(values)),
        collapse=collapse,
    )
