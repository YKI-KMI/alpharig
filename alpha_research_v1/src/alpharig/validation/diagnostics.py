"""Standing diagnostics that keep a reported IC honest.

Four questions, asked of every result before anyone believes it:

1. How many independent observations does this IC average over? A
   cross-sectional mean IC over ``T`` dates has standard error ``1/sqrt(T)``
   under the null, no matter how many names each date contains.
2. How big is the best IC a search of ``N`` worthless signals would produce?
   ``sqrt(2 ln N) / sqrt(T)`` — the number a reported IC has to beat.
3. How much smaller is the uncertainty a row-counted split claims than the one
   a date-counted split can defend? The ratio is ``sqrt(N)``.
4. How much of the test label have the training rows already seen? A random
   row split shares label windows; a purged date-grouped split shares none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpharig.labels.scan import cross_sectional_ic
from alpharig.labels.targets import forward_returns


@dataclass(frozen=True)
class Significance:
    """A mean IC with the sample size it is really worth.

    Attributes
    ----------
    mean_ic:
        Average cross-sectional rank IC.
    n_dates:
        Number of scored dates.
    n_eff:
        ``n_dates / horizon``: non-overlapping observations.
    naive_t:
        ``mean / (std / sqrt(n_dates))``.
    corrected_t:
        ``naive_t / sqrt(horizon)``, the deflation overlapping labels require.
    """

    mean_ic: float
    n_dates: int
    n_eff: float
    naive_t: float
    corrected_t: float

    def describe(self) -> str:
        """One-line summary for a report."""
        return (
            f"IC {self.mean_ic:+.4f} on {self.n_dates} dates "
            f"(n_eff {self.n_eff:.1f}): naive t {self.naive_t:.2f}, "
            f"corrected t {self.corrected_t:.2f}"
        )


def significance(ic: pd.Series, horizon: float) -> Significance:
    """Turn an IC series into a t-statistic that survives the overlap correction.

    Parameters
    ----------
    ic:
        Per-date IC values.
    horizon:
        Label horizon in periods.

    Returns
    -------
    Significance
        Mean IC, counts, naive and deflated t-statistics.

    Raises
    ------
    ValueError
        If fewer than two dates are scored, the IC series has no dispersion,
        or the horizon is not positive.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    values = pd.Series(ic, dtype=float).dropna()
    n_dates = int(len(values))
    if n_dates < 2:
        raise ValueError("significance needs at least two scored dates")
    mean = float(values.mean())
    spread = float(values.std(ddof=1))
    if spread == 0.0:
        raise ValueError("the IC series has no dispersion; a t-statistic is undefined")
    naive = mean / (spread / math.sqrt(n_dates))
    return Significance(
        mean_ic=mean,
        n_dates=n_dates,
        n_eff=n_dates / float(horizon),
        naive_t=float(naive),
        corrected_t=float(naive / math.sqrt(float(horizon))),
    )


def null_ic_se(n_dates: int) -> float:
    """Standard error of a mean cross-sectional IC under the null.

    Each date contributes one independent cross-sectional observation, so the
    standard error is ``1 / sqrt(T)`` and adding names to each date does not
    shrink it.

    Raises
    ------
    ValueError
        If ``n_dates`` is not positive.
    """
    if int(n_dates) < 1:
        raise ValueError("n_dates must be positive")
    return 1.0 / math.sqrt(float(n_dates))


def expected_max_ic(n_trials: int, n_dates: int) -> float:
    """Noise band for the best |IC| among ``n_trials`` independent signals.

    ``sqrt(2 ln N) * SE`` with ``SE = 1 / sqrt(T)``. This is the band a
    reported IC has to clear; it grows with the number of things tried, which
    is why every trial is logged.

    The formula is the leading-order ceiling, not the mean maximum: for 150
    trials the realised maximum is about 2.5 band-units below it (see the
    acceptance test). Using the ceiling means the alarm errs towards silence,
    which is the right error for a check whose false positive is "stop a real
    result".

    Raises
    ------
    ValueError
        If either count is not positive.
    """
    if int(n_trials) < 1:
        raise ValueError("n_trials must be positive")
    if int(n_dates) < 1:
        raise ValueError("n_dates must be positive")
    return math.sqrt(2.0 * math.log(float(n_trials))) / math.sqrt(float(n_dates))


def row_vs_date_gap(n_rows: int, n_dates: int) -> dict[str, float]:
    """Uncertainty a row-counted split claims versus a date-counted one.

    Parameters
    ----------
    n_rows:
        Rows in the panel (names x dates).
    n_dates:
        Distinct dates.

    Returns
    -------
    dict
        ``row_se``, ``date_se`` and the ``inflation`` a row-counted split
        applies to every t-statistic, which is ``sqrt(names per date)``.

    Raises
    ------
    ValueError
        If either count is not positive.
    """
    if int(n_rows) < 1 or int(n_dates) < 1:
        raise ValueError("n_rows and n_dates must be positive")
    row_se = 1.0 / math.sqrt(float(n_rows))
    date_se = 1.0 / math.sqrt(float(n_dates))
    return {
        "row_se": row_se,
        "date_se": date_se,
        "inflation": date_se / row_se,
    }


def random_row_split(
    dates: object,
    test_fraction: float = 0.5,
    seed: int = 0,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Split rows at random, ignoring dates. The wrong way, kept for contrast.

    Raises
    ------
    ValueError
        If ``test_fraction`` is not strictly between zero and one.
    """
    if not 0.0 < float(test_fraction) < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    index = pd.DatetimeIndex(pd.to_datetime(list(dates)))  # type: ignore[arg-type]
    rng = np.random.default_rng(seed)
    mask = rng.random(len(index)) < float(test_fraction)
    return index[~mask], index[mask]


def date_grouped_split(
    dates: object,
    test_fraction: float = 0.2,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Split on dates: the last ``test_fraction`` of the calendar is held out.

    Raises
    ------
    ValueError
        If ``test_fraction`` is not strictly between zero and one.
    """
    if not 0.0 < float(test_fraction) < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    index = pd.DatetimeIndex(pd.to_datetime(list(dates))).sort_values()  # type: ignore[arg-type]
    cut = int(round(len(index) * (1.0 - float(test_fraction))))
    cut = min(max(cut, 1), len(index) - 1)
    return index[:cut], index[cut:]


def label_overlap(
    calendar: object,
    train_dates: object,
    test_dates: object,
    horizon: int,
) -> dict[str, float]:
    """How much of the test labels the training rows have already seen.

    Two rows ``horizon - d`` periods apart share ``horizon - d`` return dates,
    so any training row within ``horizon - 1`` periods of a test row consumes
    part of the test outcome.

    Parameters
    ----------
    calendar:
        The trading calendar the dates belong to.
    train_dates, test_dates:
        Dates on each side of a split.
    horizon:
        Label horizon in periods.

    Returns
    -------
    dict
        ``max_shared_days`` (largest shared return window) and ``share``
        (fraction of training rows sharing at least one date).

    Raises
    ------
    ValueError
        If the horizon is not positive or a date is not in the calendar.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one period")
    index = pd.DatetimeIndex(pd.to_datetime(list(calendar)))  # type: ignore[arg-type]
    train = index.get_indexer(pd.to_datetime(list(train_dates)))  # type: ignore[arg-type]
    test = index.get_indexer(pd.to_datetime(list(test_dates)))  # type: ignore[arg-type]
    if (train < 0).any() or (test < 0).any():
        raise ValueError("every date must be a trading date of the calendar")
    if len(train) == 0 or len(test) == 0:
        return {"max_shared_days": 0.0, "share": 0.0}
    ordered = np.sort(test)
    upper = np.searchsorted(ordered, train, side="left")
    lower = np.clip(upper - 1, 0, len(ordered) - 1)
    upper = np.clip(upper, 0, len(ordered) - 1)
    distance = np.minimum(
        np.abs(train - ordered[lower]), np.abs(ordered[upper] - train)
    )
    shared = np.maximum(int(horizon) - distance, 0)
    return {
        "max_shared_days": float(shared.max()),
        "share": float((shared > 0).mean()),
    }


def shuffled_label_null(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    horizon: int = 5,
    n_shuffles: int = 50,
    seed: int = 0,
    min_names: int = 5,
) -> pd.Series:
    """IC of the same signal against cross-sectionally shuffled labels.

    Shuffling names within each date preserves the label distribution and
    destroys any signal-label relation, so the result is a null distribution
    for this exact panel. A real result should stand outside it.

    Parameters
    ----------
    signal:
        Wide signal panel.
    returns:
        Wide simple-return panel.
    horizon:
        Label horizon in periods.
    n_shuffles:
        Number of shuffles.
    seed:
        Random seed.
    min_names:
        Minimum complete names per date.

    Returns
    -------
    pd.Series
        Mean IC per shuffle.

    Raises
    ------
    ValueError
        If ``n_shuffles`` is not positive.
    """
    if int(n_shuffles) < 1:
        raise ValueError("n_shuffles must be positive")
    target = forward_returns(returns, horizon)
    values = target.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(int(n_shuffles)):
        order = np.argsort(rng.random(values.shape), axis=1)
        shuffled = pd.DataFrame(
            np.take_along_axis(values, order, axis=1),
            index=target.index,
            columns=target.columns,
        )
        scores.append(float(cross_sectional_ic(signal, shuffled, min_names).mean()))
    return pd.Series(scores, name="null_ic", dtype=float)
