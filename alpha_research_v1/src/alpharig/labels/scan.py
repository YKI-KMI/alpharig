"""Horizon scan: which holding period does this signal actually predict?

A signal evaluated only at one horizon measures the researcher's guess as much
as the signal. Scanning a declared grid and reporting the whole curve makes the
choice visible; picking the best point on the curve and reporting only that
hides a multiplicity the trial ledger has to count.

The recommendation is the curve's peak refined by a parabola through the
neighbouring horizons on a log-horizon axis, so a genuine peak between grid
points is not rounded to whichever grid point happens to sit nearest.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpharig.labels.overlap import LabelDiagnostics
from alpharig.labels.targets import forward_returns

#: Horizons scanned when the caller does not choose.
DEFAULT_HORIZONS: tuple[int, ...] = (1, 2, 5, 10, 20, 60)


def cross_sectional_ic(
    signal: pd.DataFrame,
    target: pd.DataFrame,
    min_names: int = 5,
) -> pd.Series:
    """Per-date Spearman correlation between signal and target.

    Parameters
    ----------
    signal:
        Wide signal panel, known at each date.
    target:
        Wide label panel for the same dates and names.
    min_names:
        Dates with fewer complete pairs are skipped rather than scored on a
        handful of names.

    Returns
    -------
    pd.Series
        Rank IC per date, sorted by date.
    """
    index = signal.index.intersection(target.index)
    columns = signal.columns.intersection(target.columns)
    left = signal.loc[index, columns].astype(float)
    right = target.loc[index, columns].astype(float)
    values: dict[pd.Timestamp, float] = {}
    for date in index:
        a = left.loc[date]
        b = right.loc[date]
        mask = a.notna() & b.notna()
        if int(mask.sum()) < int(min_names):
            continue
        ranked_signal = a[mask].rank()
        ranked_target = b[mask].rank()
        # A constant cross-section has no ranking to correlate. Numpy would
        # divide by zero to say so, so the date is skipped explicitly: this is
        # also what a degenerate prediction (e.g. an all-missing feature date,
        # where every name receives the intercept) produces.
        if ranked_signal.nunique() < 2 or ranked_target.nunique() < 2:
            continue
        ic = ranked_signal.corr(ranked_target)
        if pd.notna(ic):
            values[pd.Timestamp(date)] = float(ic)
    return pd.Series(values, name="ic", dtype=float).sort_index()


def mean_ic(
    signal: pd.DataFrame,
    target: pd.DataFrame,
    min_names: int = 5,
) -> float:
    """Average cross-sectional rank IC, NaN when nothing is scoreable."""
    values = cross_sectional_ic(signal, target, min_names=min_names)
    return float(values.mean()) if len(values) else float("nan")


def _recommended(ic: pd.Series) -> tuple[int, float]:
    """Peak horizon and a parabola-refined recommendation on log horizons."""
    horizons = [int(h) for h in ic.index]
    scores = ic.to_numpy(dtype=float)
    peak_position = int(np.nanargmax(scores))
    peak = horizons[peak_position]
    if 0 < peak_position < len(horizons) - 1:
        x = np.log(horizons[peak_position - 1 : peak_position + 2])
        y = scores[peak_position - 1 : peak_position + 2]
        if np.isfinite(y).all():
            coefficients = np.polyfit(x, y, 2)
            if coefficients[0] < 0:
                vertex = float(-coefficients[1] / (2.0 * coefficients[0]))
                if x[0] <= vertex <= x[-1]:
                    return peak, float(np.exp(vertex))
    return peak, float(peak)


@dataclass(frozen=True)
class HorizonScan:
    """Rank IC across a grid of holding horizons.

    Attributes
    ----------
    signal:
        Name recorded with the scan.
    ic:
        Mean rank IC indexed by horizon.
    peak_horizon:
        Grid horizon with the highest IC.
    recommended_horizon:
        Peak refined between grid points, in periods.
    n_dates:
        Scoreable dates **per horizon**, indexed by horizon.

    Notes
    -----
    An ``h``-period label is undefined on the last ``h`` dates, so each
    horizon is scored on a different number of dates. Carrying one count for
    the whole curve would understate the effective sample size of the long
    horizons and overstate the short ones.
    """

    signal: str
    ic: pd.Series
    peak_horizon: int
    recommended_horizon: float
    n_dates: pd.Series

    def __post_init__(self) -> None:
        counts = pd.Series(self.n_dates, dtype=float)
        if not counts.index.equals(self.ic.index):
            raise ValueError(
                "n_dates must carry one count per scanned horizon, indexed by horizon"
            )
        if (counts < 0).any():
            raise ValueError("n_dates must be non-negative")
        object.__setattr__(self, "n_dates", counts)

    @property
    def best_ic(self) -> float:
        """IC at the peak horizon."""
        return float(self.ic.loc[self.peak_horizon])

    @property
    def peak_n_dates(self) -> int:
        """Number of dates the peak horizon was scored on."""
        return int(self.n_dates.loc[self.peak_horizon])

    @property
    def peak_n_eff(self) -> float:
        """Effective sample size the peak horizon is worth."""
        return LabelDiagnostics.from_counts(
            self.peak_n_dates, float(self.peak_horizon)
        ).n_eff

    def as_frame(self) -> pd.DataFrame:
        """Scan table with each horizon's own dates and overlap-corrected counts."""
        rows = []
        for horizon, value in self.ic.items():
            diagnostics = LabelDiagnostics.from_counts(
                float(self.n_dates.loc[horizon]), float(horizon)
            )
            rows.append(
                {
                    "horizon": int(horizon),
                    "mean_ic": float(value),
                    "n_dates": diagnostics.n_observations,
                    "n_eff": diagnostics.n_eff,
                    "overconfidence": diagnostics.overconfidence,
                }
            )
        return pd.DataFrame(rows)

    def describe(self) -> str:
        """One-line summary naming the peak and the recommendation."""
        return (
            f"{self.signal}: peak IC {self.best_ic:.4f} at h={self.peak_horizon} "
            f"(recommended h={self.recommended_horizon:.1f} on "
            f"{self.peak_n_dates} dates, n_eff {self.peak_n_eff:.1f})"
        )


def scan_horizons(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    min_names: int = 5,
    min_dates: int = 20,
    name: str = "signal",
) -> HorizonScan:
    """Score one signal against forward labels at every declared horizon.

    Parameters
    ----------
    signal:
        Wide signal panel.
    returns:
        Wide simple-return panel used to build the forward labels.
    horizons:
        Horizons to scan, in periods.
    min_names:
        Minimum complete names per date for that date to be scored.
    min_dates:
        Minimum scored dates per horizon. A shorter scan is noise, so it
        raises instead of returning a number.
    name:
        Signal name recorded with the result.

    Returns
    -------
    HorizonScan
        The curve, its peak and the refined recommendation.

    Raises
    ------
    ValueError
        If the grid is empty, contains non-positive horizons or too few dates
        are scoreable at some horizon.
    """
    grid = sorted({int(horizon) for horizon in horizons})
    if not grid or grid[0] < 1:
        raise ValueError("horizons must be positive periods")
    scores: dict[int, float] = {}
    dates_by_horizon: dict[int, int] = {}
    for horizon in grid:
        target = forward_returns(returns, horizon)
        values = cross_sectional_ic(signal, target, min_names=min_names)
        if len(values) < int(min_dates):
            raise ValueError(
                f"only {len(values)} scoreable dates at h={horizon} "
                f"(need {int(min_dates)}); the scan would be noise"
            )
        scores[horizon] = float(values.mean())
        dates_by_horizon[horizon] = int(len(values))
    ic = pd.Series(scores, name="mean_ic", dtype=float).sort_index()
    dates = pd.Series(dates_by_horizon, name="n_dates", dtype=float).sort_index()
    peak, recommended = _recommended(ic)
    return HorizonScan(
        signal=name,
        ic=ic,
        peak_horizon=int(peak),
        recommended_horizon=float(recommended),
        n_dates=dates,
    )
