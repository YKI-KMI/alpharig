"""Overlap accounting for forward labels.

An ``h``-period forward label computed every day contains the same return ``h``
times. Reporting ``n`` rows as if they were ``n`` independent observations
understates the standard error by roughly ``sqrt(h)``, and the mistake is one
of the easiest ways to manufacture significance from nothing.

Everything here answers one question: given these windows, how many independent
observations does this label actually contain?
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from alpharig.stats.effective import (
    overlap_effective_sample_size,
    overconfidence_factor,
)


def label_windows(dates: object, horizon: int) -> pd.DataFrame:
    """Start and end date of each forward label.

    At date ``t`` an ``h``-period label runs from the next trading date through
    ``t + h``. The final ``h`` rows have no complete window and carry ``NaT``.

    Parameters
    ----------
    dates:
        Trading dates, in order.
    horizon:
        Holding window in periods.

    Returns
    -------
    pd.DataFrame
        Frame indexed by ``date`` with ``label_start`` and ``label_end``.

    Raises
    ------
    ValueError
        If ``horizon`` is not positive or dates are duplicated.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one period")
    index = pd.DatetimeIndex(pd.to_datetime(dates)).unique().sort_values()
    if len(index) != len(pd.Index(dates)):
        raise ValueError("dates must not contain duplicates")
    series = pd.Series(index, index=index)
    return pd.DataFrame(
        {
            "label_start": series.shift(-1).to_numpy(),
            "label_end": series.shift(-int(horizon)).to_numpy(),
        },
        index=pd.Index(index, name="date"),
    )


def non_overlapping(
    frame: pd.DataFrame,
    horizon: int,
    offset: int = 0,
) -> pd.DataFrame:
    """Every ``horizon``-th row, so no two labels share a return.

    Raises
    ------
    ValueError
        If ``horizon`` is not positive or ``offset`` is outside ``[0, horizon)``.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one period")
    if not 0 <= int(offset) < int(horizon):
        raise ValueError("offset must be in [0, horizon)")
    return frame.iloc[int(offset) :: int(horizon)]


def concurrency(windows: pd.DataFrame) -> pd.Series:
    """Number of label windows covering each date."""
    index = pd.DatetimeIndex(windows.index)
    starts = index.get_indexer(pd.to_datetime(windows["label_start"]))
    ends = index.get_indexer(pd.to_datetime(windows["label_end"]))
    valid = (starts >= 0) & (ends >= 0)
    delta = np.zeros(len(index) + 1)
    np.add.at(delta, starts[valid], 1.0)
    np.add.at(delta, ends[valid] + 1, -1.0)
    return pd.Series(np.cumsum(delta[:-1]), index=index, name="concurrency")


def uniqueness_weights(windows: pd.DataFrame) -> pd.Series:
    """Average uniqueness of each observation's label window.

    For each row, the mean of ``1 / concurrency`` across the dates its label
    covers. A row whose window overlaps no other window scores 1; a row sharing
    every date with ``h - 1`` others scores about ``1 / h``.
    """
    counts = concurrency(windows)
    inverse = 1.0 / counts.replace(0, np.nan)
    index = pd.DatetimeIndex(windows.index)
    starts = index.get_indexer(pd.to_datetime(windows["label_start"]))
    ends = index.get_indexer(pd.to_datetime(windows["label_end"]))
    weights = np.full(len(index), np.nan)
    for position, (start, end) in enumerate(zip(starts, ends)):
        if start < 0 or end < 0:
            continue
        weights[position] = float(inverse.iloc[start : end + 1].mean())
    return pd.Series(weights, index=index, name="uniqueness")


@dataclass(frozen=True)
class LabelDiagnostics:
    """Overlap accounting for one label construction.

    Attributes
    ----------
    horizon:
        Holding window in periods.
    n_observations:
        Number of labelled rows.
    n_eff:
        ``n_observations / horizon``: the number of non-overlapping
        observations the rows are worth.
    overconfidence:
        ``sqrt(horizon)``: the factor by which a naive t-statistic is inflated.
    mean_uniqueness:
        Mean label uniqueness, when the windows were supplied.
    """

    horizon: float
    n_observations: int
    n_eff: float
    overconfidence: float
    mean_uniqueness: float | None = None

    @classmethod
    def from_counts(
        cls,
        n_observations: float,
        horizon: float,
        mean_uniqueness: float | None = None,
    ) -> "LabelDiagnostics":
        """Build diagnostics from a row count and horizon.

        Raises
        ------
        ValueError
            If ``horizon`` is not positive.
        """
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        rows = max(int(n_observations), 0)
        return cls(
            horizon=float(horizon),
            n_observations=rows,
            n_eff=overlap_effective_sample_size(rows, horizon),
            overconfidence=overconfidence_factor(horizon),
            mean_uniqueness=mean_uniqueness,
        )

    def corrected_t(self, naive_t: float) -> float:
        """Deflate a naive t-statistic computed from overlapping rows."""
        return float(naive_t) / self.overconfidence

    def describe(self) -> str:
        """One-line summary for a report header."""
        text = (
            f"h={self.horizon:g}: {self.n_observations} rows = "
            f"{self.n_eff:.1f} independent observations "
            f"(naive t inflated by {self.overconfidence:.2f}x)"
        )
        if self.mean_uniqueness is not None:
            text += f"; mean uniqueness {self.mean_uniqueness:.3f}"
        return text


def diagnose(
    labels: pd.DataFrame,
    horizon: float,
    windows: pd.DataFrame | None = None,
) -> LabelDiagnostics:
    """Overlap diagnostics for a wide label panel.

    Parameters
    ----------
    labels:
        Wide label panel; missing values are not counted.
    horizon:
        Holding window in periods.
    windows:
        Optional ``label_start``/``label_end`` frame used for uniqueness.

    Returns
    -------
    LabelDiagnostics
        Counts, effective sample size and overconfidence factor.
    """
    rows = int(labels.notna().to_numpy().sum())
    base = LabelDiagnostics.from_counts(rows, horizon)
    if windows is None:
        return base
    weights = uniqueness_weights(windows)
    return replace(base, mean_uniqueness=float(weights.mean()))
