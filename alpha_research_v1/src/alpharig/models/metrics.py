"""Model metrics that carry their own sample size.

Every number here is reported with the count it was computed on, and the
summary carries an overlap-corrected t-statistic from Stage 4 rather than the
naive one. A model comparison without that correction is a comparison of
comfort, not of evidence.

Turnover and cost are included because an IC is a statement about ranking, not
about what a portfolio earns: a signal that reorders the book every day can
score well and still lose money, and the report has to show both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpharig.labels.scan import cross_sectional_ic
from alpharig.validation.diagnostics import Significance, significance


@dataclass(frozen=True)
class FoldScore:
    """One fold's out-of-sample performance.

    Attributes
    ----------
    fold_id:
        Fold the predictions came from.
    ic:
        Per-date rank IC on the fold's test dates.
    spread:
        Mean top-minus-bottom return per period, before costs. The portfolio is
        unit long and unit short, so the spread is a gross-2 position.
    turnover:
        Mean one-way turnover: half the sum of absolute weight changes.
    net_spread:
        Mean spread after ``turnover * cost``.
    net_sharpe:
        Net spread divided by its own dispersion, annualised.
    """

    fold_id: int
    ic: pd.Series
    spread: float
    turnover: float
    net_spread: float
    net_sharpe: float

    @property
    def n_dates(self) -> int:
        """Scored test dates in this fold."""
        return int(len(self.ic))

    @property
    def mean_ic(self) -> float:
        """Mean rank IC, NaN when no date was scoreable."""
        return float(self.ic.mean()) if len(self.ic) else float("nan")

    @property
    def ic_ir(self) -> float:
        """IC information ratio: mean IC divided by its dispersion."""
        if len(self.ic) < 2:
            return float("nan")
        spread = float(self.ic.std(ddof=1))
        return float(self.ic.mean() / spread) if spread > 0 else float("nan")

    def describe(self) -> str:
        """One line a report can print per fold."""
        return (
            f"fold {self.fold_id}: IC {self.mean_ic:+.4f} over {self.n_dates} dates "
            f"(IR {self.ic_ir:+.2f}), spread {self.spread * 1e4:+.1f} bp, "
            f"turnover {self.turnover:.2f}, net Sharpe {self.net_sharpe:+.2f}"
        )


@dataclass(frozen=True)
class ModelScore:
    """A model's pooled out-of-sample result across folds.

    Attributes
    ----------
    model:
        Model name.
    folds:
        Per-fold scores, in fold order.
    horizon:
        Label horizon the ICs were computed over, in periods.
    """

    model: str
    folds: tuple[FoldScore, ...]
    horizon: int

    @property
    def ic(self) -> pd.Series:
        """Per-date IC concatenated across folds."""
        if not self.folds:
            return pd.Series(dtype=float, name="ic")
        return pd.concat([fold.ic for fold in self.folds]).sort_index()

    @property
    def n_dates(self) -> int:
        """Scored test dates in total."""
        return int(len(self.ic))

    @property
    def n_eff(self) -> float:
        """Overlap-corrected sample size, ``n_dates / horizon``."""
        return self.n_dates / float(self.horizon)

    @property
    def mean_ic(self) -> float:
        """Mean rank IC across every scored date."""
        values = self.ic
        return float(values.mean()) if len(values) else float("nan")

    @property
    def spread(self) -> float:
        """Mean gross spread per period, averaged over folds."""
        return float(np.mean([fold.spread for fold in self.folds])) if self.folds else float("nan")

    @property
    def turnover(self) -> float:
        """Mean one-way turnover, averaged over folds."""
        return float(np.mean([fold.turnover for fold in self.folds])) if self.folds else float("nan")

    @property
    def net_sharpe(self) -> float:
        """Mean net-of-cost Sharpe, averaged over folds."""
        return (
            float(np.mean([fold.net_sharpe for fold in self.folds]))
            if self.folds
            else float("nan")
        )

    def significance(self) -> Significance:
        """Mean IC with an overlap-corrected t-statistic.

        Raises
        ------
        ValueError
            If fewer than two dates were scored or the IC series has no
            dispersion.
        """
        return significance(self.ic, float(self.horizon))

    def describe(self) -> str:
        """One line naming the model, its IC and its effective sample size."""
        return (
            f"{self.model}: IC {self.mean_ic:+.4f} over {self.n_dates} dates "
            f"(n_eff {self.n_eff:.1f}), IC IR "
            f"{float(np.mean([f.ic_ir for f in self.folds])):+.2f}, turnover "
            f"{self.turnover:.2f}, net Sharpe {self.net_sharpe:+.2f}"
        )


def long_short_weights(
    predictions: pd.DataFrame,
    top_fraction: float = 1.0 / 3.0,
    min_names: int = 5,
) -> pd.DataFrame:
    """Dollar-neutral top/bottom weights from each date's predictions.

    Ranks are tie-broken by position, so the long and short sides are always
    disjoint even when many names share a score.

    Parameters
    ----------
    predictions:
        Dates x names score panel.
    top_fraction:
        Share of names on each side, strictly between zero and one half.
    min_names:
        Dates with fewer scored names are left flat.

    Returns
    -------
    pd.DataFrame
        Weights of ``+1/k`` on the long side and ``-1/k`` on the short side.

    Raises
    ------
    ValueError
        If ``top_fraction`` is outside ``(0, 0.5)`` or ``min_names`` is below 2.
    """
    if not 0.0 < float(top_fraction) < 0.5:
        raise ValueError("top_fraction must be in (0, 0.5)")
    if int(min_names) < 2:
        raise ValueError("min_names must be at least 2")
    weights = pd.DataFrame(
        0.0, index=predictions.index, columns=predictions.columns
    )
    for date in predictions.index:
        values = predictions.loc[date].astype(float).dropna()
        if len(values) < int(min_names):
            continue
        size = min(max(1, int(round(len(values) * float(top_fraction)))), len(values) // 2)
        if size < 1:
            continue
        ranks = values.rank(method="first")
        long_side = ranks.nlargest(size).index
        short_side = ranks.nsmallest(size).index
        weights.loc[date, long_side] = 1.0 / size
        weights.loc[date, short_side] = -1.0 / size
    return weights


def score_predictions(
    predictions: pd.DataFrame,
    target: pd.DataFrame,
    fold_id: int = 0,
    cost_bps: float = 10.0,
    periods_per_year: float = 252.0,
    min_names: int = 5,
    top_fraction: float = 1.0 / 3.0,
) -> FoldScore:
    """Score one fold's predictions: IC, spread, turnover, net Sharpe.

    Parameters
    ----------
    predictions:
        Dates x names scores, restricted to the fold's test dates.
    target:
        Wide forward-return panel the scores are judged against.
    fold_id:
        Identifier recorded on the result.
    cost_bps:
        Round-trip cost per unit of turnover, in basis points. Must be
        non-negative; zero is allowed for a deliberately gross figure.
    periods_per_year:
        Annualisation factor for the net Sharpe.
    min_names:
        Minimum scored names per date for that date to enter the IC.
    top_fraction:
        Share of names on each side of the long-short book.

    Returns
    -------
    FoldScore
        The fold's IC series and net-of-cost summary.

    Raises
    ------
    ValueError
        If the cost is negative, the horizon of annualisation is not positive,
        or no date can be scored.
    """
    if cost_bps < 0.0:
        raise ValueError("cost_bps must be non-negative")
    if periods_per_year <= 0.0:
        raise ValueError("periods_per_year must be positive")

    ic = cross_sectional_ic(predictions, target, min_names=min_names)
    weights = long_short_weights(predictions, top_fraction, min_names)
    aligned = target.reindex(index=weights.index, columns=weights.columns)
    # A zero-weight name with a missing return must not void the date, so only
    # held names are required to be priced.
    held = weights != 0.0
    masked = aligned.where(held)
    complete = masked.notna().sum(axis=1).to_numpy() == held.sum(axis=1).to_numpy()
    spread = (weights * masked).sum(axis=1, skipna=True)
    spread = spread[complete & (held.sum(axis=1) > 0)]
    if spread.empty:
        raise ValueError("no date produced a long-short spread; check the scores")

    changes = weights.diff().abs().sum(axis=1)
    if len(weights):
        changes.iloc[0] = weights.iloc[0].abs().sum()
    turnover = 0.5 * changes.reindex(spread.index).fillna(0.0)
    net = spread - turnover * float(cost_bps) / 1e4
    dispersion = float(net.std(ddof=1)) if len(net) > 1 else float("nan")
    sharpe = (
        float(net.mean() / dispersion) * math.sqrt(float(periods_per_year))
        if np.isfinite(dispersion) and dispersion > 0.0
        else float("nan")
    )
    return FoldScore(
        fold_id=int(fold_id),
        ic=ic,
        spread=float(spread.mean()),
        turnover=float(turnover.mean()),
        net_spread=float(net.mean()),
        net_sharpe=float(sharpe),
    )
