"""Net-of-cost P&L, because a gross figure is not a result.

The arithmetic is deliberately dull: a weight held at ``t`` earns the return
realised over ``t+1``, and every rupee of notional traded pays the cost model's
one-way charge. Three things make it honest rather than merely simple:

* The forward returns are supplied **already aligned at the decision date**
  (build them with :func:`alpharig.labels.forward_returns`), so the function
  cannot accidentally pair a weight with a return that had already happened.
* Turnover is measured on the book actually held, after any no-trade band, not
  on the target book. A band that halves the trading therefore shows up as half
  the cost, which is the only way its value can be judged.
* The opening book is charged. Buying the first day's positions is a trade.

The result carries gross, cost and net in the same units, so the cost drag is
visible instead of being folded into a single number nobody can decompose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpharig.portfolio.bands import apply_band_frame
from alpharig.portfolio.costs import CostModel

#: Periods per year used to annualise the net Sharpe.
PERIODS_PER_YEAR = 252.0


@dataclass(frozen=True)
class BacktestResult:
    """Gross and net performance of one book.

    Attributes
    ----------
    gross_bps:
        Mean gross return per date, in basis points of the book.
    cost_bps:
        Mean cost per date, in basis points of the book.
    net_bps:
        ``gross_bps - cost_bps``.
    turnover:
        Mean one-way turnover per date, ``0.5 * sum(|dw|)``.
    n_dates:
        Dates in the backtest.
    net_sharpe:
        Annualised net return divided by its dispersion.
    """

    gross_bps: float
    cost_bps: float
    net_bps: float
    turnover: float
    n_dates: int
    net_sharpe: float

    @property
    def cost_share(self) -> float:
        """Cost as a fraction of gross, NaN when gross is not positive."""
        if self.gross_bps <= 0.0:
            return float("nan")
        return self.cost_bps / self.gross_bps

    def describe(self) -> str:
        """One line a report can print."""
        return (
            f"{self.n_dates} dates: gross {self.gross_bps:+.2f} bp, cost "
            f"{self.cost_bps:.2f} bp, net {self.net_bps:+.2f} bp per date "
            f"({self.cost_share:.0%} of gross), turnover {self.turnover:.3f}, "
            f"net Sharpe {self.net_sharpe:+.2f}"
        )


def backtest(
    weights: pd.DataFrame,
    forward: pd.DataFrame,
    costs: CostModel,
    band: float | None = None,
    capital: float = 1.0,
    participation: float = 0.0,
) -> BacktestResult:
    """P&L a book would have earned net of trading costs.

    Parameters
    ----------
    weights:
        Dates x names target weights as a fraction of ``capital``. Names
        absent from ``forward`` are treated as unpriceable and held flat.
    forward:
        Dates x names return realised after the position dated ``t``, aligned
        at ``t``. Build it with
        :func:`alpharig.labels.forward_returns`.
    costs:
        The cost model charged on traded notional.
    band:
        No-trade band in weight units; ``None`` trades to target every date.
    capital:
        Book value the weights are measured against.
    participation:
        Participation the impact term assumes, in ``[0, 1]``. A single
        book-wide number is an approximation: the ADV-aware version belongs
        with the capacity report, which knows each name's volume.

    Returns
    -------
    BacktestResult
        Gross, cost and net means, turnover and the net Sharpe.

    Raises
    ------
    ValueError
        If either panel is empty, the weights are unindexed, or ``capital`` is
        not positive.
    """
    if float(capital) <= 0.0:
        raise ValueError("capital must be positive")
    target = weights.astype(float)
    if not isinstance(target.index, pd.DatetimeIndex):
        raise ValueError("weights must be indexed by date")
    if target.empty:
        raise ValueError("weights must cover at least one date")
    returns = forward.astype(float).reindex(index=target.index, columns=target.columns)
    if returns.empty:
        raise ValueError("forward returns must cover the weights' date index")

    held = (
        apply_band_frame(target, float(band)) if band is not None else target.fillna(0.0)
    )
    priceable = returns.notna()
    held = held.where(priceable, 0.0)

    gross = (held * returns.fillna(0.0)).sum(axis=1) * float(capital)
    changes = held.diff().abs().sum(axis=1)
    if len(held):
        changes.iloc[0] = held.iloc[0].abs().sum()
    traded = changes.fillna(0.0) * float(capital)
    charge = costs.one_way_bps(participation) / 1e4
    cost = traded * charge

    net = gross - cost
    dispersion = float(net.std(ddof=1)) if len(net) > 1 else float("nan")
    sharpe = (
        float(net.mean() / dispersion) * math.sqrt(PERIODS_PER_YEAR)
        if np.isfinite(dispersion) and dispersion > 0.0
        else float("nan")
    )
    return BacktestResult(
        gross_bps=float(gross.mean()) * 1e4,
        cost_bps=float(cost.mean()) * 1e4,
        net_bps=float(net.mean()) * 1e4,
        turnover=float(0.5 * traded.mean() / float(capital)),
        n_dates=int(len(net)),
        net_sharpe=float(sharpe),
    )


def turnover(weights: pd.DataFrame) -> pd.Series:
    """One-way turnover per date of a weight panel.

    Parameters
    ----------
    weights:
        Dates x names weights.

    Returns
    -------
    pd.Series
        ``0.5 * sum(|dw|)`` per date, with the opening book counted as a
        trade from zero.
    """
    values = weights.astype(float).fillna(0.0)
    changes = values.diff().abs().sum(axis=1)
    if len(values):
        changes.iloc[0] = values.iloc[0].abs().sum()
    return (0.5 * changes).fillna(0.0)
