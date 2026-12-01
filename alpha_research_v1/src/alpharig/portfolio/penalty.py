"""A turnover penalty that lives inside the fit, not after it.

The usual trick — smooth the positions after the model has spoken — fights the
model's own output and cannot be validated: the smoothing length is chosen on
the same P&L it was tuned for. The alternative here keeps the penalty inside
the regression, as a pull of today's coefficients towards the previous fit's:

    minimise  ||y - X b||^2 + alpha * ||b||^2 + penalty * ||b - b_prev||^2

which has the closed form ``(X'X + (alpha + penalty) I) b = X'y + penalty *
b_prev``. As ``penalty`` grows the model stops changing its mind and the book
stops trading; the loss in gross alpha is the price, and the ledger records both.

``penalty`` is a hyperparameter, so it is tuned the only way this codebase tunes
anything: on net-of-cost walk-forward performance, one value per fold sequence,
with every candidate shown in the returned table rather than only the winner.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpharig.portfolio.backtest import BacktestResult, backtest
from alpharig.portfolio.costs import CostModel
from alpharig.validation.purged import PurgedFold


def fused_ridge(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    penalty: float = 0.0,
    previous: np.ndarray | None = None,
) -> np.ndarray:
    """Ridge shrunk towards a previous coefficient vector.

    Parameters
    ----------
    x:
        Design matrix, rows as observations. Columns should already be
        standardised on the training window; there is no intercept here, so
        the target should be centred by the caller.
    y:
        Target, one value per row.
    alpha:
        Ordinary L2 penalty.
    penalty:
        Weight on ``||b - previous||^2``: the turnover penalty.
    previous:
        Coefficients to shrink towards; ``None`` means zero, which makes the
        fit an ordinary ridge.

    Returns
    -------
    np.ndarray
        Fitted coefficients, shape ``(n_features,)``.

    Raises
    ------
    ValueError
        If ``x`` and ``y`` disagree on length, fewer than two rows are given,
        or a penalty is negative.
    """
    design = np.asarray(x, dtype=float)
    target = np.asarray(y, dtype=float).ravel()
    if design.ndim != 2:
        raise ValueError("x must be a two-dimensional design")
    if design.shape[0] != target.shape[0]:
        raise ValueError("x and y must have the same number of rows")
    if design.shape[0] < 2:
        raise ValueError("a fit needs at least two rows")
    if float(alpha) < 0.0 or float(penalty) < 0.0:
        raise ValueError("alpha and penalty must be non-negative")

    width = design.shape[1]
    anchor = (
        np.zeros(width, dtype=float)
        if previous is None
        else np.asarray(previous, dtype=float).ravel()
    )
    if anchor.shape[0] != width:
        raise ValueError("previous must have one coefficient per column")
    gram = design.T @ design + (float(alpha) + float(penalty)) * np.eye(width)
    return np.linalg.solve(gram, design.T @ target + float(penalty) * anchor)


@dataclass(frozen=True)
class PenaltyChoice:
    """The tuned turnover penalty, with every candidate that was tried.

    Attributes
    ----------
    penalty:
        Selected value: the one with the highest net performance.
    net_bps:
        Its mean net return per date.
    table:
        One row per candidate: ``penalty``, ``gross_bps``, ``cost_bps``,
        ``net_bps``, ``turnover`` and ``net_sharpe``.
    """

    penalty: float
    net_bps: float
    table: pd.DataFrame

    def describe(self) -> str:
        """One line naming the choice and the runners-up."""
        ordered = self.table.sort_values("net_bps", ascending=False)
        best = ordered.iloc[0]
        return (
            f"turnover penalty {self.penalty:g}: net {best['net_bps']:+.2f} bp per "
            f"date over {int(best['n_dates'])} dates (gross "
            f"{best['gross_bps']:+.2f}, cost {best['cost_bps']:.2f}, turnover "
            f"{best['turnover']:.3f}), chosen from {len(self.table)} candidates"
        )


def tune_turnover_penalty(
    fit_positions: Callable[[PurgedFold, float], pd.DataFrame],
    folds: Iterable[PurgedFold],
    forward: pd.DataFrame,
    costs: CostModel,
    penalties: Sequence[float],
    band: float | None = None,
    participation: float = 0.0,
) -> PenaltyChoice:
    """Choose the turnover penalty on net-of-cost walk-forward performance.

    Parameters
    ----------
    fit_positions:
        Called as ``fit_positions(fold, penalty)`` and expected to return that
        fold's *test-date* weights. Fitting inside this callback is what keeps
        the penalty out of the test period.
    folds:
        Fold sequence; only the test dates' weights enter the backtest.
    forward:
        Forward returns aligned at the decision date.
    costs:
        Cost model used for every candidate.
    penalties:
        Candidate values, tried in order. Ties go to the earlier candidate.
    band:
        No-trade band applied to every candidate's book.
    participation:
        Participation assumed by the impact term.

    Returns
    -------
    PenaltyChoice
        The winner and the full table.

    Raises
    ------
    ValueError
        If no fold or no candidate is supplied, or a penalty is negative.
    """
    candidates = [float(value) for value in penalties]
    if not candidates:
        raise ValueError("at least one turnover penalty candidate is required")
    if any(value < 0.0 for value in candidates):
        raise ValueError("turnover penalties must be non-negative")
    sequence = list(folds)
    if not sequence:
        raise ValueError("tuning needs at least one fold")

    rows: list[dict[str, float]] = []
    for penalty in candidates:
        blocks = [fit_positions(fold, penalty) for fold in sequence]
        weights = pd.concat(blocks).sort_index()
        result: BacktestResult = backtest(
            weights,
            forward,
            costs,
            band=band,
            participation=participation,
        )
        rows.append(
            {
                "penalty": penalty,
                "gross_bps": result.gross_bps,
                "cost_bps": result.cost_bps,
                "net_bps": result.net_bps,
                "turnover": result.turnover,
                "n_dates": float(result.n_dates),
                "net_sharpe": result.net_sharpe,
            }
        )
    table = pd.DataFrame(rows)
    best = table.loc[int(table["net_bps"].idxmax())]
    return PenaltyChoice(
        penalty=float(best["penalty"]),
        net_bps=float(best["net_bps"]),
        table=table,
    )
