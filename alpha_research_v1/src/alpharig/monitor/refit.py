"""Refit cadence: how often retraining pays for the trading it causes.

A refit is not free and it is not neutral. Fitting more often keeps the book
closer to the current model; fitting less often leaves a stale book in place
through exactly the changes that made a refit worth doing. The trade is settled
the only way this repository settles anything: run the same fit callback at
several cadences, hold each book between refits, and compare **net** P&L.

The callback is the seam that keeps this honest. It is asked for one date's
book at a time and is expected to fit on data up to that date; the function
here never sees the model, only the books, so it cannot leak a later fit into
an earlier date.

An ensemble of the last few refits is the alternative to choosing one cadence:
averaging the recent books damps the refit-to-refit noise without pretending
the older fit is still current.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

from alpharig.portfolio.backtest import BacktestResult, backtest
from alpharig.portfolio.costs import CostModel


def refit_schedule(dates: object, cadence: int = 63) -> pd.DatetimeIndex:
    """Dates a model is refitted on.

    Parameters
    ----------
    dates:
        The trading calendar, in order.
    cadence:
        Trading dates between refits; 63 is roughly a quarter.

    Returns
    -------
    pd.DatetimeIndex
        The first date and every ``cadence``-th date after it.

    Raises
    ------
    ValueError
        If the calendar is empty, the cadence is not positive, or it is at
        least as long as the calendar (one refit is not a cadence).
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(list(dates)))  # type: ignore[arg-type]
    if len(calendar) == 0:
        raise ValueError("a refit schedule needs a calendar")
    if int(cadence) < 1:
        raise ValueError("cadence must be at least one date")
    if int(cadence) >= len(calendar):
        raise ValueError(
            f"cadence {int(cadence)} leaves at most one refit in "
            f"{len(calendar)} dates"
        )
    return calendar[:: int(cadence)]


def ensemble_recent(
    books: Sequence[pd.DataFrame],
    n: int = 3,
) -> pd.DataFrame:
    """Average the last ``n`` refit books, name by name.

    Parameters
    ----------
    books:
        Books in refit order, oldest first.
    n:
        How many of the most recent books to average.

    Returns
    -------
    pd.DataFrame
        One book of mean weights, indexed at the newest book's last date. A
        name missing from one book is averaged over the books that have it.

    Raises
    ------
    ValueError
        If no book is supplied or ``n`` is not positive.
    """
    if not books:
        raise ValueError("an ensemble needs at least one book")
    if int(n) < 1:
        raise ValueError("n must be positive")
    recent = [frame.astype(float) for frame in list(books)[-int(n) :]]
    mean = pd.concat(recent, ignore_index=True).mean(axis=0)
    book = mean.to_frame().T
    book.index = pd.Index([recent[-1].index[-1]])
    return book


@dataclass(frozen=True)
class RefitChoice:
    """The selected refit cadence, with every candidate's net result.

    Attributes
    ----------
    cadence:
        Selected cadence: the highest net P&L, ties to the earlier candidate.
    net_bps:
        Its mean net return per date.
    table:
        One row per candidate: ``cadence``, ``refits``, ``gross_bps``,
        ``cost_bps``, ``net_bps``, ``turnover`` and ``net_sharpe``.
    """

    cadence: int
    net_bps: float
    table: pd.DataFrame

    def describe(self) -> str:
        """One line naming the cadence and what it cost to get there."""
        best = self.table.loc[self.table["cadence"] == float(self.cadence)].iloc[0]
        return (
            f"refit every {self.cadence} dates: {int(best['refits'])} refits, "
            f"net {best['net_bps']:+.2f} bp per date (gross "
            f"{best['gross_bps']:+.2f}, cost {best['cost_bps']:.2f}, turnover "
            f"{best['turnover']:.3f}), chosen from {len(self.table)} cadences"
        )


def cadence_backtest(
    fit_at: Callable[[pd.Timestamp], pd.DataFrame],
    dates: object,
    forward: pd.DataFrame,
    costs: CostModel,
    cadences: Sequence[int] = (21, 63, 126),
    band: float | None = None,
    participation: float = 0.0,
) -> RefitChoice:
    """Compare refit cadences on net-of-cost P&L.

    Parameters
    ----------
    fit_at:
        Called as ``fit_at(date)`` and expected to return that date's book. It
        must fit on data up to ``date``; the schedule only decides when it is
        asked.
    dates:
        Every date the book is held on, in order.
    forward:
        Forward returns aligned at the decision date.
    costs:
        Cost model applied to each candidate's actual trading.
    cadences:
        Candidate cadences, tried in order. Ties go to the earlier candidate.
    band:
        No-trade band applied to every candidate's held book.
    participation:
        Participation assumed by the impact term.

    Returns
    -------
    RefitChoice
        The winner and the full table.

    Raises
    ------
    ValueError
        If no candidate is supplied or a candidate cannot be scheduled.
    """
    candidates = [int(value) for value in cadences]
    if not candidates:
        raise ValueError("at least one refit cadence is required")
    calendar = pd.DatetimeIndex(pd.to_datetime(list(dates)))  # type: ignore[arg-type]

    rows: list[dict[str, float]] = []
    for cadence in candidates:
        schedule = refit_schedule(calendar, cadence)
        books = [fit_at(date) for date in schedule]
        weights = pd.concat(books).reindex(calendar).ffill().fillna(0.0)
        result: BacktestResult = backtest(
            weights,
            forward,
            costs,
            band=band,
            participation=participation,
        )
        rows.append(
            {
                "cadence": float(cadence),
                "refits": float(len(schedule)),
                "gross_bps": result.gross_bps,
                "cost_bps": result.cost_bps,
                "net_bps": result.net_bps,
                "turnover": result.turnover,
                "net_sharpe": result.net_sharpe,
            }
        )
    table = pd.DataFrame(rows)
    best = table.loc[int(table["net_bps"].idxmax())]
    return RefitChoice(
        cadence=int(best["cadence"]),
        net_bps=float(best["net_bps"]),
        table=table,
    )

