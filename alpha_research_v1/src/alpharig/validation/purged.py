"""Purged, embargoed, date-grouped folds.

Three leaks happen between a training row and a test fold that no amount of
model regularisation can undo:

* **Label overlap.** A row at ``t`` is labelled with the return from ``t+1``
  through ``t+h``. If that window reaches into the test fold, the training row
  was scored on returns the test period also contains.
* **Embargo.** Rows immediately *after* the fold share market state with it.
  They are dropped for ``embargo`` periods whether or not their labels overlap.
* **Lookback.** A row after the fold whose feature window reaches back into the
  fold was computed from test-period data, even though its label is clean.

Only whole dates are ever split, so no date contributes rows to both sides.
Everything is computed on calendar positions: the arithmetic is a comparison of
index offsets, not a re-derivation of what a label means.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpharig.features.fold import FoldGuard


def _as_calendar(dates: object) -> pd.DatetimeIndex:
    """Normalised, sorted, duplicate-free date index.

    Raises
    ------
    ValueError
        If ``dates`` is empty or contains duplicates.
    """
    raw = pd.Index(pd.to_datetime(list(dates)))  # type: ignore[arg-type]
    index = pd.DatetimeIndex(raw)
    if len(index) == 0:
        raise ValueError("a calendar needs at least one date")
    if index.has_duplicates:
        raise ValueError("calendar dates must not contain duplicates")
    return index.sort_values()


def label_end_index(n_dates: int, horizon: int) -> np.ndarray:
    """Position of each row's last label date.

    A row at position ``p`` is labelled over ``p+1 .. p+horizon``, so its label
    ends at ``p + horizon``. Rows whose window runs past the panel carry ``-1``.

    Parameters
    ----------
    n_dates:
        Number of rows in the panel.
    horizon:
        Holding window in periods.

    Returns
    -------
    np.ndarray
        Integer array of length ``n_dates``.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one period")
    positions = np.arange(int(n_dates)) + int(horizon)
    positions[positions >= int(n_dates)] = -1
    return positions


@dataclass(frozen=True)
class PurgedFold:
    """One whole-date test block and the training dates that survive purging.

    Attributes
    ----------
    fold_id:
        Identifier used in reports and on fitted transformers.
    test_dates:
        Dates held out for scoring.
    train_dates:
        Dates the model may learn from.
    purged:
        Dates dropped because their label window reaches into the test block.
    embargoed:
        Dates dropped by the post-fold embargo buffer.
    lookback_blocked:
        Dates dropped because their feature window reaches back into the fold.
    horizon:
        Label horizon the purge was computed for, in periods.
    embargo:
        Embargo length, in periods.
    feature_lookback:
        Feature lookback the lookback purge was computed for, in periods.
    """

    fold_id: int
    test_dates: pd.DatetimeIndex
    train_dates: pd.DatetimeIndex
    purged: pd.DatetimeIndex
    embargoed: pd.DatetimeIndex
    lookback_blocked: pd.DatetimeIndex
    horizon: int
    embargo: int
    feature_lookback: int = 0

    @property
    def guard(self) -> FoldGuard:
        """The :class:`FoldGuard` this fold hands to transformers and models."""
        return FoldGuard(self.train_dates, self.test_dates, self.fold_id)

    @property
    def n_lost(self) -> int:
        """Trading dates this fold removes from training."""
        return len(self.purged) + len(self.embargoed) + len(self.lookback_blocked)

    def describe(self) -> str:
        """One-line human summary of the fold's arithmetic."""
        return (
            f"fold {self.fold_id}: test {self.test_dates[0].date()}.."
            f"{self.test_dates[-1].date()} ({len(self.test_dates)} dates), "
            f"train {len(self.train_dates)}; purged {len(self.purged)}, "
            f"embargoed {len(self.embargoed)}, lookback-blocked "
            f"{len(self.lookback_blocked)}"
        )


def purge_fold(
    dates: object,
    test_dates: object,
    horizon: int,
    embargo: int | None = None,
    feature_lookback: int = 0,
    fold_id: int = 0,
) -> PurgedFold:
    """Purge and embargo one contiguous test block.

    Parameters
    ----------
    dates:
        The trading calendar, in order.
    test_dates:
        A contiguous block of dates from ``dates``.
    horizon:
        Label horizon in periods.
    embargo:
        Periods after the test block excluded from training. Defaults to
        ``horizon``; zero means only the label purge applies.
    feature_lookback:
        Trailing periods a feature consumes. Training rows after the block
        whose window reaches back into it are dropped as well.
    fold_id:
        Identifier recorded on the fold.

    Returns
    -------
    PurgedFold
        Test, train, purged, embargoed and lookback-blocked dates.

    Raises
    ------
    ValueError
        If the horizon or lookback is negative, the embargo is negative, or
        ``test_dates`` is empty, duplicated, non-contiguous or not in ``dates``.
    """
    index = _as_calendar(dates)
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one period")
    embargo_length = int(horizon) if embargo is None else int(embargo)
    if embargo_length < 0:
        raise ValueError("embargo must be non-negative")
    if int(feature_lookback) < 0:
        raise ValueError("feature_lookback must be non-negative")

    test = pd.DatetimeIndex(pd.to_datetime(list(test_dates)))  # type: ignore[arg-type]
    if len(test) == 0:
        raise ValueError("a fold needs a non-empty test block")
    if test.has_duplicates:
        raise ValueError("test dates must not contain duplicates")
    positions = index.get_indexer(test.sort_values())
    if (positions < 0).any():
        raise ValueError("every test date must be a trading date of the calendar")
    start, end = int(positions[0]), int(positions[-1])
    if end - start + 1 != len(positions):
        raise ValueError("test dates must form one contiguous block")

    grid = np.arange(len(index))
    in_test = (grid >= start) & (grid <= end)
    # A pre-fold row is purged when its forward label reaches the block.
    purged = (grid < start) & (grid + int(horizon) >= start)
    # The embargo is a pure time buffer after the block.
    embargoed = (grid > end) & (grid <= end + embargo_length)
    # A post-embargo row is still blocked while its feature window touches the
    # block: the window covers [p - lookback + 1, p], so it reaches in whenever
    # p - lookback + 1 <= end.
    lookback_blocked = (grid > end + embargo_length) & (
        grid - int(feature_lookback) + 1 <= end
    )
    train = ~(in_test | purged | embargoed | lookback_blocked)

    return PurgedFold(
        fold_id=int(fold_id),
        test_dates=index[in_test],
        train_dates=index[train],
        purged=index[purged],
        embargoed=index[embargoed],
        lookback_blocked=index[lookback_blocked],
        horizon=int(horizon),
        embargo=embargo_length,
        feature_lookback=int(feature_lookback),
    )


class PurgedWalkForward:
    """Chronological, whole-date test blocks with purged training data.

    Folds are placed at the end of equal-length strides. The first fold starts
    one horizon into the calendar so that every fold pays the same purge cost;
    training may use dates on either side of the block, which is why the
    embargo and the lookback purge exist.

    Parameters
    ----------
    dates:
        The trading calendar.
    horizon:
        Label horizon in periods.
    embargo:
        Periods blocked after each block. Defaults to ``horizon``.
    feature_lookback:
        Trailing periods the features consume.
    n_folds:
        Number of test blocks.
    test_size:
        Dates per test block.

    Raises
    ------
    ValueError
        If any argument is out of range, the calendar is too short, or the
        last fold would not fit.
    """

    def __init__(
        self,
        dates: object,
        horizon: int,
        embargo: int | None = None,
        feature_lookback: int = 0,
        n_folds: int = 5,
        test_size: int = 1,
    ) -> None:
        self.dates = _as_calendar(dates)
        if int(horizon) < 1:
            raise ValueError("horizon must be at least one period")
        if int(n_folds) < 1:
            raise ValueError("n_folds must be at least one")
        if int(test_size) < 1:
            raise ValueError("test_size must be at least one")
        self.horizon = int(horizon)
        self.embargo = self.horizon if embargo is None else int(embargo)
        if self.embargo < 0:
            raise ValueError("embargo must be non-negative")
        self.feature_lookback = int(feature_lookback)
        if self.feature_lookback < 0:
            raise ValueError("feature_lookback must be non-negative")
        self.n_folds = int(n_folds)
        self.test_size = int(test_size)

        n_dates = len(self.dates)
        start = min(self.horizon, n_dates - 1)
        stride = (n_dates - start) // self.n_folds
        if stride < self.test_size:
            raise ValueError(
                f"{n_dates} dates cannot hold {self.n_folds} folds of "
                f"{self.test_size} test dates each"
            )
        last_end = start + (self.n_folds - 1) * stride + self.test_size
        if last_end > n_dates:
            raise ValueError(
                f"the last fold would end at position {last_end} of {n_dates}; "
                "use fewer folds, a shorter test block or a longer calendar"
            )
        self.stride = int(stride)
        self.start = int(start)
        self.folds: tuple[PurgedFold, ...] = tuple(
            purge_fold(
                self.dates,
                self.dates[
                    self.start + i * self.stride : self.start
                    + i * self.stride
                    + self.test_size
                ],
                horizon=self.horizon,
                embargo=self.embargo,
                feature_lookback=self.feature_lookback,
                fold_id=i,
            )
            for i in range(self.n_folds)
        )

    def __len__(self) -> int:
        return len(self.folds)

    def __iter__(self) -> Iterator[PurgedFold]:
        return iter(self.folds)

    def guards(self) -> tuple[FoldGuard, ...]:
        """One :class:`FoldGuard` per fold, in order."""
        return tuple(fold.guard for fold in self.folds)

    def summary(self) -> pd.DataFrame:
        """Per-fold counts, including the share of the calendar each fold loses."""
        rows = []
        n_dates = len(self.dates)
        for fold in self.folds:
            rows.append(
                {
                    "fold_id": fold.fold_id,
                    "test_start": fold.test_dates[0],
                    "test_end": fold.test_dates[-1],
                    "n_test": len(fold.test_dates),
                    "n_train": len(fold.train_dates),
                    "n_purged": len(fold.purged),
                    "n_embargoed": len(fold.embargoed),
                    "n_lookback_blocked": len(fold.lookback_blocked),
                    "n_lost": fold.n_lost,
                    "lost_share": fold.n_lost / n_dates,
                }
            )
        return pd.DataFrame(rows)


def lookback_window(
    dates: object, as_of: object, lookback: int
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last date a feature at ``as_of`` consumes.

    Parameters
    ----------
    dates:
        The trading calendar.
    as_of:
        Observation date.
    lookback:
        Trailing periods consumed.

    Returns
    -------
    tuple[pd.Timestamp, pd.Timestamp]
        Inclusive window, clipped at the start of the calendar.

    Raises
    ------
    ValueError
        If ``lookback`` is not positive or ``as_of`` is not a trading date.
    """
    if int(lookback) < 1:
        raise ValueError("lookback must be at least one period")
    index = _as_calendar(dates)
    position = int(index.get_indexer([pd.Timestamp(as_of)])[0])
    if position < 0:
        raise ValueError(f"{as_of} is not a trading date of the calendar")
    first = max(position - int(lookback) + 1, 0)
    return index[first], index[position]


def shared_days(
    calendar: object,
    left: tuple[object, object],
    right: tuple[object, object],
) -> int:
    """Trading dates two inclusive windows share.

    Parameters
    ----------
    calendar:
        The trading calendar.
    left, right:
        ``(first_date, last_date)`` windows.

    Returns
    -------
    int
        Number of trading dates inside both windows; zero when they are
        disjoint.
    """
    index = _as_calendar(calendar)
    left_start = int(index.searchsorted(pd.Timestamp(left[0]), side="left"))
    left_end = int(index.searchsorted(pd.Timestamp(left[1]), side="right"))
    right_start = int(index.searchsorted(pd.Timestamp(right[0]), side="left"))
    right_end = int(index.searchsorted(pd.Timestamp(right[1]), side="right"))
    start = max(left_start, right_start)
    end = min(left_end, right_end)
    return max(end - start, 0)
