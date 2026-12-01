"""Long-form design matrices for pooled cross-sectional models.

A model consumes *rows*, not panels: one row per ``(date, name)`` carrying the
feature columns and one target value. Building that frame in one place keeps
the fitted unit explicit, and because every row carries its own date the fold
guard can reject a design that reaches into the test block instead of having to
trust whoever sliced the panel.

Panels are stacked date-major, so :func:`to_wide` restores a prediction panel by
simply unstacking the name level.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd

from alpharig.features.fold import FoldGuard


def stack_panels(features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack wide feature panels into one long ``(date, name)`` frame.

    Parameters
    ----------
    features:
        Feature name -> wide panel (dates x names). Every panel must share the
        same date index and the same name columns.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(date, name)``, one column per feature in the declared
        order. Rows are date-major: the columns of one date are contiguous.

    Raises
    ------
    ValueError
        If no feature is supplied, or a panel's index or columns differ from the
        first panel's.
    """
    if not features:
        raise ValueError("a design needs at least one feature")
    names = list(features)
    reference = features[names[0]]
    index = pd.DatetimeIndex(pd.to_datetime(reference.index)).sort_values()
    columns = pd.Index(reference.columns)
    if len(index) == 0 or len(columns) == 0:
        raise ValueError("a design needs at least one date and one name")

    data: dict[str, np.ndarray] = {}
    for name in names:
        panel = features[name]
        panel_index = pd.DatetimeIndex(pd.to_datetime(panel.index))
        if not panel_index.equals(index) or not pd.Index(panel.columns).equals(columns):
            raise ValueError(
                f"feature {name!r} is not aligned with {names[0]!r}; every panel "
                "must share one date index and one set of name columns"
            )
        # Date-major ravel matches MultiIndex.from_product's ordering.
        data[name] = panel.to_numpy(dtype=float).ravel()

    frame_index = pd.MultiIndex.from_product(
        [index, columns], names=["date", "name"]
    )
    return pd.DataFrame(data, index=frame_index)


def fold_rows(
    frame: pd.DataFrame,
    guard: FoldGuard,
    side: Literal["train", "test"] = "train",
) -> pd.DataFrame:
    """Rows of a design that belong to one side of a fold.

    Parameters
    ----------
    frame:
        Long design frame indexed by ``(date, name)``.
    guard:
        The fold to slice against.
    side:
        ``"train"`` or ``"test"``.

    Returns
    -------
    pd.DataFrame
        The rows dated inside that side of the fold, in original order.

    Raises
    ------
    ValueError
        If ``side`` is unknown, the frame is not ``(date, name)`` indexed, or
        the fold's side contributes no rows.
    """
    if side not in {"train", "test"}:
        raise ValueError("side must be 'train' or 'test'")
    if not isinstance(frame.index, pd.MultiIndex):
        raise ValueError("a design frame must be indexed by (date, name)")
    dates = pd.DatetimeIndex(frame.index.get_level_values(0))
    wanted = guard.train_dates if side == "train" else guard.test_dates
    rows = frame.loc[dates.isin(wanted)]
    if rows.empty:
        raise ValueError(
            f"the design has no {side} rows for fold {guard.fold_id}; check that "
            "it was built on the fold's calendar"
        )
    return rows


def to_wide(predictions: pd.Series) -> pd.DataFrame:
    """Pivot a long ``(date, name)`` prediction series back into a panel.

    Parameters
    ----------
    predictions:
        Series indexed by ``(date, name)``.

    Returns
    -------
    pd.DataFrame
        Dates x names, sorted by date.

    Raises
    ------
    ValueError
        If the series is not indexed by ``(date, name)``.
    """
    if not isinstance(predictions.index, pd.MultiIndex):
        raise ValueError("predictions must be indexed by (date, name)")
    return predictions.unstack(level=-1).sort_index()
