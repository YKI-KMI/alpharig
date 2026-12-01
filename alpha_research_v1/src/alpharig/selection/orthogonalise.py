"""Removing what signals share before they are added together.

Adding correlated signals is not wrong because the arithmetic is wrong; it is
wrong because it says the same thing twice and calls it two opinions. Two
schemes, with different failure modes:

* **Sequential** (Gram-Schmidt): each signal is residualised against the ones
  before it. Order matters, and a family of clones collapses to its first
  member plus near-zero residuals — which is the point: the extra copies carry
  no information once the first is in.
* **Symmetric** (leave-one-out): each signal is residualised against *all* the
  others. No order, and the shared component is removed from every member,
  leaving each signal's idiosyncratic part.

Both are computed **per date**, across names. Orthogonalising across time would
mix dates and destroy exactly the cross-sectional information the blend is
built from.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _residual(target: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Least-squares residual of ``target`` on ``basis`` (intercept-free inside)."""
    if basis.shape[1] == 0:
        return target
    coefficients = np.linalg.lstsq(basis, target, rcond=None)[0]
    return target - basis @ coefficients


def sequential_orthogonalise(
    signals: Mapping[str, pd.DataFrame],
    min_names: int = 5,
) -> dict[str, pd.DataFrame]:
    """Residualise each signal against the ones declared before it.

    Parameters
    ----------
    signals:
        Signal name -> dates x names panel, in the order they are to be
        orthogonalised.
    min_names:
        Names required on a date to orthogonalise that date.

    Returns
    -------
    dict
        Signal name -> residual panel. The residuals are orthogonal across
        names on each date, so a later member's residual is what remains after
        the earlier members have been accounted for.

    Raises
    ------
    ValueError
        If no signal is supplied or fewer than two names are usable.
    """
    if not signals:
        raise ValueError("orthogonalisation needs at least one signal")
    names = list(signals)
    frames = [signals[name].astype(float) for name in names]
    index = pd.DatetimeIndex(pd.to_datetime(frames[0].index))
    columns = pd.Index(frames[0].columns)
    out = {name: pd.DataFrame(np.nan, index=index, columns=columns) for name in names}

    for date in index:
        stacked = np.column_stack(
            [
                frame.loc[date].reindex(columns).to_numpy(dtype=float)
                for frame in frames
            ]
        )
        keep = np.isfinite(stacked).all(axis=1)
        if int(keep.sum()) < max(int(min_names), 2):
            continue
        usable = stacked[keep]
        basis = np.empty((usable.shape[0], 0))
        for position, name in enumerate(names):
            residual = _residual(usable[:, position], basis)
            out[name].loc[date, columns[keep]] = residual
            basis = np.column_stack([basis, residual]) if basis.size else residual[:, None]
    return out


def symmetric_orthogonalise(
    signals: Mapping[str, pd.DataFrame],
    min_names: int = 5,
) -> dict[str, pd.DataFrame]:
    """Residualise each signal against all the others, order-free.

    Parameters
    ----------
    signals:
        Signal name -> dates x names panel.
    min_names:
        Names required on a date, and the number of names needed beyond the
        signal count for the leave-one-out regression to be determined.

    Returns
    -------
    dict
        Signal name -> residual panel.

    Raises
    ------
    ValueError
        If no signal is supplied or a date has too few names to fit the
        regressions.
    """
    if not signals:
        raise ValueError("orthogonalisation needs at least one signal")
    names = list(signals)
    frames = [signals[name].astype(float) for name in names]
    index = pd.DatetimeIndex(pd.to_datetime(frames[0].index))
    columns = pd.Index(frames[0].columns)
    out = {name: pd.DataFrame(np.nan, index=index, columns=columns) for name in names}
    needed = max(int(min_names), len(names) + 1)

    for date in index:
        stacked = np.column_stack(
            [
                frame.loc[date].reindex(columns).to_numpy(dtype=float)
                for frame in frames
            ]
        )
        keep = np.isfinite(stacked).all(axis=1)
        if int(keep.sum()) < needed:
            continue
        usable = stacked[keep]
        for position, name in enumerate(names):
            others = np.delete(usable, position, axis=1)
            out[name].loc[date, columns[keep]] = _residual(usable[:, position], others)
    return out
