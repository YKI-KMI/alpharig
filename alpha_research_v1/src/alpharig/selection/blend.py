"""Blending signals without double-counting them.

Two signals that are 0.99 correlated are not two pieces of evidence. The
arithmetic that makes this concrete: ``n`` signals each with IC ``c`` and
pairwise correlation ``rho`` blend to

    IC_blend = c * sqrt(n / (1 + (n - 1) * rho))

so eight signals at ``c = 0.025`` and ``rho = 0.05`` are worth 5.93 independent
signals and an IC of 0.0609 — while at ``rho = 0.2`` the same eight are worth
3.33 and 0.0456. Nothing about the signals changed; only their redundancy did.

The blend itself is deliberately plain: cross-sectional scores averaged with
declared weights. The contribution here is the *declared* part — equal weight
inside a family, equal weight across families — so a family of three clones
cannot outvote two independent ideas by being written three times.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def effective_signals(n_signals: int, rho: float) -> float:
    """Independent signals a correlated block is worth.

    Parameters
    ----------
    n_signals:
        Number of signals in the block.
    rho:
        Average pairwise correlation between them, in ``[0, 1)``.

    Returns
    -------
    float
        ``n / (1 + (n - 1) * rho)``: the effective breadth.

    Raises
    ------
    ValueError
        If fewer than one signal is supplied or ``rho`` is outside ``[0, 1)``.
    """
    if int(n_signals) < 1:
        raise ValueError("n_signals must be positive")
    if not 0.0 <= float(rho) < 1.0:
        raise ValueError("rho must be in [0, 1)")
    return float(n_signals) / (1.0 + (float(n_signals) - 1.0) * float(rho))


def expected_blend_ic(ic: float, n_signals: int, rho: float) -> float:
    """Blended IC of ``n`` equally good, equally correlated signals.

    Parameters
    ----------
    ic:
        IC of each individual signal.
    n_signals:
        Number of signals.
    rho:
        Average pairwise correlation between them.

    Returns
    -------
    float
        ``ic * sqrt(effective_signals)``; the breadth gain is the square root
        of the independent count. One signal returns ``ic`` unchanged.

    Raises
    ------
    ValueError
        If the inputs are outside :func:`effective_signals`' domain.
    """
    return float(ic) * np.sqrt(effective_signals(n_signals, rho))


def cross_sectional_score(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-date (x - mean) / std across names.

    Stateless on purpose: a per-date standardisation has no parameters to fit,
    so it is not a transform that needs a fold. Dates with no dispersion are
    left missing rather than scored as zeros.

    Parameters
    ----------
    frame:
        Dates x names panel.

    Returns
    -------
    pd.DataFrame
        Standardised panel, aligned with the input.
    """
    values = frame.astype(float)
    centred = values.sub(values.mean(axis=1), axis=0)
    scale = values.std(axis=1, ddof=0).replace(0.0, np.nan)
    return centred.div(scale, axis=0)


def equal_weight_blend(
    signals: Mapping[str, pd.DataFrame],
    min_names: int = 5,
) -> pd.DataFrame:
    """Average cross-sectional scores with equal weights.

    Parameters
    ----------
    signals:
        Signal name -> dates x names panel.
    min_names:
        Names required on a date for that date to be scored.

    Returns
    -------
    pd.DataFrame
        Blended score panel.

    Raises
    ------
    ValueError
        If no signal is supplied or the panels are not aligned.
    """
    frames = _aligned(list(signals.values()), list(signals))
    scored = [cross_sectional_score(frame) for frame in frames]
    total = pd.concat(scored, axis=0, keys=list(signals))
    blend = total.groupby(level=1).mean()
    # A date needs enough names to be rankable at all; below that it is left
    # unscored rather than reported on a handful of names.
    breadth = blend.notna().sum(axis=1)
    return blend.where(breadth >= int(min_names), axis=0)


def family_weights(families: Mapping[str, str]) -> dict[str, float]:
    """Equal weight per family, regardless of how many members it has.

    Parameters
    ----------
    families:
        Signal name -> family name.

    Returns
    -------
    dict
        Family name -> weight, each ``1 / n_families``.

    Raises
    ------
    ValueError
        If no signal is supplied.
    """
    if not families:
        raise ValueError("at least one signal family is required")
    names = sorted(set(families.values()))
    return {name: 1.0 / len(names) for name in names}


def family_blend(
    signals: Mapping[str, pd.DataFrame],
    families: Mapping[str, str],
    min_names: int = 5,
) -> pd.DataFrame:
    """Average inside each family, then average the families equally.

    Three clones and two independent ideas become two family scores worth half
    the blend each, instead of five signals in which the cloned idea holds three
    fifths of the weight.

    Parameters
    ----------
    signals:
        Signal name -> dates x names panel.
    families:
        Signal name -> family name. Every signal needs one.
    min_names:
        Names required on a date for that date to be scored.

    Returns
    -------
    pd.DataFrame
        Blended score panel; a name missing from any family score is left
        unscored rather than silently reweighted.

    Raises
    ------
    ValueError
        If a signal has no declared family, or a family's members are missing
        from ``signals``.
    """
    missing = [name for name in signals if name not in families]
    if missing:
        raise ValueError(f"signals with no declared family: {missing}")

    weights = family_weights({name: families[name] for name in signals})
    members: dict[str, list[str]] = {family: [] for family in weights}
    for name in signals:
        members[families[name]].append(name)

    family_scores = {
        family: equal_weight_blend(
            {name: signals[name] for name in names}, min_names=min_names
        )
        for family, names in members.items()
    }
    # ``weights`` is non-empty (family_weights refuses an empty mapping), so this
    # generator is too; sum() starts at zero and pandas broadcasts it.
    return sum(
        (score * weights[family] for family, score in family_scores.items())
    )


def _aligned(frames: list[pd.DataFrame], names: list[str]) -> list[pd.DataFrame]:
    """Check that every panel shares one date index and one set of columns."""
    if not frames:
        raise ValueError("a blend needs at least one signal")
    first = frames[0]
    index = pd.DatetimeIndex(pd.to_datetime(first.index))
    columns = pd.Index(first.columns)
    for name, frame in zip(names, frames):
        if not pd.DatetimeIndex(pd.to_datetime(frame.index)).equals(index):
            raise ValueError(f"signal {name!r} does not share the blend's date index")
        if not pd.Index(frame.columns).equals(columns):
            raise ValueError(f"signal {name!r} does not share the blend's names")
    return frames
