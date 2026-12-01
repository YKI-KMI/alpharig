"""Declared score-to-position mappers.

A mapper is a contract between a model's output and a position: whether only
the order is used or the magnitude sizes the bet, how far the largest score may
reach, and how a name's volatility scales its allocation. Every one of those
choices changes the P&L, so the mapper is declared before the backtest and
frozen afterwards — a mapper picked after seeing the returns is a fitted
parameter with no fold and no line in the trial ledger.

The four kinds are exactly the ones a target may be paired with
(:data:`alpharig.labels.targets.POSITION_MAPPERS`), and
:meth:`ScoreMapper.check_target` delegates the compatibility decision to the
target itself: a direction-only target cannot feed a magnitude mapper, and that
is refused before a backtest can turn a meaningless magnitude into a Sharpe
ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpharig.labels.targets import POSITION_MAPPERS, TargetSpec


@dataclass(frozen=True)
class ScoreMapper:
    """A score panel mapped to gross-normalised weights.

    Parameters
    ----------
    kind:
        One of ``"zscore"``, ``"rank"``, ``"sign"``, ``"vol_scaled"``.
        ``"zscore"`` uses the score as given, on the assumption that the model
        already emits a standardised prediction; use
        :func:`alpharig.selection.cross_sectional_score` first when it does
        not, because standardising *here* would silently undo the declared
        clip.
    clip:
        Symmetric bound on the mapped score (``c`` in the capped-z mapper), or
        ``None``. Clipping compresses the tail while leaving the middle of the
        cross-section untouched.
    target_vol:
        Annualised return volatility per unit of score, as a fraction of
        capital. Used by the ``vol_scaled`` kind and by
        :func:`vol_scaled_position`.
    gross:
        Gross exposure of the resulting book, ``sum(|w|)``.
    min_names:
        Names required on a date for that date to be traded at all. Dates
        below it are returned flat.

    Raises
    ------
    ValueError
        If ``kind`` is not a position mapper, ``clip`` or ``target_vol`` is not
        positive, ``gross`` is not positive, or ``min_names`` is below two.
    """

    kind: str = "zscore"
    clip: float | None = None
    target_vol: float = 0.02
    gross: float = 1.0
    min_names: int = 5

    def __post_init__(self) -> None:
        if self.kind not in POSITION_MAPPERS:
            raise ValueError(
                f"unknown mapper {self.kind!r}; expected one of "
                f"{list(POSITION_MAPPERS)}"
            )
        if self.clip is not None and float(self.clip) <= 0.0:
            raise ValueError("clip must be positive when it is set")
        if float(self.target_vol) <= 0.0:
            raise ValueError("target_vol must be positive")
        if float(self.gross) <= 0.0:
            raise ValueError("gross must be positive")
        if int(self.min_names) < 2:
            raise ValueError("min_names must be at least 2")

    # ------------------------------------------------------------------
    # compatibility
    # ------------------------------------------------------------------
    def check_target(self, target: TargetSpec) -> str:
        """Refuse a target this mapper cannot consume.

        Parameters
        ----------
        target:
            The declaration the model was fitted against.

        Returns
        -------
        str
            The mapper's kind, when the target accepts it.

        Raises
        ------
        TargetCompatibilityError
            If the target carries no magnitude for a magnitude mapper.
        ValueError
            If the kind is not a position mapper.
        """
        return target.check_mapper(self.kind)

    # ------------------------------------------------------------------
    # mapping
    # ------------------------------------------------------------------
    def apply(
        self,
        scores: pd.DataFrame,
        volatility: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Map a score panel to weights.

        Parameters
        ----------
        scores:
            Dates x names model output. A missing score leaves the name flat.
        volatility:
            Dates x names volatility panel, required by ``kind="vol_scaled"``.

        Returns
        -------
        pd.DataFrame
            Dates x names weights with ``sum(|w|) == gross`` on every traded
            date, and zeros on dates with fewer than ``min_names`` scores.

        Raises
        ------
        ValueError
            If the ``vol_scaled`` kind is used without a volatility panel.
        """
        values = scores.astype(float)
        mapped = self._map(values, volatility)
        traded = mapped.abs().sum(axis=1)
        scaled = mapped.div(traded.replace(0.0, np.nan), axis=0) * float(self.gross)
        breadth = mapped.notna().sum(axis=1)
        return scaled.where(breadth >= int(self.min_names), 0.0).fillna(0.0)

    def _clipped(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply the declared clip, if any."""
        if self.clip is None:
            return values
        limit = float(self.clip)
        return values.clip(lower=-limit, upper=limit)

    def _map(
        self,
        values: pd.DataFrame,
        volatility: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """The kind's raw mapping, before gross normalisation."""
        if self.kind == "zscore":
            mapped = self._clipped(values)
        elif self.kind == "sign":
            mapped = np.sign(values)
        elif self.kind == "rank":
            mapped = self._ranked(values)
        else:
            if volatility is None:
                raise ValueError("the vol_scaled mapper needs a volatility panel")
            scale = volatility.astype(float).reindex(
                index=values.index, columns=values.columns
            )
            mapped = self._clipped(values.div(scale.replace(0.0, np.nan)))
        return mapped.where(values.notna())

    @staticmethod
    def _ranked(values: pd.DataFrame) -> pd.DataFrame:
        """Uniform ranks in ``[-1, 1]``, high score high rank."""
        ranks = values.rank(axis=1, method="average")
        count = values.notna().sum(axis=1).to_numpy(dtype=float)[:, None]
        uniform = 2.0 * (ranks.to_numpy(dtype=float) - 1.0) / np.maximum(count - 1.0, 1.0)
        uniform -= 1.0
        return pd.DataFrame(uniform, index=values.index, columns=values.columns).where(
            values.notna()
        )

    def describe(self) -> str:
        """One line naming the declaration, for a report header."""
        clip = "uncapped" if self.clip is None else f"clip {float(self.clip):.2f}"
        return (
            f"mapper {self.kind} ({clip}), gross {float(self.gross):.2f}, "
            f"target vol {float(self.target_vol):.1%} per unit of score, "
            f"min names {int(self.min_names)}"
        )


def vol_scaled_position(
    score: float,
    capital: float,
    vol: float,
    target_vol: float = 0.02,
    clip: float | None = None,
) -> float:
    """Notional that spends a volatility budget proportional to the score.

    ``capital * score * target_vol / vol``: with a 2% budget per unit of score,
    a score of 1.5 on a 30% volatility name takes 10% of a 1 crore book, and
    that position contributes ``0.10 * 0.30 = 3%`` of annual volatility.

    Parameters
    ----------
    score:
        Model score for the name.
    capital:
        Book value the volatility budget is measured against.
    vol:
        The name's annualised volatility, estimated from data up to the
        position date.
    target_vol:
        Annualised volatility per unit of score, as a fraction of ``capital``.
    clip:
        Optional symmetric bound applied to ``score`` before sizing.

    Returns
    -------
    float
        Position notional in the same units as ``capital``; signed like the
        score.

    Raises
    ------
    ValueError
        If ``capital``, ``vol`` or ``target_vol`` is not positive.
    """
    if float(capital) <= 0.0:
        raise ValueError("capital must be positive")
    if float(vol) <= 0.0:
        raise ValueError("vol must be positive")
    if float(target_vol) <= 0.0:
        raise ValueError("target_vol must be positive")
    value = float(score)
    if clip is not None:
        value = float(np.clip(value, -float(clip), float(clip)))
    return float(capital) * value * float(target_vol) / float(vol)
