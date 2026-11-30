"""Targets: what a signal predicts, and which sizings may use it.

A target is not just a column of future returns. It is a contract: which
quantity is predicted, over which holding window, and which position mappers
are allowed to consume it. A direction-only target (binary, ordinal) carries no
magnitude, so a mapper that sizes positions by the target's magnitude is
rejected *before* a backtest can turn a meaningless quantity into a Sharpe
ratio. That rejection is the point of declaring compatibility at all.

Every built target carries its own ``label_start``/``label_end`` so the
validation stage can purge training rows whose label window reaches into a test
fold without re-deriving the arithmetic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import norm

from alpharig.labels.overlap import (
    LabelDiagnostics,
    label_windows,
    uniqueness_weights,
)

#: Supported target constructions.
TARGET_KINDS = (
    "raw",
    "excess",
    "residual",
    "vol_scaled",
    "rank",
    "binary_median",
    "ordinal_quintile",
)

#: Targets that carry a usable magnitude.
MAGNITUDE_KINDS = frozenset({"raw", "excess", "residual", "vol_scaled"})

#: Targets that carry direction only.
DIRECTION_KINDS = frozenset({"rank", "binary_median", "ordinal_quintile"})

#: Position mappers a target may be paired with (Stage 7 implements them).
POSITION_MAPPERS = ("zscore", "vol_scaled", "sign", "rank")

MAGNITUDE_MAPPERS = frozenset({"zscore", "vol_scaled"})
DIRECTION_MAPPERS = frozenset({"sign", "rank"})

#: Rank target outputs.
RANK_OUTPUTS = ("ordinal", "uniform", "gaussian")


class TargetCompatibilityError(ValueError):
    """Raised when a position mapper cannot consume a target's construction."""


@dataclass(frozen=True)
class TargetSpec:
    """Declaration of one target.

    Parameters
    ----------
    name:
        Stable name, e.g. ``"rank_5d"``.
    kind:
        One of :data:`TARGET_KINDS`.
    horizon:
        Holding window in trading periods. Must be >= 1.
    output:
        Rank encoding: ``"ordinal"`` (integer rank, 1 = best), ``"uniform"``
        (percentile in (0, 1], 1 = best) or ``"gaussian"`` (normal scores,
        positive = better). Only used by ``kind="rank"``.
    n_buckets:
        Bucket count for ``kind="ordinal_quintile"``.
    winsorize:
        Cross-sectional quantile bounds for magnitude targets, or ``None``.
        Ignored for direction-only targets, where clipping would destroy the
        ordering the target exists to express.
    vol_half_life:
        Half-life of the EWMA volatility used by ``kind="vol_scaled"``.
    vol_floor:
        Lower bound on that volatility, so a quiet name cannot explode.
    description:
        One sentence a reader can act on.

    Raises
    ------
    ValueError
        If any field is outside its declared domain.
    """

    name: str
    kind: str
    horizon: int = 1
    output: str = "uniform"
    n_buckets: int = 5
    winsorize: tuple[float, float] | None = (0.01, 0.99)
    vol_half_life: float = 20.0
    vol_floor: float = 0.02
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or self.name.strip() != self.name:
            raise ValueError("target name must be non-empty and unpadded")
        if self.kind not in TARGET_KINDS:
            raise ValueError(
                f"unknown target kind {self.kind!r}; expected one of {list(TARGET_KINDS)}"
            )
        if int(self.horizon) < 1:
            raise ValueError("horizon must be at least one period")
        if self.output not in RANK_OUTPUTS:
            raise ValueError(f"rank output must be one of {list(RANK_OUTPUTS)}")
        if int(self.n_buckets) < 2:
            raise ValueError("n_buckets must be at least 2")
        if self.winsorize is not None:
            low, high = self.winsorize
            if not 0.0 <= low < high <= 1.0:
                raise ValueError("winsorize bounds need 0 <= low < high <= 1")
        if self.vol_half_life <= 0:
            raise ValueError("vol_half_life must be positive")
        if self.vol_floor <= 0:
            raise ValueError("vol_floor must be positive")

    @property
    def compatible_mappers(self) -> tuple[str, ...]:
        """Position mappers this target may be paired with.

        Magnitude targets accept every mapper (a direction mapper simply
        discards magnitude). Direction-only targets accept only direction
        mappers: there is no magnitude to size with.
        """
        if self.kind in DIRECTION_KINDS:
            return tuple(sorted(DIRECTION_MAPPERS))
        return tuple(sorted(POSITION_MAPPERS))

    def accepts(self, mapper: str) -> bool:
        """Whether ``mapper`` may consume this target."""
        return str(mapper) in self.compatible_mappers

    def check_mapper(self, mapper: str) -> str:
        """Return ``mapper`` if it is compatible, otherwise raise.

        Raises
        ------
        ValueError
            If ``mapper`` is not a known position mapper at all.
        TargetCompatibilityError
            If ``mapper`` needs a magnitude this target does not carry.
        """
        name = str(mapper)
        if name not in POSITION_MAPPERS:
            raise ValueError(
                f"unknown position mapper {name!r}; expected one of "
                f"{list(POSITION_MAPPERS)}"
            )
        if name not in self.compatible_mappers:
            raise TargetCompatibilityError(
                f"target {self.name!r} is {self.kind!r} and carries direction "
                f"only; position mapper {name!r} sizes by target magnitude. "
                f"Compatible mappers: {list(self.compatible_mappers)}. Pick a "
                "direction mapper or a magnitude target."
            )
        return name

    @property
    def key(self) -> str:
        """``name@<kind>/<horizon>`` identifier."""
        return f"{self.name}@{self.kind}/{self.horizon}"


@dataclass(frozen=True)
class LabelSet:
    """Built labels with their windows and declaration.

    Attributes
    ----------
    values:
        Dates-by-tickers target panel.
    windows:
        Frame indexed by date with ``label_start`` and ``label_end``.
    spec:
        The declaration that produced the labels.
    """

    values: pd.DataFrame
    windows: pd.DataFrame
    spec: TargetSpec

    @property
    def horizon(self) -> int:
        """Holding window in periods."""
        return int(self.spec.horizon)

    @property
    def n_observations(self) -> int:
        """Number of non-missing labelled rows."""
        return int(self.values.notna().to_numpy().sum())

    @property
    def n_eff(self) -> float:
        """Overlap-corrected sample size, ``n / horizon``."""
        return LabelDiagnostics.from_counts(self.n_observations, self.horizon).n_eff

    def diagnostics(self) -> LabelDiagnostics:
        """Overlap accounting, including mean label uniqueness."""
        base = LabelDiagnostics.from_counts(self.n_observations, self.horizon)
        weights = uniqueness_weights(self.windows)
        return replace(base, mean_uniqueness=float(weights.mean()))

    def to_long(self) -> pd.DataFrame:
        """Stack to ``date, ticker, value, label_start, label_end``."""
        long = (
            self.values.rename_axis("date")
            .reset_index()
            .melt(id_vars="date", var_name="ticker", value_name="value")
            .dropna(subset=["value"])
        )
        windows = self.windows.reset_index()
        return long.merge(windows, on="date", how="left").loc[
            :, ["date", "ticker", "value", "label_start", "label_end"]
        ]


# ----------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------
def forward_returns(returns: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Compounded return from ``t+1`` through ``t+horizon``, aligned at ``t``.

    Parameters
    ----------
    returns:
        Wide simple-return panel.
    horizon:
        Number of periods the label spans. Must be >= 1.

    Returns
    -------
    pd.DataFrame
        Forward returns with the final ``horizon`` rows missing.

    Raises
    ------
    ValueError
        If ``horizon`` is not positive.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one period")
    values = returns.astype(float)
    logs = np.log1p(values.where(values > -1.0))
    windowed = logs.rolling(int(horizon), min_periods=int(horizon)).sum()
    return np.expm1(windowed.shift(-int(horizon)))


def rank_target(labels: pd.DataFrame, output: str = "ordinal") -> pd.DataFrame:
    """Rank names within each date, best (highest label) first.

    Parameters
    ----------
    labels:
        Wide label panel.
    output:
        ``"ordinal"`` gives integer ranks with 1 for the highest label,
        ``"uniform"`` gives ``(count - rank + 1) / count`` in (0, 1], and
        ``"gaussian"`` maps the mid-rank probability through the normal
        quantile, so scores are symmetric about zero.

    Returns
    -------
    pd.DataFrame
        Ranked labels; NaN where the label is missing.

    Raises
    ------
    ValueError
        If ``output`` is not one of :data:`RANK_OUTPUTS`.
    """
    if output not in RANK_OUTPUTS:
        raise ValueError(f"rank output must be one of {list(RANK_OUTPUTS)}")
    values = labels.astype(float)
    ranks = values.rank(axis=1, ascending=False, method="average")
    if output == "ordinal":
        return ranks.where(values.notna())
    # Row counts as a column vector: pandas aligns a Series against columns
    # here, which would silently produce an all-missing frame.
    count = values.notna().sum(axis=1).to_numpy(dtype=float)[:, None]
    ranked = ranks.to_numpy(dtype=float)
    offset = 1.0 if output == "uniform" else 0.5
    probability = (count - ranked + offset) / count
    if output == "gaussian":
        probability = norm.ppf(probability)
    scores = pd.DataFrame(probability, index=values.index, columns=values.columns)
    return scores.where(values.notna())


def binary_median(labels: pd.DataFrame) -> pd.DataFrame:
    """One for labels strictly above the date's median, zero otherwise.

    Ties (including the median itself) score zero, so a constant shift of every
    name on a date cannot change the labels.
    """
    values = labels.astype(float)
    median = values.median(axis=1)
    return values.gt(median, axis=0).astype(float).where(values.notna())


def ordinal_target(labels: pd.DataFrame, n_buckets: int = 5) -> pd.DataFrame:
    """Bucket names into ``n_buckets`` ordered groups, 1 = best.

    Raises
    ------
    ValueError
        If ``n_buckets`` is less than two.
    """
    if int(n_buckets) < 2:
        raise ValueError("n_buckets must be at least 2")
    values = labels.astype(float)
    ranks = values.rank(axis=1, ascending=False, method="first")
    count = values.notna().sum(axis=1).astype(float)
    buckets = np.ceil(ranks.mul(int(n_buckets)).div(count, axis=0)).clip(
        1, int(n_buckets)
    )
    return buckets.where(values.notna())


def excess_returns(forward: pd.DataFrame) -> pd.DataFrame:
    """Forward return minus the equal-weighted cross-sectional mean."""
    values = forward.astype(float)
    return values.sub(values.mean(axis=1), axis=0)


def scaled_volatility(
    returns: pd.DataFrame,
    half_life: float = 20.0,
    floor: float = 0.02,
) -> pd.DataFrame:
    """Causal EWMA volatility through ``t``, floored.

    Row ``t`` uses returns up to and including ``t`` only, which is what makes
    a volatility-scaled target legitimate: the scale is known when the position
    would be taken.

    Raises
    ------
    ValueError
        If ``half_life`` or ``floor`` is not positive.
    """
    if half_life <= 0 or floor <= 0:
        raise ValueError("half_life and floor must be positive")
    alpha = 1.0 - 0.5 ** (1.0 / float(half_life))
    volatility = returns.astype(float).ewm(alpha=alpha, adjust=False, min_periods=5).std()
    return volatility.clip(lower=float(floor))


def vol_scaled_target(
    forward: pd.DataFrame,
    returns: pd.DataFrame,
    half_life: float = 20.0,
    floor: float = 0.02,
) -> pd.DataFrame:
    """Forward return divided by the lagged, floored EWMA volatility."""
    scale = scaled_volatility(returns, half_life=half_life, floor=floor)
    return forward.astype(float).div(scale.reindex_like(forward))


def residual_target(
    labels: pd.DataFrame,
    exposures: Mapping[str, pd.DataFrame],
    min_names: int = 5,
) -> pd.DataFrame:
    """Residual of each date's cross-sectional regression on exposures.

    One regression per date, with an intercept, of the label on the declared
    point-in-time exposures (market, sector, size, value, ...). Dates with too
    few complete observations are left missing rather than fitted on a handful
    of names.

    Parameters
    ----------
    labels:
        Wide label panel.
    exposures:
        Mapping from exposure name to a wide frame aligned with ``labels``.
    min_names:
        Minimum complete names for a date to be fitted.

    Returns
    -------
    pd.DataFrame
        Residual labels.

    Raises
    ------
    ValueError
        If no exposure is supplied.
    """
    if not exposures:
        raise ValueError("residual targets need at least one exposure")
    values = labels.astype(float)
    columns = values.columns
    index = values.index
    blocks = {
        name: frame.astype(float).reindex(index=index, columns=columns)
        for name, frame in exposures.items()
    }
    names = list(blocks)
    out = pd.DataFrame(np.nan, index=index, columns=columns)
    needed = max(int(min_names), len(names) + 2)
    for date in index:
        y = values.loc[date]
        design = pd.concat([blocks[name].loc[date] for name in names], axis=1)
        design.columns = names
        mask = y.notna() & design.notna().all(axis=1)
        if int(mask.sum()) < needed:
            continue
        x = design[mask].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(x)), x])
        response = y[mask].to_numpy(dtype=float)
        beta = np.linalg.lstsq(x, response, rcond=None)[0]
        out.loc[date, mask[mask].index] = response - x @ beta
    return out


# ----------------------------------------------------------------------
# robustness helpers
# ----------------------------------------------------------------------
def winsorise_cross_section(
    frame: pd.DataFrame,
    lower: float = 0.01,
    upper: float = 0.99,
) -> pd.DataFrame:
    """Clip each date's values to within-date quantiles.

    Estimated per date, so no later date can influence an earlier bound.

    Raises
    ------
    ValueError
        If the bounds are not ordered inside ``[0, 1]``.
    """
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("need 0 <= lower < upper <= 1")
    values = frame.astype(float)
    low = values.quantile(lower, axis=1)
    high = values.quantile(upper, axis=1)
    return values.clip(lower=low, upper=high, axis=0)


def squared_share(values: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Each observation's share of the total squared variation.

    A single +8 next to +1, -2, +3, -6 carries 64/114 = 56% of the squared
    variation, which is why a raw target is winsorised or fitted with a Huber
    loss: least squares would spend most of its attention on that one point.
    """
    if isinstance(values, pd.DataFrame):
        squares = values.astype(float).pow(2)
        total = squares.sum(axis=1)
        return squares.div(total.where(total > 0), axis=0)
    series = values.astype(float)
    total = float(series.pow(2).sum())
    if total <= 0.0:
        return series * np.nan
    return series.pow(2) / total


def huber_weights(
    residual: pd.DataFrame,
    delta: float = 1.345,
) -> pd.DataFrame:
    """Huber weights that shrink the influence of large residuals.

    Weights are 1 inside ``delta`` scaled median absolute deviations of the
    date's residual cross-section and ``threshold / |residual|`` outside it, so
    a single wild label cannot dominate a fit.

    Raises
    ------
    ValueError
        If ``delta`` is not positive.
    """
    if delta <= 0:
        raise ValueError("delta must be positive")
    values = residual.astype(float)
    scale = (values.abs().median(axis=1) * 1.4826).replace(0.0, np.nan)
    threshold = scale.mul(float(delta)).to_numpy(dtype=float)[:, None]
    magnitude = values.abs().to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.minimum(threshold / magnitude, 1.0)
    return pd.DataFrame(weights, index=values.index, columns=values.columns).where(
        values.notna()
    )


# ----------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------
def build_target(
    spec: TargetSpec,
    returns: pd.DataFrame,
    exposures: Mapping[str, pd.DataFrame] | None = None,
) -> LabelSet:
    """Build the labels a :class:`TargetSpec` declares.

    Parameters
    ----------
    spec:
        Target declaration.
    returns:
        Wide simple-return panel driving the forward label.
    exposures:
        Required for ``kind="residual"``; ignored otherwise.

    Returns
    -------
    LabelSet
        Labels, their ``label_start``/``label_end`` windows and the spec.

    Raises
    ------
    ValueError
        If a residual target is requested without exposures.
    """
    panel = returns.astype(float).sort_index()
    forward = forward_returns(panel, spec.horizon)

    if spec.kind == "raw":
        values = forward
    elif spec.kind == "excess":
        values = excess_returns(forward)
    elif spec.kind == "residual":
        if exposures is None:
            raise ValueError("residual targets need point-in-time exposures")
        values = residual_target(forward, exposures)
    elif spec.kind == "vol_scaled":
        values = vol_scaled_target(
            forward, panel, half_life=spec.vol_half_life, floor=spec.vol_floor
        )
    elif spec.kind == "rank":
        values = rank_target(forward, spec.output)
    elif spec.kind == "binary_median":
        values = binary_median(forward)
    else:
        values = ordinal_target(forward, spec.n_buckets)

    if spec.winsorize is not None and spec.kind in MAGNITUDE_KINDS:
        values = winsorise_cross_section(values, *spec.winsorize)

    return LabelSet(
        values=values,
        windows=label_windows(panel.index, spec.horizon),
        spec=spec,
    )


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------
class TargetRegistry:
    """Named target declarations.

    A result records the spec it was scored against, so a label change is a new
    name rather than a silent edit.
    """

    def __init__(self) -> None:
        self._specs: dict[str, TargetSpec] = {}

    def declare(self, spec: TargetSpec) -> TargetSpec:
        """Register ``spec``, replacing any declaration with the same name."""
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> TargetSpec:
        """Return the declaration called ``name``.

        Raises
        ------
        KeyError
            If no such target is declared.
        """
        try:
            return self._specs[name]
        except KeyError as exc:
            raise KeyError(
                f"unknown target {name!r}; declared: {sorted(self._specs)}"
            ) from exc

    def names(self) -> tuple[str, ...]:
        """Declared target names, sorted."""
        return tuple(sorted(self._specs))

    def __len__(self) -> int:
        return len(self._specs)

    def describe(self) -> pd.DataFrame:
        """One row per declared target."""
        return pd.DataFrame(
            [
                {
                    "target": spec.name,
                    "kind": spec.kind,
                    "horizon": spec.horizon,
                    "compatible_mappers": ", ".join(spec.compatible_mappers),
                    "description": spec.description,
                }
                for spec in sorted(self._specs.values(), key=lambda s: s.name)
            ]
        )


#: Process-wide target catalogue.
TARGETS = TargetRegistry()

for _spec in (
    TargetSpec("raw_1d", "raw", 1, description="Next-period total return."),
    TargetSpec("raw_5d", "raw", 5, description="Five-period compounded return."),
    TargetSpec("excess_5d", "excess", 5, description="Five-period return net of the cross-section."),
    TargetSpec("vol_scaled_5d", "vol_scaled", 5, description="Five-period return per unit of lagged volatility."),
    TargetSpec("rank_5d", "rank", 5, description="Five-period return percentile, 1 = best."),
    TargetSpec("binary_5d", "binary_median", 5, description="One when the five-period return beats the median."),
    TargetSpec("quintile_5d", "ordinal_quintile", 5, description="Five-period return quintile, 1 = best."),
):
    TARGETS.declare(_spec)
