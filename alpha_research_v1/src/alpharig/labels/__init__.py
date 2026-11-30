"""Labels and targets.

Importing this package exposes the default target catalogue, ``TARGETS``.
"""

from __future__ import annotations

from alpharig.labels.overlap import (
    LabelDiagnostics,
    concurrency,
    diagnose,
    label_windows,
    non_overlapping,
    uniqueness_weights,
)
from alpharig.labels.scan import (
    DEFAULT_HORIZONS,
    HorizonScan,
    cross_sectional_ic,
    mean_ic,
    scan_horizons,
)
from alpharig.labels.targets import (
    DIRECTION_KINDS,
    MAGNITUDE_KINDS,
    POSITION_MAPPERS,
    RANK_OUTPUTS,
    TARGET_KINDS,
    TARGETS,
    LabelSet,
    TargetCompatibilityError,
    TargetRegistry,
    TargetSpec,
    binary_median,
    build_target,
    excess_returns,
    forward_returns,
    huber_weights,
    ordinal_target,
    rank_target,
    residual_target,
    scaled_volatility,
    squared_share,
    vol_scaled_target,
    winsorise_cross_section,
)

__all__ = [
    "DEFAULT_HORIZONS",
    "DIRECTION_KINDS",
    "MAGNITUDE_KINDS",
    "POSITION_MAPPERS",
    "RANK_OUTPUTS",
    "TARGETS",
    "TARGET_KINDS",
    "HorizonScan",
    "LabelDiagnostics",
    "LabelSet",
    "TargetCompatibilityError",
    "TargetRegistry",
    "TargetSpec",
    "binary_median",
    "build_target",
    "concurrency",
    "cross_sectional_ic",
    "diagnose",
    "excess_returns",
    "forward_returns",
    "huber_weights",
    "label_windows",
    "mean_ic",
    "non_overlapping",
    "ordinal_target",
    "rank_target",
    "residual_target",
    "scaled_volatility",
    "scan_horizons",
    "squared_share",
    "uniqueness_weights",
    "vol_scaled_target",
    "winsorise_cross_section",
]
