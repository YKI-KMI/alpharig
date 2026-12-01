"""Combining signals and labelling regimes.

Two jobs that belong together because they fail the same way. A blend fails by
counting one idea twice; a regime fails by labelling the past with the future.
Both are easy to do, both make a report look better, and both are checked here
rather than trusted.
"""

from __future__ import annotations

from alpharig.selection.blend import (
    cross_sectional_score,
    effective_signals,
    equal_weight_blend,
    expected_blend_ic,
    family_blend,
    family_weights,
)
from alpharig.selection.hmm import TwoStateHmm
from alpharig.selection.orthogonalise import (
    sequential_orthogonalise,
    symmetric_orthogonalise,
)
from alpharig.selection.regimes import (
    RegimeSummary,
    SwitchingDecision,
    hysteresis,
    kmeans_regime,
    summarise_regime,
    switching_decision,
    threshold_regime,
)

__all__ = [
    "RegimeSummary",
    "SwitchingDecision",
    "TwoStateHmm",
    "cross_sectional_score",
    "effective_signals",
    "equal_weight_blend",
    "expected_blend_ic",
    "family_blend",
    "family_weights",
    "hysteresis",
    "kmeans_regime",
    "sequential_orthogonalise",
    "summarise_regime",
    "switching_decision",
    "symmetric_orthogonalise",
    "threshold_regime",
]
