"""Models, the promotion gate, the trial ledger and the locked holdout.

The rule this stage encodes: a flexible model is a candidate, never a default.
It is fitted on the same rows, scored on the same purged folds, deflated by the
number of things that were tried, and promoted only when it beats the linear
baseline by more than the noise in the difference.
"""

from __future__ import annotations

from alpharig.models.design import fold_rows, stack_panels, to_wide
from alpharig.models.estimators import FoldSafeModel, GbmModel, RidgeBaseline
from alpharig.models.gate import PromotionDecision, promotion_gate
from alpharig.models.holdout import (
    HoldoutAlreadyOpened,
    HoldoutError,
    HoldoutLocked,
    LockedHoldout,
)
from alpharig.models.ledger import (
    BudgetExhausted,
    LedgerIntegrityError,
    TrialLedger,
    config_hash,
    deflated_score,
    family_wise_false_positive,
    multiplicity_band,
)
from alpharig.models.metrics import FoldScore, ModelScore, long_short_weights, score_predictions

__all__ = [
    "BudgetExhausted",
    "FoldSafeModel",
    "FoldScore",
    "GbmModel",
    "HoldoutAlreadyOpened",
    "HoldoutError",
    "HoldoutLocked",
    "LedgerIntegrityError",
    "LockedHoldout",
    "ModelScore",
    "PromotionDecision",
    "RidgeBaseline",
    "TrialLedger",
    "config_hash",
    "deflated_score",
    "family_wise_false_positive",
    "fold_rows",
    "long_short_weights",
    "multiplicity_band",
    "promotion_gate",
    "score_predictions",
    "stack_panels",
    "to_wide",
]
