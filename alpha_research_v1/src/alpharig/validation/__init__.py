"""Validation harness and leakage audit.

The harness decides which rows a model may learn from; the audit tries to
prove that a reported number is an artefact. Neither is optional: a result that
has not passed both is not a result.
"""

from __future__ import annotations

from alpharig.validation.audit import (
    STAGE_ORDER,
    Audit,
    AuditReport,
    Finding,
)
from alpharig.validation.diagnostics import (
    Significance,
    date_grouped_split,
    expected_max_ic,
    label_overlap,
    null_ic_se,
    random_row_split,
    row_vs_date_gap,
    shuffled_label_null,
    significance,
)
from alpharig.validation.purged import (
    PurgedFold,
    PurgedWalkForward,
    label_end_index,
    lookback_window,
    purge_fold,
    shared_days,
)

__all__ = [
    "STAGE_ORDER",
    "Audit",
    "AuditReport",
    "Finding",
    "PurgedFold",
    "PurgedWalkForward",
    "Significance",
    "date_grouped_split",
    "expected_max_ic",
    "label_end_index",
    "label_overlap",
    "lookback_window",
    "null_ic_se",
    "purge_fold",
    "random_row_split",
    "row_vs_date_gap",
    "shared_days",
    "shuffled_label_null",
    "significance",
]
