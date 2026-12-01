"""The promotion gate: ML earns its place or the baseline stays.

A more flexible model will almost always produce a higher in-sample number. The
gate exists to make "almost always" irrelevant. A candidate is promoted only
when both of these hold:

* its mean IC exceeds the baseline's by more than one standard error of the
  *paired* difference, with that error computed on effective (non-overlapping)
  observations rather than on rows; and
* it wins a majority of contiguous sub-periods.

The pair of tests is deliberate. A gain carried by one lucky stretch fails the
second; a gain that is real but small fails the first. Either way the answer is
"keep the baseline", which is the answer most of the time and should be.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of one baseline-versus-candidate comparison.

    Attributes
    ----------
    promoted:
        True when the candidate cleared both tests.
    baseline, candidate:
        Model names, as they appear in the reason.
    delta_ic:
        Mean paired IC difference, candidate minus baseline.
    delta_se:
        Standard error of that difference on effective samples.
    z:
        Threshold the difference had to clear, in standard errors.
    subperiod_wins:
        Sub-periods the candidate won.
    subperiods:
        Sub-periods the comparison was split into.
    reason:
        The verdict as one sentence, including whether each test passed.
    """

    promoted: bool
    baseline: str
    candidate: str
    delta_ic: float
    delta_se: float
    z: float
    subperiod_wins: int
    subperiods: int
    reason: str

    def describe(self) -> str:
        """The verdict as one line."""
        return self.reason


def promotion_gate(
    baseline_ic: pd.Series,
    candidate_ic: pd.Series,
    horizon: int = 1,
    z: float = 1.0,
    n_subperiods: int = 4,
    baseline_name: str = "ridge",
    candidate_name: str = "gbm",
) -> PromotionDecision:
    """Decide whether a candidate beats the linear baseline.

    The difference is computed date by date and then deflated by the overlap in
    the labels: ``n_eff = n_dates / horizon``, so the standard error is
    ``std(delta) / sqrt(n_eff)``. Testing the paired difference rather than two
    separate means removes the market-wide variation both models share, which is
    the only reason a small IC edge can be measured at all.

    Parameters
    ----------
    baseline_ic:
        Per-date IC of the baseline on its out-of-sample dates.
    candidate_ic:
        Per-date IC of the candidate on the same dates.
    horizon:
        Label horizon in periods.
    z:
        Required difference in standard errors. One is the stage's declared
        bar, not a conventional 1.96: the gate is meant to promote a real
        improvement and let the audit and the ledger catch the rest.
    n_subperiods:
        Contiguous blocks the comparison is split into; the candidate must win
        more than half of them.
    baseline_name, candidate_name:
        Names used in the verdict sentence.

    Returns
    -------
    PromotionDecision
        The verdict, the numbers behind it and a sentence naming both tests.

    Raises
    ------
    ValueError
        If the horizon is not positive, ``z`` is not positive, ``n_subperiods``
        is below two, the series share fewer than ``max(2, 2 * n_subperiods)``
        dates, or the paired differences have no dispersion.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one period")
    if z <= 0.0:
        raise ValueError("z must be positive")
    if int(n_subperiods) < 2:
        raise ValueError("n_subperiods must be at least two")

    frame = pd.concat(
        [pd.Series(baseline_ic, name="baseline"), pd.Series(candidate_ic, name="candidate")],
        axis=1,
    ).dropna()
    n_dates = int(len(frame))
    required = max(2, 2 * int(n_subperiods))
    if n_dates < required:
        raise ValueError(
            f"the gate needs at least {required} common scored dates to split "
            f"into {n_subperiods} sub-periods, got {n_dates}"
        )

    delta = (frame["candidate"] - frame["baseline"]).to_numpy(dtype=float)
    mean_delta = float(delta.mean())
    dispersion = float(np.std(delta, ddof=1))
    if dispersion == 0.0:
        raise ValueError(
            "the paired IC differences have no dispersion; a t-statistic is undefined"
        )
    n_eff = n_dates / float(horizon)
    standard_error = dispersion / math.sqrt(n_eff)

    blocks = np.array_split(np.arange(n_dates), int(n_subperiods))
    wins = int(sum(1 for block in blocks if float(delta[block].mean()) > 0.0))
    beats_baseline = mean_delta > float(z) * standard_error
    wins_majority = wins * 2 > int(n_subperiods)
    promoted = bool(beats_baseline and wins_majority)

    magnitude = (
        f"IC delta {mean_delta:+.4f} is "
        f"{mean_delta / standard_error:+.2f} standard errors on n_eff {n_eff:.1f} "
        f"({'clears' if beats_baseline else 'does not clear'} the {z:g} SE bar)"
    )
    breadth = (
        f"{wins}/{int(n_subperiods)} sub-periods won"
        if wins_majority
        else f"only {wins}/{int(n_subperiods)} sub-periods won"
    )
    head = (
        f"promote {candidate_name} over {baseline_name}: "
        if promoted
        else f"keep {baseline_name}: "
    )
    tail = "" if promoted else (
        f"; {candidate_name} is not better than {baseline_name} by more than noise "
        "across time, so the simpler model stays"
    )
    return PromotionDecision(
        promoted=promoted,
        baseline=str(baseline_name),
        candidate=str(candidate_name),
        delta_ic=mean_delta,
        delta_se=float(standard_error),
        z=float(z),
        subperiod_wins=wins,
        subperiods=int(n_subperiods),
        reason=f"{head}{magnitude}; {breadth}{tail}.",
    )
