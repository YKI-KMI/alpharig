"""Autoresearch: the loop that searches, counts itself, and stops.

The loop is deliberately small and deliberately bounded. It scans holding
horizons per signal, scores each signal on its own scanned horizon, evaluates
a ridge blend against the strongest audited signal at that signal's horizon,
and tries gradient boosting only when the ridge result clears the selection
band — that is, only where the baseline leaves structure to model. Every
evaluation is recorded in the append-only trial ledger before its audit runs,
so the deflation and best-of-N numbers include the trial being judged. The
declared budget stops the loop; it is never widened.

Two rules keep the ranking honest:

* only trials with a passing audit are ranked, and only trials the promotion
  gate advanced — or the benchmark incumbent — are called promotable;
* signals are compared only with trials built on the same labels, because an
  IC at ``h=1`` and an IC at ``h=5`` measure different targets. The blend is
  therefore gated against the strongest signal scored at the blend's horizon,
  never against an IC from a different horizon.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpharig.features.fold import FoldGuard
from alpharig.features.transforms import (
    CrossSectionalZScore,
    FeaturePipeline,
    RobustScaler,
    Winsorizer,
)
from alpharig.labels import cross_sectional_ic, forward_returns, scan_horizons
from alpharig.labels.scan import HorizonScan
from alpharig.labels.targets import excess_returns
from alpharig.models import (
    GbmModel,
    RidgeBaseline,
    TrialLedger,
    fold_rows,
    promotion_gate,
    stack_panels,
    to_wide,
)
from alpharig.portfolio import (
    CostModel,
    ScoreMapper,
    backtest,
    break_even_capacity,
)
from alpharig.synth.generator import SyntheticPanel
from alpharig.validation import (
    Audit,
    PurgedWalkForward,
    expected_max_ic,
)

#: Holding horizons scanned per signal, in periods.
DEFAULT_HORIZONS: tuple[int, ...] = (1, 2, 5)

#: Cost curvature of the parametric capacity curve, as in the report layer.
CAPACITY_GAMMA = 1.5


@dataclass(frozen=True)
class SignalSpec:
    """One candidate signal, its builder and whether its level carries it.

    Attributes
    ----------
    name:
        Signal name used in trials and reports.
    build:
        Callable taking the wide return panel and returning the wide signal
        panel, built only from data available at the decision date.
    state:
        True when the signal's *level* is the information (realised
        volatility), so it is scaled robustly; otherwise it is
        cross-sectionally standardised.
    """

    name: str
    build: Callable[[pd.DataFrame], pd.DataFrame]
    state: bool = False


SIGNALS: tuple[SignalSpec, ...] = (
    SignalSpec("momentum", lambda r: r.rolling(20, min_periods=10).sum().shift(1)),
    SignalSpec("reversal", lambda r: r.rolling(5, min_periods=3).sum().shift(1)),
    SignalSpec(
        "volatility",
        lambda r: r.rolling(20, min_periods=10).std().shift(1),
        True,
    ),
)


@dataclass(frozen=True)
class Candidate:
    """One evaluation the loop performed, with the evidence around it.

    Attributes
    ----------
    trial_id:
        Sequence number in the ledger.
    kind:
        ``"signal"``, ``"blend"`` or ``"ml"``.
    name:
        Candidate name as ranked.
    horizon:
        Label horizon this candidate was scored at.
    model:
        ``"ridge"`` or ``"gbm"``.
    mean_ic:
        Pooled out-of-sample mean IC, zero-cost accounting.
    n_dates:
        Scored dates behind ``mean_ic``.
    audit:
        The audit verdict for this candidate.
    promoted:
        True when the candidate is the incumbent benchmark or the gate
        promoted it and its audit passed.
    reason:
        Why it was or was not promoted.
    baseline:
        Candidate it was gated against, or None for a benchmark signal.
    baseline_ic:
        That baseline's mean IC, for like-for-like inspection.
    capacity:
        Break-even participation multiple, only for promoted candidates.
    """

    trial_id: int
    kind: str
    name: str
    horizon: int
    model: str
    mean_ic: float
    n_dates: int
    audit: str
    promoted: bool
    reason: str
    baseline: str | None = None
    baseline_ic: float | None = None
    capacity: float | None = None


@dataclass(frozen=True)
class ResearchReport:
    """The whole search: trials, ranking, scans and why it stopped.

    Attributes
    ----------
    trials:
        Every evaluation, in the order it was recorded.
    ranking:
        Audited, promoted candidates ordered by mean IC.
    scans:
        One horizon scan per signal.
    selected:
        Name and horizon of the best promotable candidate, or None.
    ledger:
        Path of the append-only trial ledger.
    budget:
        Declared trial budget.
    stopped_at_budget:
        True when the loop stopped because the budget was spent.
    note:
        Why no candidate is promotable, when that is the outcome.
    """

    trials: tuple[Candidate, ...]
    ranking: tuple[Candidate, ...]
    scans: tuple[HorizonScan, ...]
    selected: str | None
    ledger: str
    budget: int
    stopped_at_budget: bool
    note: str


@dataclass(frozen=True)
class _Scored:
    """One model's out-of-sample prediction and the evidence behind it."""

    prediction: pd.DataFrame
    ic: pd.Series
    pipelines: tuple[FeaturePipeline, ...]
    guard: FoldGuard


def _returns(panel: SyntheticPanel) -> pd.DataFrame:
    """Wide simple-return panel of a synthetic panel."""
    return (
        panel.returns.pivot(index="date", columns="ticker", values="ret")
        .sort_index()
        .astype(float)
    )


def _score(
    panels: dict[str, pd.DataFrame],
    labels: pd.DataFrame,
    target: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    horizon: int,
    model: str,
    n_folds: int,
    test_size: int,
    seed: int,
    state: dict[str, bool],
) -> _Scored:
    """Fit and score one candidate across the purged walk-forward folds."""
    split = PurgedWalkForward(
        calendar,
        horizon=int(horizon),
        embargo=int(horizon),
        n_folds=int(n_folds),
        test_size=int(test_size),
    )
    stacked = stack_panels({"y": labels})["y"]
    pieces: list[pd.DataFrame] = []
    ics: list[pd.Series] = []
    pipelines: tuple[FeaturePipeline, ...] = ()
    guard: FoldGuard | None = None
    for fold in split:
        current = fold.guard
        processed: dict[str, pd.DataFrame] = {}
        fitted: list[FeaturePipeline] = []
        for name, panel in panels.items():
            steps: list[object] = [Winsorizer(0.01, 0.99)]
            steps.append(
                RobustScaler() if state.get(name, False) else CrossSectionalZScore(clip=3.0)
            )
            pipeline = FeaturePipeline(steps, name=name)  # type: ignore[arg-type]
            pipeline.fit(panel, current)
            processed[name] = pipeline.transform(panel)
            fitted.append(pipeline)
        design = stack_panels(processed)
        train = fold_rows(design, current, "train")
        test = fold_rows(design, current, "test")
        factory = RidgeBaseline if model == "ridge" else (lambda: GbmModel(seed=seed))
        fitted_model = factory().fit(train, stacked.loc[train.index], current)
        prediction = to_wide(fitted_model.predict(test))
        pieces.append(prediction)
        ics.append(cross_sectional_ic(prediction, target.loc[current.test_dates]))
        pipelines, guard = tuple(fitted), current
    assert guard is not None, "PurgedWalkForward always yields a fold"
    return _Scored(
        prediction=pd.concat(pieces).sort_index(),
        ic=pd.concat(ics).sort_index(),
        pipelines=pipelines,
        guard=guard,
    )


def _capacity(
    prediction: pd.DataFrame,
    target: pd.DataFrame,
    *,
    cost_bps: float,
    band: float,
    gamma: float,
) -> float | None:
    """Break-even participation multiple of one scored candidate.

    The book is built exactly as the report layer builds it, so the number is
    a fraction of the same gross alpha the run reports. The spread is set to
    twice the one-way cost, so the half-spread equals it.
    """
    if float(gamma) <= 0.0:
        raise ValueError("gamma must be positive")
    weights = ScoreMapper(kind="zscore", clip=1.5, gross=2.0).apply(prediction)
    costs = CostModel(spread_bps=2.0 * float(cost_bps), commission_bps=0.0)
    book = backtest(weights, target, costs, band=band)
    alpha = max(float(book.gross_bps), 0.0) / 1e4
    coefficient = float(costs.impact_bps_at_full) / 1e4
    if alpha <= 0.0 or coefficient <= 0.0:
        return None
    return break_even_capacity(alpha, coefficient, gamma)


def _audit(
    name: str,
    horizon: int,
    scored: _Scored,
    panels: dict[str, pd.DataFrame],
    panel: SyntheticPanel,
    returns: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    trials: int,
) -> str:
    """Run the five audit probes and return this candidate's verdict."""
    audit = Audit(f"{name}@h{horizon}")
    audit.stage_order(
        ("data", "features", "labels", "validation", "model", "portfolio", "report")
    )
    audit.canary(returns)
    audit.plausibility(scored.ic, n_trials=max(int(trials), 1))
    steps = [step for pipeline in scored.pipelines for step in pipeline.transforms]
    audit.fit_inside_fold(steps, next(iter(panels.values())), scored.guard)
    audit.universe_point_in_time(panel.universe(), calendar)
    return audit.report().verdict


def _payload(candidate: Candidate) -> dict[str, Any]:
    """A candidate as stored JSON."""
    return {
        "trial_id": int(candidate.trial_id),
        "kind": candidate.kind,
        "name": candidate.name,
        "horizon": int(candidate.horizon),
        "model": candidate.model,
        "mean_ic": float(candidate.mean_ic),
        "n_dates": int(candidate.n_dates),
        "audit": candidate.audit,
        "promoted": bool(candidate.promoted),
        "reason": candidate.reason,
        "baseline": candidate.baseline,
        "baseline_ic": candidate.baseline_ic,
        "capacity": candidate.capacity,
    }


def autoresearch(
    panel: SyntheticPanel,
    out_dir: str | Path = "runs/autoresearch",
    *,
    budget: int = 20,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    n_folds: int = 4,
    test_size: int = 20,
    cost_bps: float = 5.0,
    band: float = 0.05,
    seed: int = 0,
    min_dates: int = 40,
    capacity_gamma: float = CAPACITY_GAMMA,
) -> ResearchReport:
    """Search signals, horizons and models under a declared trial budget.

    Parameters
    ----------
    panel:
        Synthetic panel with point-in-time plumbing and ground truth.
    out_dir:
        Directory for the trial ledger, ``autoresearch.json`` and the report.
    budget:
        Declared trial budget. Once the ledger holds this many trials the
        loop stops instead of widening the search.
    horizons:
        Holding horizons scanned per signal.
    n_folds:
        Purged walk-forward test blocks.
    test_size:
        Dates per test block.
    cost_bps:
        One-way cost per unit traded, used for capacity only.
    band:
        No-trade band in weight units, used for capacity only.
    seed:
        Seed for the GBM challenger.
    min_dates:
        Minimum scoreable dates per scanned horizon.
    capacity_gamma:
        Cost curvature of the parametric capacity curve.

    Returns
    -------
    ResearchReport
        Every trial, the audited ranking, the scans and the reason it stopped.

    Raises
    ------
    ValueError
        If the budget is not positive, a horizon is not positive, or a scan
        has too few dates to be meaningful.
    """
    if int(budget) < 1:
        raise ValueError("budget must be at least one trial")
    grid = tuple(int(horizon) for horizon in horizons)
    if not grid or min(grid) < 1:
        raise ValueError("horizons must be positive periods")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger = TrialLedger(out / "trials.jsonl", budget=int(budget))
    returns = _returns(panel)
    calendar = pd.DatetimeIndex(returns.index)

    scans: list[HorizonScan] = []
    features: dict[str, tuple[pd.DataFrame, bool]] = {}
    for spec in SIGNALS:
        feature = spec.build(returns)
        scans.append(
            scan_horizons(
                feature,
                returns,
                grid,
                min_dates=int(min_dates),
                name=spec.name,
            )
        )
        features[spec.name] = (feature, spec.state)

    targets: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for scan in scans:
        horizon = int(scan.peak_horizon)
        if horizon not in targets:
            target = forward_returns(returns, horizon)
            targets[horizon] = (target, excess_returns(target))

    trials: list[Candidate] = []
    series: dict[int, pd.Series] = {}

    def evaluate(
        name: str,
        keys: tuple[str, ...],
        horizon: int,
        model: str,
        kind: str,
        reason: str,
        *,
        baseline: Candidate | None = None,
        benchmark: bool = False,
    ) -> Candidate | None:
        """Evaluate once, record the trial, audit it and apply the gate."""
        if ledger.budget is not None and len(ledger) >= ledger.budget:
            return None
        target, labels = targets[int(horizon)]
        panels = {key: features[key][0] for key in keys}
        state = {key: features[key][1] for key in keys}
        scored = _score(
            panels,
            labels,
            target,
            calendar,
            horizon=int(horizon),
            model=model,
            n_folds=int(n_folds),
            test_size=int(test_size),
            seed=int(seed),
            state=state,
        )
        mean_ic = float(scored.ic.mean()) if len(scored.ic) else float("nan")
        record = ledger.record(
            f"{name}@{horizon}:{model}",
            {"name": name, "keys": list(keys), "horizon": int(horizon), "model": model},
            [scan.signal for scan in scans],
            {"mean_ic": mean_ic},
        )
        verdict = _audit(
            name,
            int(horizon),
            scored,
            panels,
            panel,
            returns,
            calendar,
            len(ledger),
        )
        series[int(record["seq"])] = scored.ic
        position = len(trials)
        candidate = Candidate(
            trial_id=int(record["seq"]),
            kind=kind,
            name=name,
            horizon=int(horizon),
            model=model,
            mean_ic=mean_ic,
            n_dates=int(len(scored.ic)),
            audit=verdict,
            promoted=bool(benchmark) and verdict == "PASS",
            reason=reason,
            baseline=baseline.name if baseline is not None else None,
            baseline_ic=baseline.mean_ic if baseline is not None else None,
        )
        if baseline is not None:
            decision = promotion_gate(
                series[baseline.trial_id],
                scored.ic,
                horizon=int(horizon),
                baseline_name=baseline.name,
                candidate_name=name,
            )
            candidate = replace(
                candidate,
                promoted=bool(decision.promoted) and verdict == "PASS",
                reason=(
                    decision.reason
                    if verdict == "PASS"
                    else f"audit {verdict}; {decision.reason}"
                ),
            )
        if candidate.promoted:
            candidate = replace(
                candidate,
                capacity=_capacity(
                    scored.prediction,
                    target,
                    cost_bps=float(cost_bps),
                    band=float(band),
                    gamma=float(capacity_gamma),
                ),
            )
        trials.append(candidate)
        return candidate

    for spec in SIGNALS:
        scan = next(scan for scan in scans if scan.signal == spec.name)
        evaluate(
            spec.name,
            (spec.name,),
            int(scan.peak_horizon),
            "ridge",
            "signal",
            "scored at its own scanned horizon; no like-for-like baseline "
            "exists across horizons",
        )

    audited = [
        candidate
        for candidate in trials
        if candidate.kind == "signal"
        and candidate.audit == "PASS"
        and np.isfinite(candidate.mean_ic)
    ]
    incumbent = max(audited, key=lambda candidate: candidate.mean_ic) if audited else None
    if incumbent is not None:
        position = trials.index(incumbent)
        incumbent = replace(
            incumbent,
            promoted=True,
            reason="incumbent: the strongest audited signal at its own horizon, "
            "and the benchmark the gate compares against",
        )
        trials[position] = incumbent
        winner = incumbent
        blending = tuple(spec.name for spec in SIGNALS)
        if len(SIGNALS) > 1:
            blend = evaluate(
                "blend",
                blending,
                incumbent.horizon,
                "ridge",
                "blend",
                "",
                baseline=incumbent,
            )
            if blend is not None and blend.promoted:
                winner = blend
        structure = expected_max_ic(len(ledger), max(winner.n_dates, 1))
        if (
            np.isfinite(winner.mean_ic)
            and winner.mean_ic > structure
            and (ledger.budget is None or len(ledger) < ledger.budget)
        ):
            evaluate(
                f"{winner.name}-gbm",
                blending if winner.kind == "blend" else (winner.name,),
                winner.horizon,
                "gbm",
                "ml",
                "tried only because the ridge baseline clears the "
                "selection band, so structure remains to model",
                baseline=winner,
            )

    ranking = tuple(
        sorted(
            (
                candidate
                for candidate in trials
                if candidate.promoted and candidate.audit == "PASS"
            ),
            key=lambda candidate: candidate.mean_ic,
            reverse=True,
        )
    )
    if not any(candidate.audit == "PASS" for candidate in trials):
        note = (
            "the audit rejected every candidate, so this search finds no "
            "promotable alpha"
        )
    elif not ranking:
        note = "no candidate cleared the gate against its like-for-like baseline"
    else:
        note = ""
    stopped = ledger.budget is not None and len(ledger) >= ledger.budget
    selected = f"{ranking[0].name}@h{ranking[0].horizon}" if ranking else None
    report = ResearchReport(
        trials=tuple(trials),
        ranking=ranking,
        scans=tuple(scans),
        selected=selected,
        ledger=str(out / "trials.jsonl"),
        budget=int(budget),
        stopped_at_budget=stopped,
        note=note,
    )
    payload: dict[str, Any] = {
        "research_only": True,
        "budget": int(budget),
        "stopped_at_budget": stopped,
        "selected": selected,
        "note": note,
        "ledger": report.ledger,
        "trials": [_payload(candidate) for candidate in trials],
        "ranking": [_payload(candidate) for candidate in ranking],
        "scans": [
            {
                "signal": scan.signal,
                "peak_horizon": int(scan.peak_horizon),
                "recommended_horizon": float(scan.recommended_horizon),
                "ic": {int(horizon): float(value) for horizon, value in scan.ic.items()},
                "n_dates": {
                    int(horizon): int(value) for horizon, value in scan.n_dates.items()
                },
            }
            for scan in scans
        ],
    }
    (out / "autoresearch.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return report
