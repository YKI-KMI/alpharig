"""One run, end to end, stored so a reader can re-open it.

A result that exists only as terminal output cannot be audited two days later.
:func:`run_experiment` executes the whole chain once — features, purged folds,
ridge baseline, GBM candidate, promotion gate, net-of-cost backtest, capacity,
frozen-model decay study and the five audit probes — and writes ``run.json``
beside the trial ledger. Every later question (``audit``, ``promote``,
``capacity``, ``monitor``) is answered from that file rather than by re-running
anything, so two readers of the same run see the same numbers.

Two accounting choices are explicit rather than left to the report layer:

* model spread and turnover are scored at **zero cost**, because the headline
  net figure is Stage 7's three-way gross/cost/net split, and two cost
  conventions in one table would be one too many;
* the decay study fits **one frozen model** on the first ``decay_fraction`` of
  the calendar and scores the rest, because a curve that mixes refits cannot
  answer "how fast did this model fade".
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from alpharig.data.quality import (
    DataQualityReport,
    check_fundamentals,
    check_membership,
    check_prices,
)
from alpharig.features.fold import FoldGuard
from alpharig.features.transforms import (
    CrossSectionalZScore,
    FeaturePipeline,
    RobustScaler,
    Winsorizer,
)
from alpharig.labels import cross_sectional_ic, forward_returns
from alpharig.labels.targets import excess_returns
from alpharig.models import (
    FoldSafeModel,
    GbmModel,
    ModelScore,
    RidgeBaseline,
    TrialLedger,
    deflated_score,
    fold_rows,
    promotion_gate,
    score_predictions,
    stack_panels,
    to_wide,
)
from alpharig.monitor import decay_curve, fit_decay
from alpharig.portfolio import (
    CostModel,
    ScoreMapper,
    backtest,
    break_even_capacity,
    bucket_capacity,
    capacity_profit,
    profit_max_capacity,
)
from alpharig.data.panel import MarketPanel
from alpharig.validation import (
    Audit,
    PurgedWalkForward,
    expected_max_ic,
    null_ic_se,
    row_vs_date_gap,
    shuffled_label_null,
)

#: Features whose level, not their cross-section, carries the information.
STATE_FEATURES = frozenset({"volatility"})

#: Cost curvature used by the parametric capacity curve.
CAPACITY_GAMMA = 1.5


@dataclass(frozen=True)
class ExperimentConfig:
    """What one run is allowed to choose before it sees a number.

    Attributes
    ----------
    horizon:
        Forward-return horizon, in periods.
    n_folds:
        Purged walk-forward test blocks.
    test_size:
        Dates per test block.
    cost_bps:
        One-way cost per unit traded; the spread is set to twice this so the
        half-spread equals it.
    band:
        No-trade band in weight units.
    capital:
        Book value used to express capacity in currency; the weights and the
        P&L are fractions of this book.
    trial_budget:
        Declared search budget; the ledger refuses a third trial beyond it.
    decay_fraction:
        Share of the calendar the frozen decay model trains on.
    seed:
        Seed for the GBM and the shuffled-label null.
    """

    horizon: int = 5
    n_folds: int = 4
    test_size: int = 20
    cost_bps: float = 5.0
    band: float = 0.05
    capital: float = 1e7
    trial_budget: int = 20
    decay_fraction: float = 0.6
    seed: int = 0

    def __post_init__(self) -> None:
        if int(self.horizon) < 1:
            raise ValueError("horizon must be at least one period")
        if int(self.n_folds) < 2:
            raise ValueError("at least two purged folds are needed to compare models")
        if int(self.test_size) < 2:
            raise ValueError("test_size must hold at least two dates")
        if float(self.cost_bps) < 0.0:
            raise ValueError("cost_bps must be non-negative")
        if float(self.band) < 0.0:
            raise ValueError("band must be non-negative")
        if float(self.capital) <= 0.0:
            raise ValueError("capital must be positive")
        if int(self.trial_budget) < 2:
            raise ValueError("a baseline-versus-candidate run records two trials")
        if not 0.3 <= float(self.decay_fraction) <= 0.8:
            raise ValueError("decay_fraction must be in [0.3, 0.8]")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load a declared run configuration from YAML.

        Unknown keys are refused rather than ignored: a typo in a declaration
        is the one thing a run cannot silently absorb.

        Raises
        ------
        ValueError
            If the file is not a mapping or carries an unknown key.
        """
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"{path} must contain a YAML mapping")
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"unknown run-config keys: {unknown}")
        return cls(**payload)


def feature_panels(returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Momentum and realised volatility, both known at the decision date.

    Parameters
    ----------
    returns:
        Wide simple-return panel.

    Returns
    -------
    dict
        Two 20-period panels shifted by one date, so a score at ``t`` uses
        returns through ``t - 1``.
    """
    return {
        "momentum": returns.rolling(20, min_periods=10).sum().shift(1),
        "volatility": returns.rolling(20, min_periods=10).std().shift(1),
    }


def _prepare(
    features: dict[str, pd.DataFrame],
    labels: pd.DataFrame,
    guard: FoldGuard,
) -> tuple[pd.DataFrame, pd.Series, dict[str, FeaturePipeline]]:
    """Fit each feature's pipeline inside ``guard`` and build the design rows."""
    processed: dict[str, pd.DataFrame] = {}
    pipelines: dict[str, FeaturePipeline] = {}
    for name, panel in features.items():
        steps: list[object] = [Winsorizer(0.01, 0.99)]
        steps.append(
            RobustScaler()
            if name in STATE_FEATURES
            else CrossSectionalZScore(clip=3.0)
        )
        pipeline = FeaturePipeline(steps, name=name)  # type: ignore[arg-type]
        pipeline.fit(panel, guard)
        processed[name] = pipeline.transform(panel)
        pipelines[name] = pipeline
    design = stack_panels(processed)
    stacked = stack_panels({"y": labels})["y"]
    return design, stacked, pipelines


def _fit_predict(
    design: pd.DataFrame,
    labels: pd.Series,
    guard: FoldGuard,
    factory: Callable[[], FoldSafeModel],
) -> pd.DataFrame:
    """Fit one model on the fold's training rows and score its test rows."""
    train = fold_rows(design, guard, "train")
    test = fold_rows(design, guard, "test")
    model = factory().fit(train, labels.loc[train.index], guard)
    return to_wide(model.predict(test))


def _decay_study(
    features: dict[str, pd.DataFrame],
    labels: pd.DataFrame,
    target: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    config: ExperimentConfig,
) -> dict[str, object]:
    """Score one frozen ridge out of sample and fit the IC decay curve.

    Monthly IC is noisy by construction — its standard error is about
    ``1/sqrt(dates in the month)`` — so the fit is reported only when every
    month is positive, and the reason is recorded otherwise.
    """
    cut = max(int(len(calendar) * float(config.decay_fraction)), int(config.horizon) + 60)
    if cut >= len(calendar) - 20:
        return {"curve": {}, "note": "the calendar is too short for a decay study"}
    guard = FoldGuard(calendar[:cut], calendar[cut:], fold_id=9000 + int(config.horizon))
    design, stacked, _ = _prepare(features, labels, guard)
    prediction = _fit_predict(design, stacked, guard, RidgeBaseline)
    ic = cross_sectional_ic(prediction, target.loc[guard.test_dates])
    curve = decay_curve(ic, [calendar[cut - 1]], months=12, min_dates=2)
    payload: dict[str, object] = {
        "training_end": pd.Timestamp(calendar[cut - 1]).date().isoformat(),
        "curve": {int(month): float(value) for month, value in curve.items()},
        "n_scored_dates": int(len(ic)),
    }
    try:
        fitted = fit_decay(curve)
    except ValueError as error:
        payload["note"] = str(error)
    else:
        payload.update(
            {
                "rate": fitted.rate,
                "half_life": fitted.half_life,
                "r2": fitted.r2,
                "collapse": fitted.collapse,
            }
        )
    return payload


def _capacity(
    panel: MarketPanel,
    weights: pd.DataFrame,
    gross_bps: float,
    costs: CostModel,
    capital: float,
) -> dict[str, object]:
    """ADV-bucket utilisation and the parametric break-even/peak."""
    payload: dict[str, object] = {
        "gross_exposure": float(weights.abs().sum(axis=1).mean()),
        "capital": float(capital),
    }
    date = pd.Timestamp(weights.index[-1])
    positions = weights.loc[date].astype(float) * float(capital)
    adv = panel.universe().adv(date)
    if adv is not None:
        volume = pd.Series(adv, dtype=float).reindex(positions.index)
        usable = volume.notna() & positions.notna()
        if int(usable.sum()) >= 4:
            table = bucket_capacity(positions[usable], volume[usable])
            payload["adv_date"] = date.date().isoformat()
            payload["buckets"] = {
                str(label): {key: float(value) for key, value in row.items()}
                for label, row in table.iterrows()
            }
    alpha = max(float(gross_bps), 0.0) / 1e4
    coefficient = float(costs.impact_bps_at_full) / 1e4
    if alpha > 0.0 and coefficient > 0.0:
        peak = profit_max_capacity(alpha, coefficient, CAPACITY_GAMMA)
        payload.update(
            {
                "alpha_per_date": alpha,
                "cost_coefficient": coefficient,
                "gamma": CAPACITY_GAMMA,
                "break_even": break_even_capacity(alpha, coefficient, CAPACITY_GAMMA),
                "peak": peak,
                "peak_profit": capacity_profit(
                    peak, alpha, coefficient, CAPACITY_GAMMA
                ),
            }
        )
    return payload


def _ic_pairs(ic: pd.Series) -> list[list[object]]:
    """Per-date IC as ``[[iso_date, value], ...]`` for storage."""
    return [
        [pd.Timestamp(date).date().isoformat(), float(value)]
        for date, value in pd.Series(ic, dtype=float).dropna().items()
    ]


def _model_summary(score: ModelScore) -> dict[str, object]:
    """The per-model numbers the report prints."""
    values = pd.Series(score.ic, dtype=float).dropna()
    dispersion = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    return {
        "mean_ic": score.mean_ic,
        "ic_ir": (
            float(values.mean() / dispersion)
            if np.isfinite(dispersion) and dispersion > 0.0
            else float("nan")
        ),
        "spread": score.spread,
        "turnover": score.turnover,
        "n_dates": score.n_dates,
        "n_eff": score.n_eff,
        "ic": _ic_pairs(values),
    }


def run_experiment(
    panel: MarketPanel,
    config: ExperimentConfig,
    out_dir: str | Path,
    run_id: str,
    source: str = "synthetic panel",
) -> dict[str, object]:
    """Run the whole pipeline on one panel and persist the result.

    Parameters
    ----------
    panel:
        Panel with point-in-time plumbing: the synthetic lab, with its ground
        truth, or a live download.
    config:
        Declared run parameters.
    out_dir:
        Run directory; created if missing.
    run_id:
        Identifier written into the record and used by later commands.
    source:
        Human description of the panel, recorded in the report.

    Returns
    -------
    dict
        The record as written to ``run.json``.

    Raises
    ------
    ValueError
        If the panel is too short for the declared folds or the runs produce
        no scoreable dates.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    returns = (
        panel.returns.pivot(index="date", columns="ticker", values="ret")
        .sort_index()
        .astype(float)
    )
    calendar = pd.DatetimeIndex(returns.index)
    target = forward_returns(returns, config.horizon)
    labels = excess_returns(target)
    features = feature_panels(returns)

    quality = DataQualityReport()
    quality.extend(check_prices(panel.prices, panel.membership))
    quality.extend(check_fundamentals(panel.fundamentals))
    quality.extend(check_membership(panel.membership))

    split = PurgedWalkForward(
        calendar,
        horizon=config.horizon,
        embargo=config.horizon,
        n_folds=config.n_folds,
        test_size=config.test_size,
    )
    blocks: dict[str, list[pd.DataFrame]] = {"ridge": [], "gbm": []}
    folds: dict[str, list[object]] = {"ridge": [], "gbm": []}
    last_guard: FoldGuard | None = None
    last_pipelines: dict[str, FeaturePipeline] = {}
    for fold in split:
        guard = fold.guard
        design, stacked, pipelines = _prepare(features, labels, guard)
        for name, factory in (
            ("ridge", RidgeBaseline),
            ("gbm", lambda: GbmModel(seed=config.seed)),
        ):
            prediction = _fit_predict(design, stacked, guard, factory)
            blocks[name].append(prediction)
            folds[name].append(
                score_predictions(
                    prediction, target, fold_id=guard.fold_id, cost_bps=0.0
                )
            )
        last_guard, last_pipelines = guard, pipelines

    models = {
        name: ModelScore(name, tuple(folds[name]), horizon=config.horizon)  # type: ignore[arg-type]
        for name in blocks
    }
    gate = promotion_gate(
        models["ridge"].ic,
        models["gbm"].ic,
        horizon=config.horizon,
        baseline_name="ridge",
        candidate_name="gbm",
    )
    selected = "gbm" if gate.promoted else "ridge"
    chosen = models[selected]
    prediction = pd.concat(blocks[selected]).sort_index()

    weights = ScoreMapper(kind="zscore", clip=1.5, gross=2.0).apply(prediction)
    costs = CostModel(spread_bps=2.0 * float(config.cost_bps), commission_bps=0.0)
    book = backtest(weights, target, costs, band=config.band)

    ledger = TrialLedger(out / "trials.jsonl", budget=config.trial_budget)
    for name, model in models.items():
        ledger.record(
            f"{run_id}:{name}",
            {
                **asdict(config),
                "model": name,
                "features": sorted(features),
                "mapper": "zscore clip 1.5 gross 2.0",
            },
            [str(fold.fold_id) for fold in split],
            {"mean_ic": model.mean_ic, "turnover": model.turnover},
        )

    values = pd.Series(chosen.ic, dtype=float).dropna()
    sigma = (
        float(values.std(ddof=1) / np.sqrt(chosen.n_eff))
        if len(values) > 1 and chosen.n_eff > 0.0
        else float("nan")
    )
    deflated = (
        deflated_score(chosen.mean_ic, sigma, len(ledger))
        if np.isfinite(sigma)
        else float("nan")
    )
    null = shuffled_label_null(
        features["momentum"],
        returns,
        horizon=config.horizon,
        n_shuffles=5,
        seed=config.seed,
    )
    n_names = int(len(returns.columns))
    date_se = null_ic_se(chosen.n_dates)
    inflation = row_vs_date_gap(chosen.n_dates * n_names, chosen.n_dates)["inflation"]

    audit = Audit(run_id)
    audit.stage_order(
        ("data", "features", "labels", "validation", "model", "portfolio", "report")
    )
    audit.canary(returns)
    audit.plausibility(chosen.ic, n_trials=len(ledger))
    assert last_guard is not None  # the split guarantees at least one fold
    steps = [
        step for pipeline in last_pipelines.values() for step in pipeline.transforms
    ]
    audit.fit_inside_fold(steps, features["momentum"], last_guard)
    audit.universe_point_in_time(panel.universe(), calendar)
    findings = audit.report()

    record: dict[str, object] = {
        "run_id": str(run_id),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "research_only": True,
        "config": asdict(config),
        "data": {
            "source": str(source),
            "n_names": n_names,
            "n_dates": int(len(calendar)),
            "quality": quality.to_dict(),
            "quality_lines": quality.header_lines(),
        },
        "counts": {
            "n_scored_dates": chosen.n_dates,
            "n_eff": chosen.n_eff,
            "n_rows": chosen.n_dates * n_names,
            "date_se": date_se,
            "row_vs_date_inflation": inflation,
        },
        "models": {name: _model_summary(model) for name, model in models.items()},
        "selected": selected,
        "promotion": {
            "promoted": gate.promoted,
            "reason": gate.reason,
            "delta_ic": gate.delta_ic,
            "delta_se": gate.delta_se,
            "z": gate.z,
            "subperiod_wins": gate.subperiod_wins,
            "subperiods": gate.subperiods,
        },
        "null": {
            "shuffled_mean_ic": float(null.mean()),
            "date_se": date_se,
            "selection_band": expected_max_ic(len(ledger), chosen.n_dates),
            "n_trials": len(ledger),
        },
        "trials": {
            "count": len(ledger),
            "budget": int(config.trial_budget),
            "sigma": float(sigma),
            "deflated_ic": float(deflated),
            "ledger": str(out / "trials.jsonl"),
        },
        "portfolio": {
            "gross_bps": book.gross_bps,
            "cost_bps": book.cost_bps,
            "net_bps": book.net_bps,
            "turnover": book.turnover,
            "cost_share": book.cost_share,
            "band": float(config.band),
            "gross_exposure": 2.0,
            "capital": float(config.capital),
        },
        "capacity": _capacity(panel, weights, book.gross_bps, costs, config.capital),
        "decay": _decay_study(features, labels, target, calendar, config),
        "audit": {"verdict": findings.verdict, "lines": findings.lines()},
        "holdout": {
            "path": str(out / "holdout.json"),
            "opened": (out / "holdout.json").exists(),
            "dates": [
                pd.Timestamp(date).date().isoformat()
                for date in calendar[-max(10, len(calendar) // 10) :]
            ],
        },
    }
    # Insertion order is preserved: the stored record must re-render exactly
    # the report the run printed, including the order of the capacity buckets.
    (out / "run.json").write_text(
        json.dumps(record, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return record


def run_directory(run_id: str, root: str | Path = "runs") -> Path:
    """Directory of a stored run.

    Raises
    ------
    FileNotFoundError
        If ``<root>/<run_id>/run.json`` does not exist.
    """
    path = Path(root) / str(run_id)
    if not (path / "run.json").is_file():
        raise FileNotFoundError(f"no run {run_id!r} under {Path(root)}")
    return path


def load_run(run_id: str, root: str | Path = "runs") -> dict[str, object]:
    """Load a stored run record."""
    return json.loads(
        (run_directory(run_id, root) / "run.json").read_text(encoding="utf-8")
    )


def stored_ic(record: dict[str, object], model: str) -> pd.Series:
    """Per-date IC of one model, rebuilt from the stored record.

    Raises
    ------
    KeyError
        If the record has no such model.
    """
    payload = record["models"][model]  # type: ignore[index]
    pairs = pd.DataFrame(payload["ic"], columns=["date", "ic"])  # type: ignore[index]
    if pairs.empty:
        return pd.Series(dtype=float, name="ic")
    return pd.Series(
        pairs["ic"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(pd.to_datetime(pairs["date"])),
        name="ic",
    ).sort_index()
