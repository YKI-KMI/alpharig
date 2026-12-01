"""Stage 5 acceptance tests: models, promotion gate, ledger, holdout."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from alpharig.features.fold import FoldViolationError
from alpharig.features.transforms import (
    CrossSectionalZScore,
    FeaturePipeline,
    RobustScaler,
    Winsorizer,
)
from alpharig.labels import forward_returns
from alpharig.labels.targets import excess_returns
from alpharig.models import (
    BudgetExhausted,
    GbmModel,
    HoldoutAlreadyOpened,
    HoldoutLocked,
    LedgerIntegrityError,
    LockedHoldout,
    ModelScore,
    RidgeBaseline,
    TrialLedger,
    deflated_score,
    family_wise_false_positive,
    fold_rows,
    multiplicity_band,
    promotion_gate,
    score_predictions,
    stack_panels,
    to_wide,
)
from alpharig.synth.generator import PanelSpec, SyntheticPanelGenerator
from alpharig.validation import PurgedWalkForward

HORIZON = 5


# ----------------------------------------------------------------------
# panels and harness
# ----------------------------------------------------------------------
def _wide_returns(interaction: bool, seed: int) -> pd.DataFrame:
    """A single-sector panel whose planted signal is linear or sign-flipping."""
    spec = PanelSpec(
        n_stocks=50,
        n_periods=420,
        n_sectors=1,
        sector_vol_share=0.0,
        rho=0.05,
        signal_ic=0.06,
        signal_half_life=20.0,
        signal_max_lag=40,
        seed=seed,
        fat_tail_df=100.0,
        interaction=interaction,
        regime_vol_mult=2.0,
        regime_stay=0.97,
        delist_fraction=0.0,
        restricted_fraction=0.0,
        beta_dispersion=0.0,
    )
    panel = SyntheticPanelGenerator(spec).generate()
    return (
        panel.returns.pivot(index="date", columns="ticker", values="ret")
        .sort_index()
        .astype(float)
    )


@pytest.fixture(scope="module")
def linear_panel() -> pd.DataFrame:
    """Planted signal with no interaction."""
    return _wide_returns(interaction=False, seed=31)


@pytest.fixture(scope="module")
def interaction_panel() -> pd.DataFrame:
    """Planted signal whose sign flips in high-volatility regimes."""
    return _wide_returns(interaction=True, seed=32)


def _sign_flip_case(
    n_dates: int = 440, n_names: int = 50, seed: int = 5
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Returns and features whose structure a pooled linear fit cannot see.

    The cross-sectional part of the return loads on ``tilt`` with opposite
    signs in calm and high-volatility regimes:

    ``r_t = market_t + (0.001 + 0.006 * sign) * tilt + 0.01 * noise``

    ``sign`` is not observable, but the regime is: the *market* factor is twice
    as volatile in high-vol dates, so a rolling standard deviation of returns
    separates the two. Keeping the market factor common across names and the
    idiosyncratic dispersion constant matters: a regime that doubled the
    cross-sectional dispersion would make pooled least squares weight the
    flipped half twice and cancel to exactly zero, which is a weighting
    accident rather than the structure under test.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n_dates)
    names = [f"A{i:03d}" for i in range(n_names)]

    high = np.zeros(n_dates, dtype=bool)
    for position in range(1, n_dates):
        probability = 0.97 if high[position - 1] else 0.03
        high[position] = rng.random() < probability
    sign = np.where(high, -1.0, 1.0)
    vol_level = np.where(high, 2.0, 1.0)

    tilt = rng.standard_normal((n_dates, n_names))
    tilt -= tilt.mean(axis=1, keepdims=True)
    tilt /= tilt.std(axis=1, keepdims=True)

    market = 0.010 * vol_level * rng.standard_normal(n_dates)
    returns = np.zeros((n_dates, n_names))
    # Return t loads on yesterday's tilt and yesterday's sign, so the label at t
    # (return t+1) loads on today's tilt and today's sign.
    returns[1:] = (
        market[1:, None]
        + (0.001 + 0.006 * sign[:-1])[:, None] * tilt[:-1]
        + 0.01 * rng.standard_normal((n_dates - 1, n_names))
    )
    returns[0] = market[0] + 0.01 * rng.standard_normal(n_names)

    wide = pd.DataFrame(returns, index=dates, columns=names)
    features = {
        "tilt": pd.DataFrame(tilt, index=dates, columns=names),
        # Realised volatility through t, so the regime is visible when the
        # position would be taken.
        "volatility": wide.rolling(10, min_periods=10).std(),
    }
    # Drop the warm-up so every scored date has a volatility estimate.
    warmup = 20
    return (
        wide.iloc[warmup:],
        {name: panel.iloc[warmup:] for name, panel in features.items()},
    )


def run_comparison(
    returns: pd.DataFrame,
    features: dict[str, pd.DataFrame],
    horizon: int = HORIZON,
    n_folds: int = 4,
    test_size: int = 20,
    cost_bps: float = 10.0,
    state_features: tuple[str, ...] = (),
) -> dict[str, object]:
    """Fit ridge and GBM on identical purged folds and run the gate.

    Both models are fitted on the **cross-sectionally demeaned** forward return.
    A pooled regression otherwise spends its capacity on the market move, which
    is common to every name on a date and therefore irrelevant to a
    cross-sectional ranking; demeaning uses only same-date information and puts
    both models on the quantity the IC actually measures. Scoring stays on the
    raw forward return, so the spread and turnover figures remain realistic.

    ``state_features`` are normalised **along time** (per-name robust scaling)
    instead of across names. A market-state conditioner such as realised
    volatility is informative in its level; cross-sectional standardisation
    would subtract exactly the date-wide component that carries the regime.
    """
    target = forward_returns(returns, horizon)
    labels_panel = excess_returns(target)
    split = PurgedWalkForward(
        returns.index,
        horizon=horizon,
        embargo=horizon,
        n_folds=n_folds,
        test_size=test_size,
    )

    ridge_folds: list[object] = []
    gbm_folds: list[object] = []
    for fold in split:
        guard = fold.guard
        processed: dict[str, pd.DataFrame] = {}
        for name, panel in features.items():
            steps: list[object] = [Winsorizer(0.01, 0.99)]
            steps.append(
                RobustScaler() if name in state_features else CrossSectionalZScore(clip=3.0)
            )
            pipeline = FeaturePipeline(steps, name=name)  # type: ignore[arg-type]
            pipeline.fit(panel, guard)
            processed[name] = pipeline.transform(panel)
        design = stack_panels(processed)
        labels = stack_panels({"y": labels_panel})["y"]
        train = fold_rows(design, guard, "train")
        test = fold_rows(design, guard, "test")

        ridge_folds.append(
            score_predictions(
                to_wide(
                    RidgeBaseline(alpha=1.0)
                    .fit(train, labels.loc[train.index], guard)
                    .predict(test)
                ),
                target,
                fold_id=guard.fold_id,
                cost_bps=cost_bps,
            )
        )
        gbm_folds.append(
            score_predictions(
                to_wide(
                    GbmModel(seed=0)
                    .fit(train, labels.loc[train.index], guard)
                    .predict(test)
                ),
                target,
                fold_id=guard.fold_id,
                cost_bps=cost_bps,
            )
        )

    ridge = ModelScore("ridge", tuple(ridge_folds), horizon=horizon)  # type: ignore[arg-type]
    gbm = ModelScore("gbm", tuple(gbm_folds), horizon=horizon)  # type: ignore[arg-type]
    return {
        "ridge": ridge,
        "gbm": gbm,
        "decision": promotion_gate(
            ridge.ic, gbm.ic, horizon=horizon, baseline_name="ridge", candidate_name="gbm"
        ),
    }


def compare_models(returns: pd.DataFrame, **kwargs: object) -> dict[str, object]:
    """Compare the models on 10-period momentum and 10-period volatility."""
    features = {
        "momentum": returns.rolling(10, min_periods=10).sum().shift(1),
        "volatility": returns.rolling(10, min_periods=10).std().shift(1),
    }
    kwargs.setdefault("state_features", ("volatility",))
    return run_comparison(returns, features, **kwargs)  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# acceptance: linear-only data keeps the baseline
# ----------------------------------------------------------------------
def test_linear_only_panel_keeps_the_linear_baseline(linear_panel):
    result = compare_models(linear_panel)
    ridge: ModelScore = result["ridge"]  # type: ignore[assignment]
    gbm: ModelScore = result["gbm"]  # type: ignore[assignment]
    decision = result["decision"]

    # Both models find the planted linear signal, and the extra flexibility of
    # the trees does not buy a larger out-of-sample IC.
    assert ridge.mean_ic > 0.01
    assert gbm.mean_ic < ridge.mean_ic + 0.02
    assert decision.promoted is False
    assert "keep ridge" in decision.reason
    assert "sub-periods" in decision.reason


def test_generator_sign_flip_stays_linear_in_trailing_returns(interaction_panel):
    """The generator's flag flips the latent score, not the observed feature.

    Momentum is built from returns, and returns carry the flip, so the flip
    cancels inside the feature: momentum stays positively related to the next
    return in both regimes. That makes this panel a *linear* test, and the
    documented outcome is that the baseline is kept. The sign-flip gate test
    uses a constructed panel where the conditioner is not inside the feature.
    """
    result = compare_models(interaction_panel)
    ridge: ModelScore = result["ridge"]  # type: ignore[assignment]

    assert ridge.mean_ic > 0.05
    assert result["decision"].promoted is False  # type: ignore[union-attr]
    assert "keep ridge" in result["decision"].reason  # type: ignore[union-attr]


# ----------------------------------------------------------------------
# acceptance: a sign-flip interaction promotes the GBM
# ----------------------------------------------------------------------
def test_sign_flip_interaction_promotes_the_gbm():
    returns, features = _sign_flip_case()
    result = run_comparison(returns, features, horizon=1, state_features=("volatility",))
    ridge: ModelScore = result["ridge"]  # type: ignore[assignment]
    gbm: ModelScore = result["gbm"]  # type: ignore[assignment]
    decision = result["decision"]

    # One linear coefficient cannot express a sign that flips: the ridge keeps
    # only the weak unconditional part, while the trees recover both regimes.
    assert gbm.mean_ic > ridge.mean_ic + 0.05
    assert decision.promoted is True
    assert "promote gbm" in decision.reason
    assert decision.delta_ic > decision.z * decision.delta_se
    assert decision.subperiod_wins * 2 > decision.subperiods


# ----------------------------------------------------------------------
# acceptance: multiplicity arithmetic
# ----------------------------------------------------------------------
def test_best_of_n_noise_deflates_a_score():
    assert multiplicity_band(0.15, 1) == 0.0
    assert multiplicity_band(0.15, 10) == pytest.approx(0.3219, abs=1e-4)
    assert round(multiplicity_band(0.15, 10), 2) == 0.32
    assert multiplicity_band(0.15, 200) == pytest.approx(0.4883, abs=1e-4)
    assert round(multiplicity_band(0.15, 200), 2) == 0.49

    # A 0.60 score survives ten trials and barely survives two hundred.
    assert deflated_score(0.60, 0.15, 10) == pytest.approx(0.2781, abs=1e-4)
    assert deflated_score(0.60, 0.15, 200) == pytest.approx(0.1117, abs=1e-4)
    assert deflated_score(0.40, 0.15, 200) < 0.0

    with pytest.raises(ValueError):
        multiplicity_band(0.15, 0)
    with pytest.raises(ValueError):
        multiplicity_band(-0.1, 10)


def test_twenty_null_configs_at_five_percent():
    rate = family_wise_false_positive(0.05, 20)
    assert rate == pytest.approx(0.6415, abs=1e-4)
    assert round(rate, 2) == 0.64
    assert family_wise_false_positive(0.05, 1) == pytest.approx(0.05)
    assert family_wise_false_positive(0.05, 0 + 1) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        family_wise_false_positive(1.5, 10)


# ----------------------------------------------------------------------
# acceptance: the gate needs both tests
# ----------------------------------------------------------------------
def _ic_pair(delta: np.ndarray, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """A baseline IC series and a candidate that differs from it by ``delta``."""
    base = pd.Series(np.random.default_rng(seed).normal(0.02, 0.15, len(delta)))
    return base, base + delta


def test_gate_promotes_a_broad_consistent_gain():
    rng = np.random.default_rng(7)
    base, candidate = _ic_pair(0.03 + 0.10 * rng.standard_normal(100))
    decision = promotion_gate(base, candidate, horizon=1)

    assert decision.promoted is True
    assert decision.subperiod_wins * 2 > decision.subperiods
    assert decision.delta_ic > decision.delta_se
    assert "promote gbm" in decision.reason


def test_gate_rejects_a_gain_smaller_than_its_own_noise():
    rng = np.random.default_rng(8)
    # A 0.005 mean gain against a 0.01 standard error: 0.5 SE.
    base, candidate = _ic_pair(0.005 + 0.10 * rng.standard_normal(100))
    decision = promotion_gate(base, candidate, horizon=1)

    assert decision.promoted is False
    assert decision.delta_ic < decision.delta_se
    assert "keep ridge" in decision.reason
    assert "does not clear" in decision.reason


def test_gate_rejects_a_gain_carried_by_one_subperiod():
    delta = np.concatenate([np.full(25, 0.25), np.full(75, -0.02)])
    base, candidate = _ic_pair(delta)
    decision = promotion_gate(base, candidate, horizon=1)

    # The magnitude clears the bar four times over, but only one of four
    # sub-periods is won: a single lucky stretch, not an improvement.
    assert decision.delta_ic > 3.0 * decision.delta_se
    assert decision.subperiod_wins == 1
    assert decision.promoted is False
    assert "only 1/4 sub-periods won" in decision.reason


def test_gate_refuses_an_undefined_or_short_comparison():
    base = pd.Series([0.01, 0.02, 0.03, 0.04])
    flat = base + 0.01
    with pytest.raises(ValueError):
        promotion_gate(base, flat, horizon=1)  # constant difference, no dispersion
    with pytest.raises(ValueError):
        promotion_gate(base, base, horizon=0)
    with pytest.raises(ValueError):
        promotion_gate(pd.Series([0.01, 0.02]), pd.Series([0.02, 0.03]), horizon=1)


# ----------------------------------------------------------------------
# acceptance: the holdout opens once
# ----------------------------------------------------------------------
def test_holdout_opens_once_and_records_its_hash(tmp_path):
    dates = pd.bdate_range("2025-01-01", periods=30)
    path = tmp_path / "holdout.json"
    holdout = LockedHoldout(path, dates)

    assert holdout.is_open is False
    with pytest.raises(HoldoutLocked):
        holdout.dates()
    assert holdout.n_dates == 30

    opened = holdout.open(reason="stage 5 acceptance test")
    assert list(opened) == list(dates)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["holdout_hash"] == holdout.holdout_hash
    assert record["n_dates"] == 30
    assert record["first_date"] == "2025-01-01"
    assert record["reason"] == "stage 5 acceptance test"
    assert record["opened_at"]
    assert holdout.is_open is True
    assert list(holdout.dates()) == list(dates)

    # A second opening is refused, including from a fresh object on the record.
    with pytest.raises(HoldoutAlreadyOpened):
        holdout.open(reason="second look")
    with pytest.raises(HoldoutAlreadyOpened):
        LockedHoldout(path, dates).open()
    assert json.loads(path.read_text(encoding="utf-8"))["reason"] == (
        "stage 5 acceptance test"
    )

    # A record written for a different date set does not unlock this one.
    other = LockedHoldout(path, dates[-5:])
    with pytest.raises(RuntimeError):
        other.record()


# ----------------------------------------------------------------------
# acceptance: the ledger is append-only
# ----------------------------------------------------------------------
def test_ledger_records_trials_and_rejects_edits(tmp_path):
    path = tmp_path / "trials.jsonl"
    ledger = TrialLedger(path)
    for index in range(3):
        ledger.record(
            f"trial-{index}",
            {"alpha": 1.0 + index, "features": ["momentum", "volatility"]},
            [f"fold{fold}" for fold in range(4)],
            {"mean_ic": 0.01 * index},
        )

    assert len(ledger) == 3
    assert ledger.remaining == float("inf")
    assert ledger.verify() is True
    assert len(set(ledger.config_hashes())) == 3

    reopened = TrialLedger(path)
    assert len(reopened) == 3
    assert reopened.trials()[2]["seq"] == 2
    assert reopened.config_hashes() == ledger.config_hashes()

    # A repeated id is a re-run, and re-runs count towards the search.
    with pytest.raises(LedgerIntegrityError):
        reopened.record("trial-1", {"alpha": 9.0}, [], {})

    # Editing a stored score breaks the hash of that record and the chain.
    lines = path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["scores"]["mean_ic"] = 0.99
    lines[1] = json.dumps(tampered, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        TrialLedger(path)


def test_ledger_stops_at_the_declared_budget(tmp_path):
    ledger = TrialLedger(tmp_path / "budget.jsonl", budget=20)
    for index in range(20):
        ledger.record(f"t{index}", {"seed": index}, [], {"mean_ic": 0.0})

    assert ledger.remaining == 0.0
    with pytest.raises(BudgetExhausted):
        ledger.record("t20", {"seed": 20}, [], {"mean_ic": 0.0})
    # Reopening keeps the budget: the limit is a property of the ledger.
    assert TrialLedger(tmp_path / "budget.jsonl", budget=20).remaining == 0.0
    with pytest.raises(ValueError):
        TrialLedger(tmp_path / "x.jsonl", budget=-1)


# ----------------------------------------------------------------------
# fold safety and metrics
# ----------------------------------------------------------------------
def test_models_refuse_to_fit_outside_a_fold(linear_panel):
    momentum = linear_panel.rolling(10, min_periods=10).sum().shift(1)
    design = stack_panels({"momentum": momentum})
    labels = stack_panels({"y": forward_returns(linear_panel, HORIZON)})["y"]
    split = PurgedWalkForward(
        linear_panel.index, horizon=HORIZON, n_folds=4, test_size=20
    )
    guard = split.folds[0].guard

    with pytest.raises(FoldViolationError):
        RidgeBaseline().fit(design, labels, guard)  # spans the test window
    with pytest.raises(FoldViolationError):
        RidgeBaseline().fit(design, labels, None)  # no provenance at all

    train = fold_rows(design, guard, "train")
    model = RidgeBaseline().fit(train, labels.loc[train.index], guard)
    assert model.fitted_ is True
    assert model.fold_id_ == guard.fold_id
    assert model.n_rows_in_ > 0
    assert model.provenance()["fold_id"] == guard.fold_id

    with pytest.raises(ValueError):
        fold_rows(design, guard, "both")


def test_perfect_predictions_score_a_unit_ic(linear_panel):
    target = forward_returns(linear_panel, HORIZON)
    dates = target.index[-45:-HORIZON]
    perfect = target.loc[dates]

    score = score_predictions(perfect, target, fold_id=0, cost_bps=0.0)
    assert score.mean_ic == pytest.approx(1.0, abs=1e-9)
    assert score.spread > 0.0
    assert score.n_dates == len(dates)

    rng = np.random.default_rng(0)
    noise = pd.DataFrame(
        rng.standard_normal(perfect.shape), index=dates, columns=perfect.columns
    )
    assert abs(score_predictions(noise, target, fold_id=0).mean_ic) < 0.1

    pooled = ModelScore("perfect", (score,), horizon=HORIZON)
    assert pooled.n_eff == pytest.approx(len(dates) / HORIZON)
    assert pooled.significance().mean_ic == pytest.approx(1.0, abs=1e-9)
