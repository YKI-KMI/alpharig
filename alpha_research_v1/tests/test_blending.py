"""Stage 6 acceptance tests: blending, orthogonalisation, regimes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpharig.labels import cross_sectional_ic
from alpharig.selection import (
    TwoStateHmm,
    effective_signals,
    equal_weight_blend,
    expected_blend_ic,
    family_blend,
    family_weights,
    hysteresis,
    kmeans_regime,
    sequential_orthogonalise,
    summarise_regime,
    switching_decision,
    symmetric_orthogonalise,
    threshold_regime,
)
from alpharig.validation import Audit

DATES = pd.bdate_range("2018-01-01", periods=400)
NAMES = [f"N{index:03d}" for index in range(100)]
FAMILIES = {
    "mom_a": "momentum",
    "mom_b": "momentum",
    "mom_c": "momentum",
    "value": "fundamental",
    "carry": "fundamental",
}


def _factor(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """A cross-sectionally standardised random factor."""
    values = rng.standard_normal(shape)
    values -= values.mean(axis=1, keepdims=True)
    return values / values.std(axis=1, keepdims=True)


def _clone_panel(
    seed: int = 11,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Three clones of one factor, two independent signals, and the label.

    The forward return loads equally on all three factors, so the ideal blend
    weights them equally — which the naive equal-weight blend over five signals
    does not, because it gives the cloned factor three fifths of the weight.
    """
    rng = np.random.default_rng(seed)
    shape = (len(DATES), len(NAMES))
    first, second, third = (_factor(rng, shape) for _ in range(3))
    forward = 0.02 * (first + second + third) / np.sqrt(3.0)
    values = {
        "mom_a": first + 0.05 * rng.standard_normal(shape),
        "mom_b": 0.995 * first + 0.03 * rng.standard_normal(shape),
        "mom_c": 0.99 * first + 0.04 * rng.standard_normal(shape),
        "value": second + 0.05 * rng.standard_normal(shape),
        "carry": third + 0.05 * rng.standard_normal(shape),
    }
    signals = {
        name: pd.DataFrame(panel, index=DATES, columns=NAMES)
        for name, panel in values.items()
    }
    return signals, pd.DataFrame(forward, index=DATES, columns=NAMES)


def _sd(frame: pd.DataFrame) -> float:
    """Standard deviation of the finite values of a panel."""
    return float(np.nanstd(frame.to_numpy(dtype=float)))


# ----------------------------------------------------------------------
# acceptance: effective breadth
# ----------------------------------------------------------------------
def test_eight_signals_are_worth_five_point_nine():
    assert effective_signals(8, 0.05) == pytest.approx(5.9259, abs=1e-4)
    assert expected_blend_ic(0.025, 8, 0.05) == pytest.approx(0.0609, abs=1e-4)
    assert expected_blend_ic(0.025, 8, 0.2) == pytest.approx(0.0456, abs=1e-4)
    assert effective_signals(8, 0.2) == pytest.approx(3.3333, abs=1e-4)

    # No correlation: the full sqrt(n) gain, and one signal is unchanged.
    assert expected_blend_ic(0.025, 8, 0.0) == pytest.approx(0.025 * np.sqrt(8))
    assert expected_blend_ic(0.025, 1, 0.5) == pytest.approx(0.025)
    # Perfect correlation is worth nothing extra and is refused as a domain.
    with pytest.raises(ValueError):
        effective_signals(8, 1.0)
    with pytest.raises(ValueError):
        effective_signals(0, 0.1)


# ----------------------------------------------------------------------
# acceptance: a cloned family gets its independent share
# ----------------------------------------------------------------------
def test_three_clones_get_one_family_weight_not_three():
    signals, forward = _clone_panel()
    clones = {name: signals[name] for name in ("mom_a", "mom_b", "mom_c")}
    shared = np.corrcoef(
        clones["mom_a"].to_numpy(dtype=float).ravel(),
        clones["mom_b"].to_numpy(dtype=float).ravel(),
    )[0, 1]
    assert shared > 0.99

    weights = family_weights(FAMILIES)
    assert weights == {"fundamental": 0.5, "momentum": 0.5}
    # Naive equal weight gives each clone 1/5; the family is worth 1/2 in total,
    # so each clone is worth 1/6 and cannot outvote the other family.
    assert weights["momentum"] / 3 == pytest.approx(1 / 6)
    assert 1 / 5 > weights["momentum"] / 3

    naive = equal_weight_blend(signals)
    hierarchical = family_blend(signals, FAMILIES)
    ic_naive = float(cross_sectional_ic(naive, forward).mean())
    ic_family = float(cross_sectional_ic(hierarchical, forward).mean())
    assert ic_family > ic_naive + 0.05

    with pytest.raises(ValueError):
        family_blend(signals, {"mom_a": "momentum"})


# ----------------------------------------------------------------------
# acceptance: orthogonalisation
# ----------------------------------------------------------------------
def test_sequential_orthogonalisation_collapses_the_clones():
    signals, _ = _clone_panel()
    clones = {name: signals[name] for name in ("mom_a", "mom_b", "mom_c")}
    residuals = sequential_orthogonalise(clones)
    original = {name: _sd(panel) for name, panel in clones.items()}

    # The first member keeps its variance; the copies keep almost none.
    assert _sd(residuals["mom_a"]) == pytest.approx(original["mom_a"], rel=0.02)
    assert _sd(residuals["mom_b"]) < 0.10 * original["mom_b"]
    assert _sd(residuals["mom_c"]) < 0.10 * original["mom_c"]


def test_symmetric_orthogonalisation_leaves_only_the_idiosyncratic_part():
    signals, _ = _clone_panel()
    clones = {name: signals[name] for name in ("mom_a", "mom_b", "mom_c")}
    residuals = symmetric_orthogonalise(clones)

    ratios = {
        name: _sd(residuals[name]) / _sd(clones[name]) for name in clones
    }
    assert all(value < 0.10 for value in ratios.values())
    # Order-free: every member loses the shared factor by a similar amount.
    assert max(ratios.values()) < 2.5 * min(ratios.values())


# ----------------------------------------------------------------------
# acceptance: regimes
# ----------------------------------------------------------------------
def test_a_median_hovering_series_flips_about_half_the_days():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2020-01-01", periods=1000)
    values = pd.Series(rng.standard_normal(1000), index=dates)

    summary = summarise_regime(threshold_regime(values), name="threshold")
    assert summary.flip_rate == pytest.approx(0.5, abs=0.05)
    assert summary.expected_duration == pytest.approx(2.0, abs=0.2)
    assert summary.implied_switching_cost_bps > 1000.0

    smoothed = summarise_regime(threshold_regime(values, window=5))
    assert smoothed.flip_rate < summary.flip_rate


def test_hmm_persistent_states_flip_two_percent_of_days():
    rng = np.random.default_rng(3)
    n_dates = 2000
    state = np.zeros(n_dates, dtype=int)
    for position in range(1, n_dates):
        state[position] = (
            state[position - 1] if rng.random() < 0.98 else 1 - state[position - 1]
        )
    observations = np.where(state == 1, 0.03, 0.01) * rng.standard_normal(n_dates)

    hmm = TwoStateHmm().fit(observations)
    assert hmm.variances[0] < hmm.variances[1]
    assert np.sqrt(hmm.variances[1] / hmm.variances[0]) == pytest.approx(3.0, abs=0.6)

    probability = hmm.filter(observations)
    labels = hysteresis(probability, enter=0.7, exit=0.3)
    summary = summarise_regime(labels, name="hmm")

    assert summary.flip_rate == pytest.approx(0.02, abs=0.015)
    assert summary.expected_duration == pytest.approx(50.0, rel=0.5)
    assert float((labels.to_numpy() == state).mean()) > 0.9


def test_kmeans_regime_orders_its_states_by_level():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2021-01-01", periods=400)
    level = np.where(rng.random(400) < 0.5, 0.01, 0.05)
    values = pd.Series(level * np.abs(rng.standard_normal(400)), index=dates)

    labels = kmeans_regime(values, window=100, refit_every=10)
    assert int(labels.isna().sum()) == 99
    clean = labels.dropna()
    assert set(clean.unique()) == {0.0, 1.0}
    low = values.loc[clean[clean == 0].index]
    high = values.loc[clean[clean == 1].index]
    assert low.mean() < high.mean()


def test_three_crisis_episodes_refuse_a_hard_switch():
    dates = pd.bdate_range("2020-01-01", periods=300)
    labels = pd.Series(0.0, index=dates)
    for start in (40, 120, 200):
        labels.iloc[start : start + 20] = 1.0

    summary = summarise_regime(labels, name="crisis", cost_bps_per_switch=10.0)
    assert summary.episodes == 3
    assert summary.flips == 6
    assert summary.flip_rate == pytest.approx(6 / 299)
    assert summary.expected_duration == pytest.approx(299 / 6)
    assert summary.implied_switching_cost_bps == pytest.approx((6 / 299) * 252 * 10.0)
    assert "3 episodes" in summary.describe()

    decision = switching_decision(summary, minimum_episodes=8)
    assert decision.allowed is False
    assert decision.mode == "soft"
    assert "hard switching refused" in decision.reason
    assert "3 independent episodes" in decision.reason

    enough = pd.Series(0.0, index=dates)
    for start in range(10, 290, 30):
        enough.iloc[start : start + 10] = 1.0
    allowed = switching_decision(summarise_regime(enough), minimum_episodes=8)
    assert allowed.allowed is True
    assert allowed.mode == "hard"

    with pytest.raises(ValueError):
        switching_decision(summary, minimum_episodes=0)
    with pytest.raises(ValueError):
        summarise_regime(pd.Series([0.0, 2.0]))


# ----------------------------------------------------------------------
# acceptance: the audit rejects a centred regime label
# ----------------------------------------------------------------------
def test_centred_regime_labels_are_rejected_by_the_audit():
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2020-01-01", periods=300)
    series = pd.Series(rng.standard_normal(300).cumsum(), index=dates)

    honest = Audit("causal regimes")
    causal = honest.regime_causality(
        lambda values: threshold_regime(values, window=10), series
    )
    assert causal.ok is True
    assert "unchanged" in causal.detail
    assert honest.report().verdict == "PASS"

    # A trailing-window cluster fit is causal too: the label at t only uses the
    # window that ends at t.
    trailing = Audit("kmeans regimes")
    kmeans = trailing.regime_causality(
        lambda values: kmeans_regime(values, window=100, refit_every=10), series
    )
    assert kmeans.ok is True

    leaky = Audit("centred regimes")
    centred = leaky.regime_causality(
        lambda values: threshold_regime(values, window=10, center=True), series
    )
    assert centred.ok is False
    assert "from the future" in centred.detail
    assert leaky.report().verdict == "FAIL"


def test_hysteresis_needs_ordered_thresholds():
    probability = pd.Series([0.1, 0.5, 0.7, 0.5, 0.45, 0.35, 0.2])
    labels = hysteresis(probability, enter=0.6, exit=0.4)
    assert labels.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        hysteresis(probability, enter=0.4, exit=0.6)
