"""Stage 4 acceptance tests: purged validation, standing diagnostics, audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpharig.data.universe import PointInTimeUniverse
from alpharig.features.fold import FoldViolationError
from alpharig.features.transforms import FeaturePipeline, Winsorizer
from alpharig.labels import cross_sectional_ic, forward_returns
from alpharig.stats import effective_sample_size
from alpharig.validation import (
    STAGE_ORDER,
    Audit,
    PurgedWalkForward,
    date_grouped_split,
    expected_max_ic,
    label_end_index,
    label_overlap,
    lookback_window,
    null_ic_se,
    purge_fold,
    random_row_split,
    row_vs_date_gap,
    shared_days,
    shuffled_label_null,
    significance,
)

DATES = pd.bdate_range("2020-01-01", periods=500)


# ----------------------------------------------------------------------
# purge and embargo arithmetic
# ----------------------------------------------------------------------
def test_purge_and_embargo_around_a_ten_day_label():
    fold = purge_fold(DATES, DATES[200:231], horizon=10, embargo=10)

    # A row at 195 is labelled over 196..205, which reaches six days into the
    # test block 200..230.
    assert DATES[195] in fold.purged
    assert DATES[199] in fold.purged
    assert DATES[190] in fold.purged
    # 189 is labelled over 190..199: clean.
    assert DATES[189] in fold.train_dates
    assert DATES[189] not in fold.purged

    # The embargo is a separate, purely time-based buffer.
    assert list(fold.embargoed) == list(DATES[231:241])
    assert fold.train_dates[fold.train_dates > DATES[230]][0] == DATES[241]

    assert fold.test_dates[0] == DATES[200]
    assert fold.test_dates[-1] == DATES[230]
    assert fold.horizon == 10 and fold.embargo == 10
    assert fold.n_lost == 10 + 10


def test_five_folds_lose_twenty_percent_of_the_calendar():
    split = PurgedWalkForward(DATES, horizon=10, embargo=10, n_folds=5, test_size=1)
    summary = split.summary()

    assert len(summary) == 5
    assert list(summary["n_lost"]) == [20, 20, 20, 20, 20]
    assert int(summary["n_lost"].sum()) == 100
    assert float(summary["n_lost"].sum()) / len(DATES) == pytest.approx(0.20)
    # Test dates, training dates and lost dates account for the whole calendar.
    for _, row in summary.iterrows():
        assert row["n_test"] + row["n_train"] + row["n_lost"] == len(DATES)
    # Every fold's guard refuses the other side of the split.
    for fold in split:
        assert not len(fold.train_dates.intersection(fold.test_dates))


def test_feature_lookback_purges_rows_that_reach_into_the_fold():
    window = lookback_window(DATES, DATES[205], 60)
    assert window == (DATES[146], DATES[205])
    assert shared_days(DATES, window, (DATES[200], DATES[230])) == 6

    long_lookback = purge_fold(
        DATES, DATES[200:231], horizon=10, embargo=10, feature_lookback=60
    )
    # With a 60-day lookback the embargo alone is not enough: a row at 250 was
    # computed from 191..250, which contains the whole test block.
    assert DATES[250] in long_lookback.lookback_blocked
    assert DATES[289] in long_lookback.lookback_blocked
    assert DATES[290] in long_lookback.train_dates

    short_lookback = purge_fold(
        DATES, DATES[200:231], horizon=10, embargo=10, feature_lookback=10
    )
    assert len(short_lookback.lookback_blocked) == 0
    assert DATES[250] in short_lookback.train_dates


def test_label_end_and_split_validation():
    assert list(label_end_index(5, 2)) == [2, 3, 4, -1, -1]

    with pytest.raises(ValueError):
        purge_fold(DATES, DATES[200:231], horizon=0)
    with pytest.raises(ValueError):
        purge_fold(DATES, [DATES[200], DATES[202]], horizon=5)
    with pytest.raises(ValueError):
        purge_fold(DATES, DATES[200:231], horizon=5, embargo=-1)
    with pytest.raises(ValueError):
        PurgedWalkForward(DATES, horizon=5, n_folds=50, test_size=100)
    with pytest.raises(ValueError):
        PurgedWalkForward([DATES[0], DATES[0]], horizon=5)


# ----------------------------------------------------------------------
# standing diagnostics
# ----------------------------------------------------------------------
def test_null_sample_size_and_deflation_numbers():
    n_eff = effective_sample_size(60, 2000, 0.30)
    assert round(n_eff) == 200
    assert n_eff == pytest.approx(199.767, abs=1e-3)

    se = null_ic_se(60)
    assert se == pytest.approx(0.1291, abs=1e-4)
    assert se == pytest.approx(1.0 / np.sqrt(60))

    gap = row_vs_date_gap(60 * 2000, 60)
    assert gap["row_se"] == pytest.approx(1.0 / np.sqrt(120_000))
    assert gap["inflation"] == pytest.approx(44.72, abs=0.01)
    assert gap["inflation"] == pytest.approx(np.sqrt(2000))
    assert gap["inflation"] == pytest.approx(se / gap["row_se"], rel=1e-9)

    with pytest.raises(ValueError):
        null_ic_se(0)
    with pytest.raises(ValueError):
        row_vs_date_gap(0, 10)


def _best_of_noise(
    n_trials: int = 150, n_dates: int = 60, seed: int = 21, reps: int = 12
) -> float:
    """Average best |mean IC| over ``reps`` searches of ``n_trials`` noise signals.

    The declared null treats each date as one independent bet, so a per-date IC
    is drawn with unit standard deviation.
    """
    rng = np.random.default_rng(seed)
    maxima = np.abs(rng.standard_normal((reps, n_trials, n_dates)).mean(axis=2)).max(axis=1)
    return float(maxima.mean())


def test_best_of_150_noise_signals_reaches_point_four():
    analytic = expected_max_ic(150, 60)
    assert analytic == pytest.approx(0.4087, abs=1e-3)
    se = null_ic_se(60)

    # A two-name cross-section is exactly the "one bet per date" case: the
    # scorer returns +-1 on every date, which is where SE = 1/sqrt(T) comes
    # from.
    returns, _ = _audit_panel()
    two = returns.iloc[:, :2]
    ic_two = cross_sectional_ic(two, forward_returns(two, 1), min_names=2)
    assert set(np.unique(np.round(ic_two.dropna(), 9))) <= {-1.0, 1.0}
    assert float(ic_two.std(ddof=1)) == pytest.approx(1.0, abs=0.1)

    best = _best_of_noise()
    # sqrt(2 ln 150) is the leading-order ceiling: 3.17 SE. The realised best of
    # 150 is about 2.5 SE, i.e. inside the band but well under it.
    assert 2.2 * se < best < analytic
    assert best == pytest.approx(analytic, abs=0.10)


def test_shuffled_labels_give_a_null_centred_on_zero():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2021-01-01", periods=150)
    names = [f"T{i:02d}" for i in range(60)]
    signal = pd.DataFrame(rng.standard_normal((150, 60)), index=dates, columns=names)
    returns = pd.DataFrame(
        0.02 * rng.standard_normal((150, 60))
        + 0.02 * signal.to_numpy() * 0.1,
        index=dates,
        columns=names,
    )

    null = shuffled_label_null(signal, returns, horizon=5, n_shuffles=30, seed=1)

    assert len(null) == 30
    assert abs(float(null.mean())) < 0.03
    assert abs(float(null.max())) < 0.06


def test_significance_deflates_the_naive_t_by_sqrt_h():
    pattern = np.tile([-1.5, -0.5, 0.5, 1.5], 15).astype(float)
    ic = pd.Series(0.04 + 0.1 * pattern / pattern.std(ddof=1))
    assert float(ic.std(ddof=1)) == pytest.approx(0.1)
    stats = significance(ic, horizon=10)

    assert stats.n_dates == 60
    assert stats.mean_ic == pytest.approx(0.04)
    assert stats.naive_t == pytest.approx(3.0984, abs=1e-3)
    assert stats.corrected_t == pytest.approx(0.9798, abs=1e-3)
    assert stats.corrected_t == pytest.approx(stats.naive_t / np.sqrt(10))
    assert stats.n_eff == pytest.approx(6.0)
    assert "corrected t" in stats.describe()


def test_random_row_splits_share_label_windows_and_purged_ones_do_not():
    train, test = random_row_split(DATES, test_fraction=0.5, seed=3)
    random_overlap = label_overlap(DATES, train, test, horizon=10)
    assert random_overlap["max_shared_days"] == 9
    assert random_overlap["share"] > 0.9

    fold = purge_fold(DATES, DATES[200:231], horizon=10, embargo=10)
    purged_overlap = label_overlap(DATES, fold.train_dates, fold.test_dates, horizon=10)
    assert purged_overlap["max_shared_days"] == 0.0
    assert purged_overlap["share"] == 0.0

    grouped_train, grouped_test = date_grouped_split(DATES, 0.2)
    assert len(grouped_test) == 100
    assert grouped_train[-1] < grouped_test[0]


# ----------------------------------------------------------------------
# audit
# ----------------------------------------------------------------------
def _audit_panel(
    n_dates: int = 260, n_names: int = 50, seed: int = 12
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns and a causal momentum feature on the same calendar."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    names = [f"T{i:02d}" for i in range(n_names)]
    returns = pd.DataFrame(
        0.01 * rng.standard_normal((n_dates, n_names)), index=dates, columns=names
    )
    momentum = returns.rolling(20, min_periods=10).sum().shift(1)
    return returns, momentum


def test_canary_is_detected_and_a_clean_signal_is_not_flagged():
    returns, momentum = _audit_panel()

    audit = Audit("canary probe")
    canary = audit.canary(returns)
    assert canary.ok is True
    assert "1.0000" in canary.detail
    assert audit.report().verdict == "PASS"

    # A causal signal on random returns must not trip the plausibility bound.
    audit = Audit("clean signal")
    target = forward_returns(returns, 5)
    ic = momentum.rank(axis=1).corrwith(target.rank(axis=1), axis=1).dropna()
    plausibility = audit.plausibility(ic, n_trials=1)
    assert plausibility.ok is True
    assert audit.report().verdict == "PASS"

    # A feature that is the realised forward return is the classic "too good"
    # result, and the plausibility bound has to reject it.
    leaked = Audit("leaky signal")
    leaky_feature = returns.rolling(5).sum().shift(-5)
    leaked_ic = leaky_feature.rank(axis=1).corrwith(target.rank(axis=1), axis=1).dropna()
    assert float(leaked_ic.mean()) > 0.9
    assert leaked.plausibility(leaked_ic, n_trials=1).ok is False
    assert leaked.report().verdict == "FAIL"


class _FullPanelScaler:
    """Fits on every row it is handed — the mistake the audit exists to catch."""

    name = "full_panel_scaler"

    def fit(self, frame: pd.DataFrame):  # noqa: ANN201 - test double
        self.mean_ = frame.mean(axis=0)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame - self.mean_


def test_scaler_fitted_before_the_split_is_flagged():
    returns, momentum = _audit_panel()
    split = PurgedWalkForward(
        momentum.index, horizon=5, embargo=5, n_folds=5, test_size=10
    )
    fold = split.folds[-1].guard

    clean = FeaturePipeline([Winsorizer(0.01, 0.99)], name="clean")
    clean.fit(momentum, fold)
    audit = Audit("clean")
    assert audit.fit_inside_fold(clean.transforms, momentum, fold).ok is True
    assert audit.report().verdict == "PASS"

    # The guard rejects the fit a leaky run would have made.
    with pytest.raises(FoldViolationError):
        Winsorizer().fit(momentum, fold)

    # A scaler that never saw the guard carries no fold provenance, and its
    # statistics are computed over test dates as well as training dates.
    leaky = _FullPanelScaler().fit(momentum)
    train_only = momentum.loc[fold.train_dates].mean(axis=0)
    assert not np.allclose(leaky.mean_.to_numpy(), train_only.to_numpy())

    flagged = Audit("leaky")
    finding = flagged.fit_inside_fold([leaky], momentum, fold)
    assert finding.ok is False
    assert "provenance" in finding.detail
    assert flagged.report().verdict == "FAIL"


def test_stage_order_and_universe_point_in_time(panel):
    audit = Audit("ordering")
    assert audit.stage_order(("data", "features", "labels", "validation")).ok is True
    assert audit.stage_order(("labels", "features")).ok is False
    assert audit.stage_order(("data", "magic")).ok is False
    assert STAGE_ORDER[0] == "data"

    universe = panel.universe()
    dates = panel.calendar.dates
    honest = Audit("pit")
    assert honest.universe_point_in_time(universe, dates).ok is True

    class PeekingUniverse(PointInTimeUniverse):
        """Ignores ``as_of`` and answers with the final listing state."""

        def members(self, as_of: object):  # noqa: ANN201 - test double
            return super().members(self.membership_frame()["start_date"].max())

    peeking = PeekingUniverse(
        panel.membership, panel.prices, panel.restrictions, universe.rules
    )
    suspect = Audit("pit-peek")
    assert suspect.universe_point_in_time(peeking, dates).ok is False
    assert suspect.report().verdict == "FAIL"
