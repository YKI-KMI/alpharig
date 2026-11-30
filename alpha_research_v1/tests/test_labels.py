"""Stage 3 acceptance tests: labels, overlap accounting and horizon scan."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpharig.features.registry import SIGNALS
from alpharig.labels import (
    DEFAULT_HORIZONS,
    TARGETS,
    LabelDiagnostics,
    TargetCompatibilityError,
    TargetSpec,
    binary_median,
    build_target,
    excess_returns,
    forward_returns,
    huber_weights,
    label_windows,
    non_overlapping,
    ordinal_target,
    rank_target,
    residual_target,
    scaled_volatility,
    scan_horizons,
    squared_share,
    uniqueness_weights,
    winsorise_cross_section,
)

RETURNS = pd.Series({"A": 8.0, "B": 1.0, "C": -2.0, "D": 3.0, "E": -6.0})


def _row(values: dict[str, float], date: str = "2024-01-02") -> pd.DataFrame:
    """One dated cross-section, columns in insertion order."""
    return pd.DataFrame([values], index=[pd.Timestamp(date)])


# ----------------------------------------------------------------------
# label arithmetic
# ----------------------------------------------------------------------
def test_forward_returns_cover_the_next_horizon_periods():
    dates = pd.bdate_range("2023-01-02", periods=5)
    returns = pd.DataFrame({"A": [0.10, 0.20, 0.30, 0.40, 0.50]}, index=dates)

    forward = forward_returns(returns, 2)

    assert forward["A"].iloc[0] == pytest.approx(1.20 * 1.30 - 1.0)
    assert forward["A"].iloc[1] == pytest.approx(1.30 * 1.40 - 1.0)
    assert forward["A"].iloc[-2:].isna().all()
    with pytest.raises(ValueError):
        forward_returns(returns, 0)


def test_rank_and_binary_examples():
    labels = _row(RETURNS.to_dict())

    ranks = rank_target(labels, "ordinal").iloc[0]
    assert ranks.to_dict() == {"A": 1.0, "B": 3.0, "C": 4.0, "D": 2.0, "E": 5.0}
    assert labels.iloc[0].median() == 1.0

    flags = binary_median(labels).iloc[0]
    assert flags.to_dict() == {"A": 1.0, "B": 0.0, "C": 0.0, "D": 1.0, "E": 0.0}

    quintiles = ordinal_target(labels, 5).iloc[0]
    assert quintiles.to_dict() == ranks.to_dict()

    uniform = rank_target(labels, "uniform").iloc[0]
    assert uniform["A"] == pytest.approx(1.0)
    assert uniform["E"] == pytest.approx(0.2)

    gaussian = rank_target(labels, "gaussian").iloc[0]
    assert gaussian["A"] > 0 > gaussian["E"]
    assert float(gaussian.mean()) == pytest.approx(0.0, abs=1e-12)


def test_a_constant_added_to_one_date_leaves_its_rank_targets_unchanged():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2023-01-02", periods=40)
    names = [f"T{i:02d}" for i in range(12)]
    returns = pd.DataFrame(rng.normal(0.0, 0.01, (40, 12)), index=dates, columns=names)
    shifted = returns.copy()
    shifted.loc[dates[10], :] += 0.05

    for spec in (
        TargetSpec("rank_1d", "rank", horizon=1, output="uniform", winsorize=None),
        TargetSpec("binary_1d", "binary_median", horizon=1, winsorize=None),
    ):
        base = build_target(spec, returns).values
        bumped = build_target(spec, shifted).values
        pd.testing.assert_frame_equal(base, bumped)


def test_one_outlier_carries_56_percent_of_the_squared_variation():
    share = squared_share(RETURNS)

    assert share["A"] == pytest.approx(64.0 / 114.0)
    assert float(share.max()) == pytest.approx(0.5614, abs=1e-4)
    assert float(share.sum()) == pytest.approx(1.0)

    panel_share = squared_share(_row(RETURNS.to_dict()))
    assert panel_share.loc[pd.Timestamp("2024-01-02"), "A"] == pytest.approx(64.0 / 114.0)


def test_label_windows_and_non_overlapping_sampling():
    dates = pd.bdate_range("2023-01-02", periods=10)

    windows = label_windows(dates, 3)
    assert windows.loc[dates[0], "label_start"] == dates[1]
    assert windows.loc[dates[0], "label_end"] == dates[3]
    assert windows["label_start"].isna().sum() == 1
    assert windows["label_end"].isna().sum() == 3

    frame = pd.DataFrame({"x": range(10)}, index=dates)
    assert list(non_overlapping(frame, 3).index) == list(dates[::3])
    with pytest.raises(ValueError):
        non_overlapping(frame, 3, offset=3)
    with pytest.raises(ValueError):
        label_windows(dates, 0)


# ----------------------------------------------------------------------
# overlap accounting
# ----------------------------------------------------------------------
def test_overlap_accounting_numbers():
    diag = LabelDiagnostics.from_counts(1250, 20)
    assert diag.n_eff == pytest.approx(62.5)
    assert diag.overconfidence == pytest.approx(4.4721, abs=1e-4)
    assert diag.corrected_t(4.4721) == pytest.approx(1.0, abs=1e-4)

    tight = LabelDiagnostics.from_counts(1500, 15)
    assert tight.n_eff == pytest.approx(100.0)
    assert tight.corrected_t(3.0) == pytest.approx(0.7746, abs=1e-4)
    assert "h=15" in tight.describe()

    with pytest.raises(ValueError):
        LabelDiagnostics.from_counts(10, 0)


def test_uniqueness_weights_average_one_over_concurrency():
    dates = pd.bdate_range("2023-01-02", periods=12)

    single = uniqueness_weights(label_windows(dates, 1))
    assert list(single.dropna().index) == list(dates[:-1])
    assert single.iloc[:-1].eq(1.0).all()
    assert single.isna().sum() == 1

    # h=3: concurrency is 1, 2, then three windows deep in the middle and 2, 1
    # at the end, so the edge rows average 1/1, 1/2, 1/3 (11/18), the next row
    # 1/2, 1/3, 1/3 (7/18) and the interior rows exactly 1/3.
    triple = uniqueness_weights(label_windows(dates, 3))
    expected = [11 / 18, 7 / 18, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 7 / 18, 11 / 18]
    assert list(triple.dropna().to_numpy()) == pytest.approx(expected, abs=1e-12)
    assert float(triple.mean()) == pytest.approx(11 / 27, abs=1e-12)
    assert triple.isna().sum() == 3


def test_label_set_reports_overlap_adjusted_counts():
    rng = np.random.default_rng(9)
    dates = pd.bdate_range("2023-01-02", periods=30)
    returns = pd.DataFrame(
        rng.normal(0.0, 0.01, (30, 8)), index=dates, columns=[f"T{i}" for i in range(8)]
    )
    labels = build_target(TargetSpec("raw_5d", "raw", 5), returns)

    assert labels.horizon == 5
    assert labels.n_observations == 8 * 25
    assert labels.n_eff == pytest.approx(labels.n_observations / 5.0)
    assert labels.diagnostics().mean_uniqueness == pytest.approx(0.36, abs=0.15)

    long = labels.to_long()
    assert list(long.columns) == ["date", "ticker", "value", "label_start", "label_end"]
    assert len(long) == labels.n_observations


# ----------------------------------------------------------------------
# causality and construction
# ----------------------------------------------------------------------
def test_volatility_scaling_uses_only_data_up_to_t():
    rng = np.random.default_rng(8)
    dates = pd.bdate_range("2022-01-03", periods=120)
    names = [f"T{i}" for i in range(15)]
    returns = pd.DataFrame(rng.normal(0.0, 0.01, (120, 15)), index=dates, columns=names)
    cut = dates[80]

    full_vol = scaled_volatility(returns, half_life=10)
    truncated_vol = scaled_volatility(returns.loc[:cut], half_life=10)
    pd.testing.assert_frame_equal(full_vol.loc[[cut]], truncated_vol.loc[[cut]])

    spec = TargetSpec("vol_5d", "vol_scaled", horizon=5, winsorize=None, vol_half_life=10)
    full = build_target(spec, returns).values
    truncated = build_target(spec, returns.loc[:cut]).values
    pd.testing.assert_frame_equal(full.loc[: dates[75]], truncated.loc[: dates[75]])


def test_excess_and_residual_targets_remove_cross_sectional_exposure():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2022-01-03", periods=30)
    names = [f"T{i}" for i in range(40)]
    returns = pd.DataFrame(rng.normal(0.0, 0.01, (30, 40)), index=dates, columns=names)

    excess = excess_returns(forward_returns(returns, 5))
    assert float(np.nanmax(np.abs(excess.mean(axis=1)))) < 1e-12

    size = pd.DataFrame(rng.standard_normal((30, 40)), index=dates, columns=names)
    noise = pd.DataFrame(rng.normal(0.0, 0.1, (30, 40)), index=dates, columns=names)
    residual = residual_target(2.0 * size + noise, {"size": size})
    correlation = residual.corrwith(size, axis=1)
    assert float(np.nanmax(np.abs(correlation))) < 1e-8
    assert residual.notna().to_numpy().all()

    with pytest.raises(ValueError):
        build_target(TargetSpec("resid", "residual", 1), returns)


def test_winsorising_and_huber_weights_limit_a_wild_label():
    frame = _row({**{f"T{i}": float(i) for i in range(9)}, "X": 100.0})
    clipped = winsorise_cross_section(frame, 0.05, 0.95)
    assert clipped["X"].iloc[0] < 100.0

    residual = _row({"A": 0.1, "B": 0.2, "C": 5.0})
    weights = huber_weights(residual, delta=1.345)
    assert weights["C"].iloc[0] < weights["A"].iloc[0]
    assert weights["A"].iloc[0] == pytest.approx(1.0)


# ----------------------------------------------------------------------
# compatibility
# ----------------------------------------------------------------------
def test_direction_targets_reject_magnitude_sizing():
    binary = TargetSpec("binary_5d", "binary_median", 5)
    assert binary.accepts("sign") and binary.accepts("rank")
    for mapper in ("zscore", "vol_scaled"):
        with pytest.raises(TargetCompatibilityError):
            binary.check_mapper(mapper)
    assert binary.check_mapper("sign") == "sign"

    magnitude = TargetSpec("raw_1d", "raw", 1)
    for mapper in ("zscore", "vol_scaled", "sign", "rank"):
        assert magnitude.accepts(mapper)
    with pytest.raises(ValueError):
        magnitude.check_mapper("decile")
    with pytest.raises(ValueError):
        TargetSpec("bad", "magic")

    assert len(TARGETS) >= 7
    assert "binary_5d" in TARGETS.names()


# ----------------------------------------------------------------------
# horizon scan
# ----------------------------------------------------------------------
def _planted_panel(
    n_dates: int = 200,
    n_names: int = 60,
    seed: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns that load on the signal exactly seven days ahead.

    Lags 1-6 carry nothing, lag 7 carries the signal, and lags 8-20 mean-revert,
    so the cumulative forward return peaks at a seven-day horizon and declines
    afterwards. That is the peak the scan has to find.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    names = [f"T{i:02d}" for i in range(n_names)]
    signal = pd.DataFrame(
        rng.standard_normal((n_dates, n_names)), index=dates, columns=names
    )
    loadings = np.zeros(20)
    loadings[6] = 0.05
    loadings[7:] = -0.0125
    values = signal.to_numpy()
    returns = rng.normal(scale=0.02, size=(n_dates, n_names))
    for lag, loading in enumerate(loadings, start=1):
        if loading == 0.0:
            continue
        returns[lag:] += loading * values[:-lag]
    return signal, pd.DataFrame(returns, index=dates, columns=names)


@pytest.fixture(scope="module")
def planted() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Signal and returns with a planted seven-day peak."""
    return _planted_panel()


def test_horizon_scan_recovers_the_planted_peak(planted):
    signal, returns = planted
    scan = scan_horizons(signal, returns, horizons=range(1, 21), name="planted")

    assert scan.peak_horizon == 7
    assert scan.recommended_horizon == pytest.approx(7.0, abs=1.0)
    assert scan.ic.loc[7] == scan.ic.max()
    assert scan.ic.loc[7] > scan.ic.loc[1]
    assert scan.ic.loc[7] > scan.ic.loc[20]

    table = scan.as_frame()
    peak_row = table.loc[table["horizon"] == 7].iloc[0]
    # Each horizon loses its own final h unscored dates: 200 - h.
    assert list(table["n_dates"]) == [200 - h for h in table["horizon"]]
    assert peak_row["n_dates"] == 193
    assert peak_row["n_eff"] == pytest.approx(193 / 7.0)
    assert scan.peak_n_dates == 193
    assert scan.peak_n_eff == pytest.approx(193 / 7.0)
    assert "recommended h=" in scan.describe()


def test_default_horizon_grid_covers_the_declared_periods(planted):
    signal, returns = planted
    scan = scan_horizons(signal, returns, name="planted")

    assert list(scan.ic.index) == list(DEFAULT_HORIZONS)
    assert list(scan.n_dates.index) == list(DEFAULT_HORIZONS)
    assert 1.0 <= scan.recommended_horizon <= 60.0
    with pytest.raises(ValueError):
        scan_horizons(signal, returns, horizons=(0, 5))
    with pytest.raises(ValueError):
        scan_horizons(signal, returns, horizons=(5,), min_dates=10_000)


def test_scan_is_stored_with_the_signal(planted):
    signal, returns = planted
    scan = scan_horizons(signal, returns, horizons=range(1, 21), name="short_term_reversal")

    spec = SIGNALS.record_horizon("short_term_reversal", scan)

    assert spec.peak_horizon == 7
    assert spec.recommended_horizon == pytest.approx(scan.recommended_horizon)
    table = SIGNALS.describe()
    row = table.loc[table["signal"] == "short_term_reversal"].iloc[0]
    assert row["peak_horizon"] == 7
    assert row["recommended_horizon"] == pytest.approx(scan.recommended_horizon)
