"""Stage 7 acceptance tests: positions, costs, capacity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpharig.labels import TARGETS, TargetCompatibilityError
from alpharig.portfolio import (
    CostModel,
    ScoreMapper,
    adv_limit,
    apply_band,
    backtest,
    band_trade,
    break_even_capacity,
    bucket_capacity,
    cap_to_adv,
    capacity_profit,
    cost_band,
    fused_ridge,
    holding_cost,
    profit_max_capacity,
    tune_turnover_penalty,
    vol_scaled_position,
)
from alpharig.validation import purge_fold

ONE_DATE = pd.DatetimeIndex(["2024-01-02"])


# ----------------------------------------------------------------------
# acceptance: the cap compresses the tail, not the middle
# ----------------------------------------------------------------------
def test_capped_mapping_compresses_the_extreme_but_not_the_middle():
    scores = pd.DataFrame([[2.1, 0.3, -0.2]], index=ONE_DATE, columns=["a", "b", "c"])
    raw = ScoreMapper(kind="zscore", min_names=2).apply(scores)
    capped = ScoreMapper(kind="zscore", clip=1.5, min_names=2).apply(scores)

    # Weights are proportional to the mapped score, so the top-to-middle ratio
    # is the ratio of the scores themselves: 2.1 / 0.3 = 7, and 1.5 / 0.3 = 5.
    assert raw["a"].iloc[0] / raw["b"].iloc[0] == pytest.approx(7.0)
    assert capped["a"].iloc[0] / capped["b"].iloc[0] == pytest.approx(5.0)

    # The cap moves weight *away* from the extreme and *into* the rest, but it
    # leaves the middle's relation to the bottom untouched: 0.3 / -0.2 = -1.5.
    assert capped["b"].iloc[0] / capped["c"].iloc[0] == pytest.approx(-1.5)
    assert capped["b"].iloc[0] > raw["b"].iloc[0]
    assert abs(capped["a"].iloc[0]) < abs(raw["a"].iloc[0])
    assert capped.abs().sum(axis=1).iloc[0] == pytest.approx(1.0)


def test_vol_scaled_position_spends_the_volatility_budget():
    notional = vol_scaled_position(score=1.5, capital=1e7, vol=0.30)
    assert notional == pytest.approx(1_000_000.0)
    # 10% of a 1 crore book at 30% volatility: 3% of annual volatility.
    assert notional / 1e7 == pytest.approx(0.10)
    assert notional / 1e7 * 0.30 == pytest.approx(0.03)
    # Half the volatility, twice the size for the same score.
    assert vol_scaled_position(1.5, 1e7, 0.15) == pytest.approx(2_000_000.0)
    # A clip stops a wild score from sizing the book on its own.
    assert vol_scaled_position(8.0, 1e7, 0.30, clip=1.5) == pytest.approx(1_000_000.0)

    with pytest.raises(ValueError):
        vol_scaled_position(1.5, 1e7, 0.0)
    with pytest.raises(ValueError):
        vol_scaled_position(1.5, -1.0, 0.30)


def test_a_single_extreme_name_in_a_ten_name_book_is_capped():
    names = [f"N{index}" for index in range(10)]
    scores = pd.DataFrame([[0.0] * 9 + [1.0]], index=ONE_DATE, columns=names)
    # Standardised across names, one name against nine identical ones reaches
    # sqrt(n - 1) in the limit and 2.846 at n = 10.
    centred = scores.sub(scores.mean(axis=1), axis=0)
    z = centred.div(scores.std(axis=1, ddof=1), axis=0)
    assert float(z.max(axis=1).iloc[0]) == pytest.approx(2.8458, abs=1e-3)

    raw = ScoreMapper(kind="zscore", gross=2.0, min_names=5).apply(z)
    capped = ScoreMapper(kind="zscore", clip=1.5, gross=2.0, min_names=5).apply(z)
    # Uncapped, the extreme name is the entire gross exposure: 2.846 / 5.692.
    assert float(raw["N9"].iloc[0]) == pytest.approx(1.0)
    assert float(capped["N9"].iloc[0]) == pytest.approx(0.6903, abs=1e-3)
    assert float(capped.abs().max().max()) < float(raw.abs().max().max())


# ----------------------------------------------------------------------
# acceptance: the no-trade band
# ----------------------------------------------------------------------
def test_band_prevents_trading_a_path_that_stays_inside_it():
    path = pd.Series([100.0, 103.0, 98.0, 101.0, 96.0, 99.0])
    held, trades = apply_band(path, initial=100.0, band=4.0)
    assert (trades == 0.0).all()
    assert (held == 100.0).all()

    # Without a band every date that differs from what is held trades; the
    # first date does not, because the book already sits at 100.
    _, unbanded = apply_band(path, initial=100.0, band=0.0)
    assert int((unbanded != 0.0).sum()) == 5

    # A steady drift eventually clears the band and is then followed at its edge.
    drift = pd.Series([100.0, 104.0, 108.0, 112.0, 116.0, 120.0])
    held_drift, trades_drift = apply_band(drift, initial=100.0, band=4.0)
    assert trades_drift.iloc[0] == 0.0
    assert int((trades_drift > 0.0).sum()) >= 1
    assert held_drift.iloc[-1] < drift.iloc[-1]


def test_band_edge_is_where_marginal_cost_meets_marginal_holding_cost():
    gap, curvature, cost = 60.0, 0.02, 0.40
    band = cost_band(cost, curvature)
    size = band_trade(gap, 0.0, band)
    assert band == pytest.approx(20.0)
    assert size == pytest.approx(40.0)

    # At the band edge the marginal holding saving equals the marginal cost of
    # trading one more unit.
    assert curvature * band == pytest.approx(cost)

    # And at that size the trade leaves the most money on the table: closing
    # only to the band edge saves 16, closing the whole gap saves 12.
    edge_saving = holding_cost(gap, curvature) - holding_cost(gap - size, curvature)
    full_saving = holding_cost(gap, curvature) - holding_cost(0.0, curvature)
    assert edge_saving - size * cost == pytest.approx(16.0)
    assert full_saving - gap * cost == pytest.approx(12.0)
    assert edge_saving - size * cost > full_saving - gap * cost

    assert band_trade(gap, 0.0, band, full=True) == pytest.approx(gap)
    assert band_trade(15.0, 0.0, band) == 0.0
    with pytest.raises(ValueError):
        band_trade(gap, 0.0, -1.0)


# ----------------------------------------------------------------------
# acceptance: costs
# ----------------------------------------------------------------------
def test_square_root_impact_scales_with_participation():
    model = CostModel(spread_bps=10.0, commission_bps=0.0, impact_bps_at_full=40.0)
    assert model.linear_bps == pytest.approx(5.0)
    assert model.one_way_bps(0.0) == pytest.approx(5.0)
    # Participation 0.04 -> sqrt = 0.2 -> 8 bp of impact.
    assert model.one_way_bps(0.04) == pytest.approx(13.0)
    assert model.one_way_bps(1.0) == pytest.approx(45.0)
    # Four times the size is twice the impact, not four times: that is the
    # reason capacity is finite rather than a cliff.
    assert model.impact_bps(0.04) == pytest.approx(2.0 * model.impact_bps(0.01))
    assert model.one_way_bps(0.1) < 4.0 * model.impact_bps(0.1)
    with pytest.raises(ValueError):
        model.one_way_bps(1.5)
    with pytest.raises(ValueError):
        CostModel(spread_bps=-1.0)


# ----------------------------------------------------------------------
# acceptance: capacity
# ----------------------------------------------------------------------
def test_capacity_break_even_and_profit_maximum():
    # alpha / c = 10 fixes both landmarks: 10 ** (2/3) = 4.64 and
    # (10 / 2.5) ** (2/3) = 2.52. The criterion's pair (0.5%, c = 0.05) is the
    # same ratio with alpha quoted as 50% instead of 50 bp, so the test uses
    # the ratio it names: 50 bp of alpha against a 5 bp cost coefficient.
    alpha, cost_coefficient, gamma = 0.005, 0.0005, 1.5
    break_even = break_even_capacity(alpha, cost_coefficient, gamma)
    peak = profit_max_capacity(alpha, cost_coefficient, gamma)
    assert break_even == pytest.approx(4.6416, abs=1e-4)
    assert peak == pytest.approx(2.5198, abs=1e-4)
    assert peak < break_even

    assert capacity_profit(break_even, alpha, cost_coefficient, gamma) == pytest.approx(
        0.0, abs=1e-9
    )
    at_peak = capacity_profit(peak, alpha, cost_coefficient, gamma)
    assert at_peak > 0.0
    # Unimodal: below the peak profit rises, above it profit falls, and by
    # twice the break-even size it is negative.
    assert at_peak > capacity_profit(0.5 * peak, alpha, cost_coefficient, gamma)
    assert at_peak > capacity_profit(1.5 * peak, alpha, cost_coefficient, gamma)
    assert capacity_profit(2.0 * break_even, alpha, cost_coefficient, gamma) < 0.0

    with pytest.raises(ValueError):
        break_even_capacity(0.0, cost_coefficient, gamma)
    with pytest.raises(ValueError):
        profit_max_capacity(alpha, cost_coefficient, 0.0)


def test_adv_limit_caps_positions_and_reports_by_bucket():
    positions = pd.Series({"liquid": 2e7, "mid": 1e6, "small": 3e6})
    adv = pd.Series({"liquid": 1e8, "mid": 2e7, "small": 3e6})

    assert adv_limit(1e8) == pytest.approx(7.5e6)
    capped = cap_to_adv(positions, adv)
    assert capped["liquid"] == pytest.approx(7.5e6)
    assert capped["mid"] == pytest.approx(1e6)
    assert capped["small"] == pytest.approx(225_000.0)

    report = bucket_capacity(positions, adv)
    assert list(report.index) == ["illiquid", "mid", "liquid"]
    assert report.loc["illiquid", "utilisation"] > 1.0
    assert report.loc["liquid", "utilisation"] == pytest.approx(2e7 / 7.5e6)
    assert (report["capped_gross"] <= report["capacity"] + 1e-9).all()
    assert report["capped_gross"].sum() == pytest.approx(float(capped.abs().sum()))

    with pytest.raises(ValueError):
        cap_to_adv(positions, adv.drop("small"))


# ----------------------------------------------------------------------
# the turnover penalty is a training knob, not post-hoc smoothing
# ----------------------------------------------------------------------
def test_fused_ridge_moves_towards_the_previous_fit():
    rng = np.random.default_rng(11)
    design = rng.standard_normal((400, 2))
    target = design @ np.array([1.0, -0.5]) + 0.1 * rng.standard_normal(400)
    anchor = np.array([0.0, 0.0])

    loose = fused_ridge(design, target, alpha=1e-6, penalty=0.0, previous=anchor)
    distances = [
        float(np.linalg.norm(
            fused_ridge(design, target, alpha=1e-6, penalty=penalty, previous=anchor)
            - anchor
        ))
        for penalty in (0.0, 1.0, 100.0, 10_000.0)
    ]
    assert distances == sorted(distances, reverse=True)
    frozen = fused_ridge(design, target, alpha=1e-6, penalty=1e12, previous=anchor)
    assert np.allclose(frozen, anchor)

    # A large anchor is reached, not jumped over: with the anchor set to the
    # unpenalised fit, a heavy penalty returns that fit.
    pinned = fused_ridge(design, target, alpha=1e-6, penalty=1e9, previous=loose)
    assert np.allclose(pinned, loose, atol=1e-6)

    with pytest.raises(ValueError):
        fused_ridge(design, target, penalty=-1.0)
    with pytest.raises(ValueError):
        fused_ridge(design, target, previous=np.zeros(3))


def test_turnover_penalty_is_tuned_on_net_of_cost():
    """The tuner's decision rule: cost, charged per unit of turnover, decides.

    The callback here hands back one of two books rather than fitting a model —
    the penalty's effect on a *fit* is
    :func:`test_fused_ridge_moves_towards_the_previous_fit`. What this test pins
    down is the arithmetic that matters afterwards: a book that earns more
    gross but trades every day can lose to a quieter one, and only the cost
    line can decide which.
    """
    dates = pd.bdate_range("2016-01-01", periods=120)
    folds = [
        purge_fold(dates, dates[40:80], horizon=1, embargo=5, fold_id=0),
        purge_fold(dates, dates[80:120], horizon=1, embargo=5, fold_id=1),
    ]
    names = ["long", "short"]
    flip = np.array([[1.0, -1.0] if index % 2 == 0 else [-1.0, 1.0] for index in range(len(dates))])
    alternating = pd.DataFrame(flip, index=dates, columns=names)
    steady = pd.DataFrame([[1.0, -1.0]] * len(dates), index=dates, columns=names)
    # The flipping book is always right and earns 200 bp a date; the steady book
    # is right half the time and averages nothing, but it barely trades.
    forward = pd.DataFrame(0.01 * flip, index=dates, columns=names)

    def fit_positions(fold, penalty):
        book = alternating if float(penalty) == 0.0 else steady
        return book.loc[fold.test_dates]

    def tune(cost_bps):
        model = CostModel(spread_bps=2.0 * cost_bps, commission_bps=0.0, impact_bps_at_full=0.0)
        return tune_turnover_penalty(
            fit_positions, folds, forward, model, (0.0, 300.0)
        )

    free = tune(0.0)
    assert list(free.table["penalty"]) == [0.0, 300.0]
    assert np.allclose(free.table["net_bps"], free.table["gross_bps"] - free.table["cost_bps"])
    assert free.penalty == pytest.approx(0.0)
    assert free.table.loc[0, "gross_bps"] == pytest.approx(200.0)
    assert free.table.loc[0, "turnover"] == pytest.approx(159.0 / 80.0)
    assert free.table.loc[1, "gross_bps"] == pytest.approx(0.0, abs=1.0)
    # The table's turnover is the book's turnover, computed independently.
    for penalty, book in ((0.0, alternating), (300.0, steady)):
        out = backtest(book.loc[dates[40:]], forward, CostModel(0.0, 0.0, 0.0))
        row = free.table.loc[free.table["penalty"] == penalty].iloc[0]
        assert row["turnover"] == pytest.approx(out.turnover)

    # At 150 bp per unit of turnover the flipping book pays 300 bp a date to
    # earn 200, so the quiet book wins: the choice follows net, not gross.
    costly = tune(150.0)
    assert costly.penalty == pytest.approx(300.0)
    # Cost is charged per unit of traded notional, so the ratio of cost to
    # one-way turnover is twice the declared rate on every row.
    assert (costly.table["cost_bps"] / costly.table["turnover"]).tolist() == pytest.approx(
        [300.0, 300.0]
    )
    assert costly.table.loc[0, "net_bps"] < 0.0
    assert costly.table.loc[1, "net_bps"] > costly.table.loc[0, "net_bps"]
    assert costly.net_bps == pytest.approx(float(costly.table["net_bps"].max()))

    with pytest.raises(ValueError):
        tune_turnover_penalty(fit_positions, folds, forward, CostModel(), ())
    with pytest.raises(ValueError):
        tune_turnover_penalty(fit_positions, folds, forward, CostModel(), (-1.0,))


def test_backtest_charges_the_opening_book_and_the_band_saves_cost():
    dates = pd.bdate_range("2024-01-01", periods=4)
    names = ["a", "b"]
    weights = pd.DataFrame([[0.5, -0.5]] * 4, index=dates, columns=names)
    forward = pd.DataFrame(
        [[0.01, -0.01], [0.02, -0.02], [0.0, 0.0], [0.01, -0.01]],
        index=dates,
        columns=names,
    )
    model = CostModel(spread_bps=10.0, commission_bps=0.0, impact_bps_at_full=0.0)

    result = backtest(weights, forward, model)
    # Protective: the book never changes after the first date, so the only cost
    # is the opening round of 1.0 of notional at 5 bp.
    assert result.turnover == pytest.approx(0.125)
    assert result.cost_bps == pytest.approx(5.0 / 4.0)
    assert result.gross_bps == pytest.approx((0.01 + 0.02 + 0.0 + 0.01) / 4 * 1e4)
    assert result.net_bps == pytest.approx(result.gross_bps - result.cost_bps)
    assert result.cost_share == pytest.approx(result.cost_bps / result.gross_bps)

    # A book that oscillates pays every day; the band collapses it.
    wobble = pd.DataFrame(
        [[0.5, -0.5], [0.3, -0.3], [0.6, -0.6], [0.4, -0.4]],
        index=dates,
        columns=names,
    )
    trading = backtest(wobble, forward, model)
    stationary = backtest(wobble, forward, model, band=0.5)
    assert trading.turnover > stationary.turnover
    assert stationary.cost_bps < trading.cost_bps

    # A book with no date index is refused rather than silently aligned.
    with pytest.raises(ValueError):
        backtest(weights.set_axis(range(len(weights))), forward, model)


def test_mapper_must_match_the_target():
    mapper = ScoreMapper(kind="zscore")
    with pytest.raises(TargetCompatibilityError):
        mapper.check_target(TARGETS.get("rank_5d"))
    assert mapper.check_target(TARGETS.get("raw_5d")) == "zscore"
    assert ScoreMapper(kind="rank").check_target(TARGETS.get("rank_5d")) == "rank"

    with pytest.raises(ValueError):
        ScoreMapper(kind="sharpe")
    with pytest.raises(ValueError):
        ScoreMapper(kind="zscore", clip=0.0)
    assert "mapper zscore" in mapper.describe()


def test_direction_only_mappers_use_order_one_and_sign():
    scores = pd.DataFrame([[3.0, 1.0, -2.0]], index=ONE_DATE, columns=["a", "b", "c"])
    ranked = ScoreMapper(kind="rank", min_names=2).apply(scores)
    assert ranked.loc[ONE_DATE[0], "a"] > ranked.loc[ONE_DATE[0], "b"]
    assert ranked.loc[ONE_DATE[0], "c"] < 0.0
    assert ranked.abs().sum(axis=1).iloc[0] == pytest.approx(1.0)

    signed = ScoreMapper(kind="sign", min_names=2).apply(scores)
    assert signed.loc[ONE_DATE[0]].tolist() == pytest.approx([1 / 3, 1 / 3, -1 / 3])

    # Volatility scaling needs a volatility panel, and refuses to guess one.
    with pytest.raises(ValueError):
        ScoreMapper(kind="vol_scaled", min_names=2).apply(scores)
