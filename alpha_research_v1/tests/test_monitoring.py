"""Stage 8 acceptance tests: monitoring, decay, refit."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from alpharig.labels import cross_sectional_ic
from alpharig.monitor import (
    AlertPolicy,
    cadence_backtest,
    crossing_months,
    decay_curve,
    decay_rate,
    ensemble_recent,
    factor_exposures,
    fit_decay,
    half_life,
    monitor_ic,
    months_to_distinguish,
    refit_schedule,
    triage,
)
from alpharig.portfolio import CostModel


# ----------------------------------------------------------------------
# acceptance: the reported decay rate and half-life
# ----------------------------------------------------------------------
def test_reported_ic_decay_gives_the_documented_rate_and_half_life():
    # 0.055 -> 0.019 over fifteen months: ln(0.055/0.019)/15 = 0.0709.
    rate = decay_rate(0.055, 0.019, months=15)
    assert rate == pytest.approx(0.0709, abs=1e-4)
    assert half_life(rate) == pytest.approx(9.78, abs=0.01)

    # The exponential identity, stated as one: two half-lives leave a quarter.
    assert half_life(rate) * 2.0 == pytest.approx(math.log(4.0) / rate)
    assert 0.055 * math.exp(-rate * half_life(rate)) == pytest.approx(0.0275)

    # A flat IC has no half-life, and a negative IC cannot be fitted at all.
    assert half_life(0.0) == math.inf
    assert half_life(-0.1) == math.inf
    with pytest.raises(ValueError):
        decay_rate(0.0, 0.02, months=12)
    with pytest.raises(ValueError):
        decay_rate(0.05, 0.02, months=0.0)


# ----------------------------------------------------------------------
# acceptance: the crossing date
# ----------------------------------------------------------------------
def test_crossing_follows_from_the_half_life_and_the_alert():
    # IC 0.06 halving every 12 months reaches the 0.02 alert after
    # 12 * ln(3)/ln(2) = 19.02 months.
    months = crossing_months(0.06, math.log(2.0) / 12.0, alert_ic=0.02)
    assert months == pytest.approx(19.02, abs=0.01)

    # A higher alert is reached sooner; an IC already below it has crossed.
    assert crossing_months(0.06, math.log(2.0) / 12.0, 0.03) < months
    assert crossing_months(0.019, math.log(2.0) / 12.0, 0.02) == 0.0
    # No decay means no crossing, however long one waits.
    assert crossing_months(0.06, 0.0, 0.02) == math.inf

    # The monitor carries the same arithmetic and turns it into a date. The
    # series is monthly, so the elapsed span is passed explicitly: 12 dates
    # from 0.12 to 0.06 is a 12-month window, not half a month of dailies.
    dates = pd.date_range("2022-01-01", periods=24, freq="MS")
    ic = pd.Series(
        [0.12] * 12 + [0.06] * 12, index=dates, dtype=float
    )
    report = monitor_ic(ic, window=12, months_per_window=12.0, alert_ic=0.02)
    assert report.window_ic == pytest.approx(0.06)
    assert report.previous_ic == pytest.approx(0.12)
    assert report.rate == pytest.approx(math.log(2.0) / 12.0, abs=1e-12)
    assert report.half_life == pytest.approx(12.0, abs=1e-9)
    assert report.crossing_months == pytest.approx(19.02, abs=0.01)
    assert report.crossing_date is not None
    assert 578 <= (report.crossing_date - report.as_of).days <= 580


# ----------------------------------------------------------------------
# acceptance: graceful decay vs a cliff
# ----------------------------------------------------------------------
def test_fit_decay_separates_a_graceful_fade_from_a_cliff():
    months = pd.Index(range(13), name="months")
    graceful = pd.Series(0.06 * 0.5 ** (np.arange(13) / 12.0), index=months)
    fit = fit_decay(graceful)
    assert fit.half_life == pytest.approx(12.0, abs=0.01)
    assert fit.ic0 == pytest.approx(0.06, abs=1e-6)
    assert fit.rate == pytest.approx(math.log(2.0) / 12.0, abs=1e-9)
    assert fit.collapse == "graceful"
    assert fit.r2 == pytest.approx(1.0, abs=1e-9)
    assert "half-life 12.0 months" in fit.describe()

    # Five flat months then one drop: the same start and end, but the fall is
    # one month's work. Calling that a half-life would describe it wrongly.
    step = pd.Series([0.06] * 5 + [0.02] * 4, index=pd.Index(range(9)))
    stepped = fit_decay(step)
    assert stepped.collapse == "abrupt"
    assert half_life(stepped.rate) != pytest.approx(12.0, abs=1.0)

    with pytest.raises(ValueError):
        fit_decay(pd.Series([0.05], index=[0]))
    with pytest.raises(ValueError):
        fit_decay(pd.Series([0.05, -0.01], index=[0, 1]))


# ----------------------------------------------------------------------
# acceptance: a planted half-life is recovered
# ----------------------------------------------------------------------
def test_planted_half_life_is_recovered_from_monthly_ic():
    """Plant IC_m = 0.10 * 2**(-m/12) and recover the 12-month half-life.

    The panels are real cross-sections scored by the same
    ``cross_sectional_ic`` the models use, so the test exercises the
    measurement path as well as the fit. Eight dates a month and 1,200 names
    put the monthly IC standard error near 0.01, about a fifth of the smallest
    planted IC; the tolerance below is wide enough for that noise and narrow
    enough to reject a fit that ignores the decay.
    """
    rng = np.random.default_rng(23)
    months, per_month, names = 18, 8, 1200
    dates = pd.bdate_range("2019-01-01", periods=months * per_month)
    columns = [f"N{index:04d}" for index in range(names)]

    shape = (len(dates), names)
    signal = rng.standard_normal(shape)
    signal -= signal.mean(axis=1, keepdims=True)
    signal /= signal.std(axis=1, keepdims=True)

    planted = 0.10 * 0.5 ** (np.arange(months) / 12.0)
    per_date = np.repeat(planted[:, None], per_month, axis=0)
    noise = rng.standard_normal(shape)
    target = per_date * signal + np.sqrt(1.0 - per_date**2) * noise

    scored = cross_sectional_ic(
        pd.DataFrame(signal, index=dates, columns=columns),
        pd.DataFrame(target, index=dates, columns=columns),
    )
    month_of = pd.Series(np.repeat(np.arange(months), per_month), index=dates)
    monthly = scored.groupby(month_of.reindex(scored.index)).mean()

    recovered = fit_decay(monthly)
    assert 10.0 <= recovered.half_life <= 14.5
    assert recovered.collapse == "graceful"


# ----------------------------------------------------------------------
# acceptance: the single-month warning and the months needed
# ----------------------------------------------------------------------
def test_single_month_of_ic_warns_and_the_months_needed_are_reported():
    dates = pd.bdate_range("2024-01-01", periods=20)
    ic = pd.Series(np.linspace(0.03, 0.02, len(dates)), index=dates)
    report = monitor_ic(ic, window=20, backtest_ic=0.05, ic_std=0.08)
    assert report.single_month_warning
    assert "single month of IC" in report.describe()
    assert report.months_needed > 0.0

    # A six-month window is not a single month, and carries no such warning.
    long_dates = pd.bdate_range("2023-01-02", periods=130)
    steady = pd.Series(np.full(len(long_dates), 0.05), index=long_dates)
    settled = monitor_ic(steady, window=126)
    assert not settled.single_month_warning
    assert "single month" not in settled.describe()
    # A flat IC: no decay, no crossing, and it says so rather than inventing
    # a half-life.
    assert settled.rate == pytest.approx(0.0, abs=1e-12)
    assert settled.half_life == math.inf
    assert settled.crossing_date is None

    # A 2% IC gap with 8% monthly dispersion needs ~126 months at 80% power:
    # (1.960 + 0.842) * 0.08 / 0.02 squared. P&L confirms; it never detects.
    needed = months_to_distinguish(0.05, 0.03, 0.08)
    assert needed == pytest.approx(125.6, abs=0.1)
    # The monthly count goes with the inverse square of the gap: detecting the
    # same difference from half as far away needs four times the evidence.
    assert months_to_distinguish(0.05, 0.04, 0.08) == pytest.approx(4.0 * needed)
    assert months_to_distinguish(0.03, 0.05, 0.08) == 0.0
    with pytest.raises(ValueError):
        months_to_distinguish(0.05, 0.03, 0.0)


# ----------------------------------------------------------------------
# acceptance: alerts and the triage checklist
# ----------------------------------------------------------------------
def test_alerts_fire_on_a_decayed_ic_and_triage_names_the_probes():
    dates = pd.bdate_range("2022-01-03", periods=252)
    ic = pd.Series(
        np.concatenate([np.full(126, 0.05), np.full(126, 0.015)]),
        index=dates,
    )
    report = monitor_ic(ic, window=126, alert_ic=0.02)
    assert report.window_ic == pytest.approx(0.015)
    # Half-life of ln(0.05/0.015)/6 = 0.2007 per month is 3.45 months.
    assert report.half_life == pytest.approx(3.45, abs=0.01)
    assert report.crossing_months == 0.0
    assert len(report.alerts) == 2
    assert "cost-covering floor" in report.alerts[0]
    assert "below the 6.0-month floor" in report.alerts[1]

    # A healthy report trips nothing; a turnover ceiling is the third check.
    healthy = monitor_ic(
        pd.Series(np.full(252, 0.05), index=dates), window=126, turnover=0.5
    )
    assert healthy.alerts == ()
    busy = monitor_ic(
        pd.Series(np.full(252, 0.05), index=dates),
        window=126,
        turnover=4.0,
        policy=AlertPolicy(turnover_ceiling=2.0),
    )
    assert len(busy.alerts) == 1
    assert "turnover 4.00" in busy.alerts[0]

    probes = triage(report)
    assert len(probes) == 3
    assert probes[0].startswith("data fault")
    assert "regime" in probes[1]
    assert "crowding" in probes[2]
    assert "+0.0150" in probes[0]


def test_factor_exposures_are_rank_correlations():
    dates = pd.bdate_range("2024-01-01", periods=10)
    names = [f"N{index}" for index in range(30)]
    rng = np.random.default_rng(5)
    score = pd.DataFrame(rng.standard_normal((10, 30)), index=dates, columns=names)
    independent = pd.DataFrame(
        rng.standard_normal((10, 30)), index=dates, columns=names
    )
    exposures = factor_exposures(score, {"own": score, "other": independent})
    assert exposures["own"] == pytest.approx(1.0, abs=1e-9)
    assert abs(exposures["other"]) < 0.15
    with pytest.raises(ValueError):
        factor_exposures(score, {})


# ----------------------------------------------------------------------
# acceptance: refit cadence, and the ensemble alternative
# ----------------------------------------------------------------------
def test_refit_cadence_trades_freshness_against_turnover():
    """The cadence decision rule: a fresher book earns more and trades more.

    ``fit_at`` is a stub, not a model: it reads the state observable at the
    refit date and books it. The forward return follows that state, which flips
    every 63 days, so a cadence that lands on a flip is right and one that does
    not carries the old sign until its next refit. The stub reproduces the only
    asymmetry that matters — a fresher book earns more and trades more — while
    reading nothing that was not available on the refit date.
    """
    dates = pd.bdate_range("2020-01-01", periods=252)
    regime = np.repeat([1.0, -1.0, 1.0, -1.0], 63)
    state = pd.Series(regime, index=dates)
    forward = pd.DataFrame(
        {"a": 0.00005 * regime, "b": -0.00005 * regime},
        index=dates,
        columns=["a", "b"],
    )

    def fit_at(date: pd.Timestamp) -> pd.DataFrame:
        sign = float(np.sign(state.loc[date]))
        return pd.DataFrame([[sign, -sign]], index=[date], columns=["a", "b"])

    free = cadence_backtest(
        fit_at, dates, forward, CostModel(0.0, 0.0, 0.0), (21, 42, 126)
    )
    assert list(free.table["cadence"]) == [21.0, 42.0, 126.0]
    assert list(free.table["refits"]) == [12.0, 6.0, 2.0]
    # Faster refits are fresher: more gross, and at least as much turnover.
    assert free.table["gross_bps"].is_monotonic_decreasing
    assert free.table["turnover"].is_monotonic_decreasing
    assert free.cadence == 21

    # At 1% per unit traded the quiet book wins even though it earns nothing:
    # 21 and 42 trade 8 units of notional, 126 trades 4.
    costly = cadence_backtest(
        fit_at,
        dates,
        forward,
        CostModel(spread_bps=200.0, commission_bps=0.0),
        (21, 42, 126),
    )
    assert costly.cadence == 126
    assert costly.table.loc[2, "net_bps"] > costly.table.loc[1, "net_bps"]
    assert costly.table.loc[2, "net_bps"] > costly.table.loc[0, "net_bps"]
    assert costly.net_bps == pytest.approx(float(costly.table["net_bps"].max()))
    assert "refit every 126 dates" in costly.describe()

    with pytest.raises(ValueError):
        cadence_backtest(fit_at, dates, forward, CostModel(), ())


def test_refit_schedule_is_every_cadence_and_ensembles_average_books():
    dates = pd.bdate_range("2024-01-01", periods=250)
    schedule = refit_schedule(dates, cadence=63)
    assert list(schedule) == [dates[0], dates[63], dates[126], dates[189]]

    books = [
        pd.DataFrame({"a": [1.0], "b": [-1.0]}, index=[dates[0]]),
        pd.DataFrame({"a": [2.0], "b": [-2.0]}, index=[dates[63]]),
        pd.DataFrame({"a": [3.0], "b": [-3.0]}, index=[dates[126]]),
    ]
    pair = ensemble_recent(books, n=2)
    assert pair["a"].tolist() == pytest.approx([2.5])
    assert pair["b"].tolist() == pytest.approx([-2.5])
    assert ensemble_recent(books, n=3)["a"].tolist() == pytest.approx([2.0])

    with pytest.raises(ValueError):
        refit_schedule(dates, cadence=0)
    with pytest.raises(ValueError):
        refit_schedule(dates, cadence=250)
    with pytest.raises(ValueError):
        ensemble_recent([])


# ----------------------------------------------------------------------
# acceptance: the decay curve is attributed to the right training end
# ----------------------------------------------------------------------
def test_decay_curve_ignores_dates_before_a_training_end():
    dates = pd.bdate_range("2023-01-02", periods=200)
    ic = pd.Series(np.linspace(0.06, 0.02, len(dates)), index=dates)

    # One training end: January is before it and contributes nothing, so the
    # curve runs February to July.
    single = decay_curve(ic, ["2023-01-31"], months=6, min_dates=2)
    assert list(single.index) == [1, 2, 3, 4, 5, 6]
    assert single.iloc[0] > single.iloc[-1]

    # With a June refit, July's dates belong to the newer fit, so offsets are
    # measured from it rather than from January: no date is credited to a
    # model that had already been replaced.
    refitted = decay_curve(ic, ["2023-01-31", "2023-06-30"], months=6, min_dates=2)
    assert list(refitted.index) == [1, 2, 3, 4, 5]

    # October is nine months after January and four after June. Isolating that
    # month shows the attribution: once a June fit exists, October is credited
    # to it, and the nine-month bucket disappears.
    october = ic[ic.index.month == 10]
    january_only = decay_curve(october, ["2023-01-31"], months=12, min_dates=2)
    after_june = decay_curve(
        october, ["2023-01-31", "2023-06-30"], months=12, min_dates=2
    )
    assert list(january_only.index) == [9]
    assert list(after_june.index) == [4]

    with pytest.raises(ValueError):
        decay_curve(ic, [], months=6)
    with pytest.raises(ValueError):
        decay_curve(ic, ["2023-01-31"], months=6, min_dates=10_000)
