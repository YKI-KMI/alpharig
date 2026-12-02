"""The live monitor: an IC trend, an alert, and a reason not to panic.

Every number here is deliberately slower than a P&L. A drawdown is visible on
the first bad day, which is exactly why it is a poor detector: the daily noise
of a 5% IC book is many times the signal. The monitor therefore watches a
rolling six-month IC, compares it with the six months before, and projects when
the trend would take it below the level costs allow. That projection is a
*question*, not a verdict — `:func:`triage` lists the three things to rule out
before a model is retrained, resized or retired.

The arithmetic is the same as everywhere else in the repository: rates are per
month, `lambda = ln(IC_earlier / IC_later) / months`, and
`half-life = ln(2) / lambda`. A flat or improving IC has an infinite half-life
and no crossing, and is reported that way rather than dressed up.

Two warnings are structural rather than optional. A window with under two
months of scored dates cannot separate decay from noise, so the report says so.
And the months needed to tell a backtest mean from a lower live mean are
reported from a two-sample power calculation; at a 2% IC gap and 8% monthly IC
dispersion that number is about 126 months, which is the honest answer to "is
the model broken yet?".
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from statistics import NormalDist

import numpy as np
import pandas as pd

from alpharig.labels.scan import cross_sectional_ic
from alpharig.monitor.decay import decay_rate, half_life

#: Trading days treated as one month, for windows quoted in dates.
TRADING_DAYS_PER_MONTH = 21.0

#: Calendar days per month, for turning a month count into a date.
DAYS_PER_MONTH = 30.44

#: Scored dates below which a window is "single month" territory.
SINGLE_MONTH_DATES = 2 * int(TRADING_DAYS_PER_MONTH)

#: Rates this small are treated as zero. An IC is measured to about 1e-4, so a
#: change of 1e-9 per month over a century is not distinguishable from flat,
#: and letting it through would project a crossing millions of years away.
RATE_EPSILON = 1e-9


def crossing_months(ic_now: float, rate: float, alert_ic: float = 0.02) -> float:
    """Months until the IC trend reaches the alert level.

    Parameters
    ----------
    ic_now:
        Current IC level. Must be positive.
    rate:
        Decay rate per month. Zero or negative means no crossing.
    alert_ic:
        Cost-covering IC the projection is aimed at. Must be positive.

    Returns
    -------
    float
        Zero when the IC is already at or below the alert, ``ln(ic_now /
        alert) / rate`` when the IC is falling, and infinity otherwise.
    """
    if float(ic_now) <= 0.0:
        raise ValueError("ic_now must be positive")
    if float(alert_ic) <= 0.0:
        raise ValueError("alert_ic must be positive")
    if float(ic_now) <= float(alert_ic):
        return 0.0
    if float(rate) <= 0.0:
        return math.inf
    return math.log(float(ic_now) / float(alert_ic)) / float(rate)


def months_to_distinguish(
    backtest_ic: float,
    live_ic: float,
    ic_std: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Months needed to tell a live IC from a lower backtest IC.

    The two-sample test on monthly IC means needs
    ``((z_{1-alpha/2} + z_power) * sigma / (backtest - live)) ** 2`` months,
    with ``sigma`` the monthly IC dispersion. This is the number that turns
    "the model has decayed" into evidence, and it is usually much larger than
    the drawdown that prompted the question.

    Parameters
    ----------
    backtest_ic:
        IC the model was promoted on.
    live_ic:
        IC observed live.
    ic_std:
        Standard deviation of the monthly IC, positive.
    alpha:
        Two-sided false-positive rate, in ``(0, 1)``.
    power:
        Desired power, in ``(0, 1)``.

    Returns
    -------
    float
        Months required; zero when the live IC is not below the backtest IC.

    Raises
    ------
    ValueError
        If a rate is outside its range or the dispersion is not positive.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not 0.0 < float(power) < 1.0:
        raise ValueError("power must be in (0, 1)")
    if float(ic_std) <= 0.0:
        raise ValueError("ic_std must be positive")
    gap = float(backtest_ic) - float(live_ic)
    if gap <= 0.0:
        return 0.0
    normal = NormalDist()
    z = normal.inv_cdf(1.0 - float(alpha) / 2.0) + normal.inv_cdf(float(power))
    return float((z * float(ic_std) / gap) ** 2)


def factor_exposures(
    scores: pd.DataFrame,
    factors: Mapping[str, pd.DataFrame],
    min_names: int = 5,
) -> dict[str, float]:
    """Mean cross-sectional correlation between the score and each factor.

    This is an exposure as a rank correlation, not a regression beta: it says
    the score leans on a factor, not how many rupees of it the book carries.
    A regression would need a risk model, which is a different stage's problem.

    Parameters
    ----------
    scores:
        Dates x names score panel.
    factors:
        Factor name -> dates x names panel.
    min_names:
        Names a date needs before its correlation is used.

    Returns
    -------
    dict
        Factor name -> mean rank correlation.

    Raises
    ------
    ValueError
        If no factor is supplied.
    """
    if not factors:
        raise ValueError("at least one factor is required")
    return {
        str(name): float(
            cross_sectional_ic(scores, panel, min_names=min_names).mean()
        )
        for name, panel in factors.items()
    }


@dataclass(frozen=True)
class AlertPolicy:
    """Thresholds a monitor report is checked against.

    Attributes
    ----------
    ic_floor:
        Rolling IC below this is an alert; 0.02 is the cost-covering level
        used throughout the stage documents.
    half_life_floor:
        Half-life, in months, below which decay is too fast to wait out.
    turnover_ceiling:
        Turnover above this is an alert; infinity disables the check.
    """

    ic_floor: float = 0.02
    half_life_floor: float = 6.0
    turnover_ceiling: float = math.inf

    def check(self, report: "MonitorReport") -> tuple[str, ...]:
        """Alerts this report trips, in a fixed order.

        Parameters
        ----------
        report:
            The monitor report to test.

        Returns
        -------
        tuple of str
            One line per breached threshold; empty when all are inside.
        """
        alerts: list[str] = []
        if report.window_ic < float(self.ic_floor):
            alerts.append(
                f"rolling IC {report.window_ic:+.4f} is below the "
                f"{float(self.ic_floor):.4f} cost-covering floor"
            )
        if np.isfinite(report.half_life) and report.half_life < float(
            self.half_life_floor
        ):
            alerts.append(
                f"half-life {report.half_life:.1f} months is below the "
                f"{float(self.half_life_floor):.1f}-month floor"
            )
        if np.isfinite(report.turnover) and report.turnover > float(
            self.turnover_ceiling
        ):
            alerts.append(
                f"turnover {report.turnover:.2f} is above the "
                f"{float(self.turnover_ceiling):.2f} ceiling"
            )
        return tuple(alerts)


@dataclass(frozen=True)
class MonitorReport:
    """One live read of a model's IC and the decay it implies.

    Attributes
    ----------
    as_of:
        Last scored date.
    window_ic:
        Mean IC over the rolling window.
    previous_ic:
        Mean IC over the window before it; NaN when there is no history.
    rate:
        Decay rate per month; NaN when it cannot be measured.
    half_life:
        Months to halve; infinity when the IC is flat or improving.
    crossing_months:
        Months until the projected IC reaches the alert, infinity for no
        crossing.
    crossing_date:
        ``as_of`` plus the crossing, or ``None`` when it never crosses.
    turnover:
        One-way turnover of the book, when supplied.
    hit_rate:
        Share of dates in the window with a positive IC.
    exposures:
        Factor name -> mean rank correlation.
    months_needed:
        Months needed to distinguish the backtest mean from the live one.
    single_month_warning:
        True when the window holds under two months of scored dates.
    alerts:
        Lines from the alert policy that fired.
    """

    as_of: pd.Timestamp
    window_ic: float
    previous_ic: float
    rate: float
    half_life: float
    crossing_months: float
    crossing_date: pd.Timestamp | None
    turnover: float
    hit_rate: float
    exposures: dict[str, float]
    months_needed: float
    single_month_warning: bool
    alerts: tuple[str, ...]

    def describe(self) -> str:
        """One line a report can print, with the single-month warning inline."""
        if not np.isfinite(self.half_life):
            decay = "no decay detected"
        else:
            decay = f"half-life {self.half_life:.1f} months"
        if self.crossing_date is None:
            crossing = "no projected crossing"
        else:
            crossing = (
                f"crossing {self.crossing_date.date()} "
                f"({self.crossing_months:.1f} months)"
            )
        parts = [
            f"{self.as_of.date()}: rolling IC {self.window_ic:+.4f} "
            f"(prior {self.previous_ic:+.4f}, rate {self.rate:+.4f}/month)",
            decay,
            crossing,
        ]
        if np.isfinite(self.turnover):
            parts.append(f"turnover {self.turnover:.2f}")
        parts.append(f"hit rate {self.hit_rate:.0%}")
        if np.isfinite(self.months_needed):
            parts.append(
                f"{self.months_needed:.0f} months needed to distinguish the "
                "backtest mean"
            )
        line = ", ".join(parts)
        if self.single_month_warning:
            line += (
                "; single month of IC: one month cannot separate decay from "
                "noise, so wait for a second month before acting"
            )
        return line


def monitor_ic(
    ic: pd.Series,
    *,
    window: int = 126,
    months_per_window: float | None = None,
    alert_ic: float = 0.02,
    turnover: float = float("nan"),
    hit_rate: float | None = None,
    exposures: Mapping[str, float] | None = None,
    policy: AlertPolicy | None = None,
    backtest_ic: float | None = None,
    ic_std: float | None = None,
) -> MonitorReport:
    """Read a live IC series into a monitor report.

    Parameters
    ----------
    ic:
        Per-date IC series, indexed by date.
    window:
        Dates in the rolling window and in the comparison window.
    months_per_window:
        Months elapsed between the two windows. Defaults to
        ``window / 21``; pass the true span when the series is monthly.
    alert_ic:
        Cost-covering IC the crossing projection is aimed at.
    turnover:
        One-way turnover of the book, when known.
    hit_rate:
        Share of positive IC dates; computed from the window when omitted.
    exposures:
        Factor exposures to carry into the report.
    policy:
        Alert policy; the default is :class:`AlertPolicy`.
    backtest_ic, ic_std:
        Backtest IC and monthly IC dispersion, to report the months needed.
        Both are required for that figure.

    Returns
    -------
    MonitorReport
        The read, its projection and any alerts.

    Raises
    ------
    ValueError
        If the series is empty, the window is under two dates, or the elapsed
        months are not positive.
    """
    if int(window) < 2:
        raise ValueError("window must hold at least two dates")
    values = pd.Series(ic, dtype=float).dropna().sort_index()
    if values.empty:
        raise ValueError("the monitor needs at least one scored date")
    if not isinstance(values.index, pd.DatetimeIndex):
        raise ValueError("ic must be indexed by date")

    current = values.iloc[-int(window) :]
    earlier = values.iloc[: -int(window)].iloc[-int(window) :]
    window_ic = float(current.mean())
    previous_ic = float(earlier.mean()) if len(earlier) else float("nan")
    elapsed = (
        float(int(window)) / TRADING_DAYS_PER_MONTH
        if months_per_window is None
        else float(months_per_window)
    )
    if elapsed <= 0.0:
        raise ValueError("months_per_window must be positive")

    rate = (
        decay_rate(previous_ic, window_ic, elapsed)
        if np.isfinite(previous_ic) and previous_ic > 0.0 and window_ic > 0.0
        else float("nan")
    )
    if np.isfinite(rate) and abs(rate) < RATE_EPSILON:
        rate = 0.0
    fitted_half_life = half_life(rate) if np.isfinite(rate) else float("nan")
    crossing = (
        crossing_months(window_ic, rate, alert_ic)
        if np.isfinite(rate) and rate > 0.0
        else (0.0 if window_ic <= float(alert_ic) else math.inf)
    )
    as_of = pd.Timestamp(values.index[-1])
    crossing_date = (
        as_of + pd.Timedelta(days=DAYS_PER_MONTH * crossing)
        if np.isfinite(crossing)
        else None
    )
    needed = (
        months_to_distinguish(float(backtest_ic), window_ic, float(ic_std))
        if backtest_ic is not None and ic_std is not None
        else float("nan")
    )
    report = MonitorReport(
        as_of=as_of,
        window_ic=window_ic,
        previous_ic=previous_ic,
        rate=float(rate),
        half_life=float(fitted_half_life),
        crossing_months=float(crossing),
        crossing_date=crossing_date,
        turnover=float(turnover),
        hit_rate=(
            float((current > 0.0).mean()) if hit_rate is None else float(hit_rate)
        ),
        exposures=dict(exposures or {}),
        months_needed=float(needed),
        single_month_warning=len(values) < SINGLE_MONTH_DATES,
        alerts=(),
    )
    return replace(report, alerts=(policy or AlertPolicy()).check(report))


def triage(report: MonitorReport) -> tuple[str, ...]:
    """The probes to run before retraining, resizing or retiring a model.

    Attributes are not the answer here: a falling IC is a symptom with at least
    three ordinary causes, and retiring a sound model because a vendor changed
    a field is the most expensive mistake available.

    Parameters
    ----------
    report:
        The monitor report that raised the question.

    Returns
    -------
    tuple of str
        Data fault, disliked regime and crowding, each with the report's own
        numbers where they apply.
    """
    return (
        f"data fault: missing names, a stale field or a vendor change? "
        f"the IC moved from {report.previous_ic:+.4f} to {report.window_ic:+.4f}",
        "regime: is the current regime one the model was never fitted on, and "
        "does the book's exposure say so?",
        "crowding: are the factor exposures rising while the IC falls, which "
        "is a capacity story rather than a decay story?",
    )
