"""Live monitoring, decay and refit: noticing before the P&L does.

A backtest is a statement about the past. The only question that matters after
a model is live is whether the edge it measured is still there, and the P&L is
the worst possible instrument for answering it: a 5% IC book has daily noise
many times its signal, so the P&L is late by construction.

This package keeps three clocks apart:

* **decay** — what the IC did at 1, 2, 3... months after each training end, and
  the half-life that curve implies;
* **live** — a rolling window compared with the one before it, a projected
  crossing, alerts and the triage checklist that precedes any action;
* **refit** — how often retraining pays for the trading it causes, measured net
  of cost, and the ensemble of recent refits as the alternative to a cadence.

The rule that ties them together: the monitor raises the question, the triage
narrows it, and only evidence from the validation harness answers it.
"""

from __future__ import annotations

from alpharig.monitor.decay import (
    Collapse,
    DecayFit,
    decay_curve,
    decay_rate,
    fit_decay,
    half_life,
)
from alpharig.monitor.live import (
    AlertPolicy,
    MonitorReport,
    crossing_months,
    factor_exposures,
    monitor_ic,
    months_to_distinguish,
    triage,
)
from alpharig.monitor.refit import (
    RefitChoice,
    cadence_backtest,
    ensemble_recent,
    refit_schedule,
)

__all__ = [
    "AlertPolicy",
    "Collapse",
    "DecayFit",
    "MonitorReport",
    "RefitChoice",
    "cadence_backtest",
    "crossing_months",
    "decay_curve",
    "decay_rate",
    "ensemble_recent",
    "factor_exposures",
    "fit_decay",
    "half_life",
    "monitor_ic",
    "months_to_distinguish",
    "refit_schedule",
    "triage",
]
