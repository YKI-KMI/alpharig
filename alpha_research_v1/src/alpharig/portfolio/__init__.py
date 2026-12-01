"""Positions, costs and capacity: the stage where a signal has to pay rent.

An IC ranks names; it does not earn anything. Everything between a score and a
return is a decision — how to size, when to trade, what a trade costs, how much
money the idea can carry — and each of those decisions can quietly inflate a
backtest:

* a mapper chosen after the P&L saw a larger cap than it declared,
* a band that is really a smoothing parameter tuned on the same returns,
* a cost model that quotes the spread and forgets the impact,
* a capacity number that assumes the book is small.

This package keeps each decision explicit, immutable and separately testable.
"""

from __future__ import annotations

from alpharig.portfolio.backtest import BacktestResult, backtest, turnover
from alpharig.portfolio.bands import (
    apply_band,
    apply_band_frame,
    band_trade,
    cost_band,
    holding_cost,
)
from alpharig.portfolio.capacity import (
    DEFAULT_ADV_FRACTION,
    adv_limit,
    break_even_capacity,
    bucket_capacity,
    capacity_profit,
    capacity_table,
    cap_to_adv,
    profit_max_capacity,
)
from alpharig.portfolio.costs import CostModel
from alpharig.portfolio.mapping import ScoreMapper, vol_scaled_position
from alpharig.portfolio.penalty import PenaltyChoice, fused_ridge, tune_turnover_penalty

__all__ = [
    "DEFAULT_ADV_FRACTION",
    "BacktestResult",
    "CostModel",
    "PenaltyChoice",
    "ScoreMapper",
    "adv_limit",
    "apply_band",
    "apply_band_frame",
    "backtest",
    "band_trade",
    "break_even_capacity",
    "bucket_capacity",
    "cap_to_adv",
    "capacity_profit",
    "capacity_table",
    "cost_band",
    "fused_ridge",
    "holding_cost",
    "profit_max_capacity",
    "tune_turnover_penalty",
    "turnover",
    "vol_scaled_position",
]
