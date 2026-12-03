"""The attribute surface every input panel must provide.

The synthetic lab and the live-data download are different sources, but the
run, audit, scan and autoresearch commands consume the same surface. Typing
it once here keeps both panels honest: a new data source has to provide all
of it, and a command cannot quietly depend on a synthetic-only field such
as ``truth``.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from alpharig.data.calendar import TradingCalendar
from alpharig.data.store import PointInTimeStore
from alpharig.data.universe import PointInTimeUniverse, UniverseRules


class MarketPanel(Protocol):
    """Everything a pipeline stage may ask of a panel."""

    prices: pd.DataFrame
    returns: pd.DataFrame
    fundamentals: pd.DataFrame
    membership: pd.DataFrame
    restrictions: pd.DataFrame
    calendar: TradingCalendar

    def store(self) -> PointInTimeStore:
        """Point-in-time fundamental store over this panel."""

    def universe(self, rules: UniverseRules | None = None) -> PointInTimeUniverse:
        """Point-in-time universe over this panel."""

    def price_pivot(self) -> pd.DataFrame:
        """Wide close-price matrix (dates x tickers)."""
