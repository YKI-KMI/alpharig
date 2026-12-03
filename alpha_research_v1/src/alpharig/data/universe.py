"""Point-in-time universe membership.

A name is investable on date ``t`` only if it existed, traded, was liquid
enough using data available at ``t``, and was not restricted. Every filter is
computed from trailing data; future membership never leaks backwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from alpharig.data.schema import (
    MEMBERSHIP_COLUMNS,
    PRICE_COLUMNS,
    RESTRICTION_COLUMNS,
    coerce_datetimes,
    require_columns,
)


@dataclass(frozen=True)
class UniverseRules:
    """Rules for investable-universe construction.

    Attributes
    ----------
    min_adv:
        Minimum trailing average daily dollar volume.
    adv_window:
        Trailing window (trading days) for average daily dollar volume.
    min_observations:
        Minimum non-missing observations in the ADV window.
    exclude_restricted:
        Drop names inside a restriction interval.
    require_price:
        Drop names without a price on the observation date.
    """

    min_adv: float = 1_000_000.0
    adv_window: int = 20
    min_observations: int = 10
    exclude_restricted: bool = True
    require_price: bool = True


class PointInTimeUniverse:
    """Universe membership evaluated date by date.

    Parameters
    ----------
    membership:
        Listing intervals with columns ``ticker``, ``start_date``,
        ``end_date`` (NaT means still listed).
    prices:
        Long price panel with ``date``, ``ticker``, ``close`` and optionally
        ``volume``. Required when ``rules.min_adv > 0``.
    restrictions:
        Optional restricted intervals with ``ticker``, ``start_date``,
        ``end_date``.
    rules:
        Filter thresholds.

    Raises
    ------
    ValueError
        If liquidity filtering is requested without prices, or membership is
        malformed.
    """

    def __init__(
        self,
        membership: pd.DataFrame,
        prices: pd.DataFrame | None = None,
        restrictions: pd.DataFrame | None = None,
        rules: UniverseRules | None = None,
    ) -> None:
        self.rules = rules or UniverseRules()
        require_columns(membership, MEMBERSHIP_COLUMNS, "membership")
        frame = coerce_datetimes(membership.copy(), ("start_date", "end_date"))
        if frame["start_date"].isna().any():
            raise ValueError("membership contains missing start_date values")
        if (frame["end_date"].notna() & (frame["end_date"] < frame["start_date"])).any():
            raise ValueError("membership contains intervals that end before they start")
        self._membership = frame.loc[:, list(MEMBERSHIP_COLUMNS)].drop_duplicates()

        if restrictions is None or restrictions.empty:
            self._restrictions = pd.DataFrame(
                {column: pd.Series(dtype="datetime64[ns]") for column in RESTRICTION_COLUMNS}
            )
            self._restrictions["ticker"] = pd.Series(dtype="object")
        else:
            require_columns(restrictions, RESTRICTION_COLUMNS, "restrictions")
            self._restrictions = coerce_datetimes(
                restrictions.copy(), ("start_date", "end_date")
            ).loc[:, list(RESTRICTION_COLUMNS)]

        if prices is not None:
            require_columns(prices, PRICE_COLUMNS, "prices")
            price_frame = prices.copy()
            price_frame["date"] = pd.to_datetime(price_frame["date"]).dt.normalize()
            self._prices = price_frame
            self._price_pivot = price_frame.pivot_table(
                index="date", columns="ticker", values="close", aggfunc="last"
            ).sort_index()
            if "volume" in price_frame.columns:
                volume_pivot = price_frame.pivot_table(
                    index="date", columns="ticker", values="volume", aggfunc="last"
                ).sort_index()
                dollar_volume = self._price_pivot * volume_pivot
                self._adv = dollar_volume.rolling(
                    window=self.rules.adv_window,
                    min_periods=self.rules.min_observations,
                ).mean()
            else:
                self._adv = None
        else:
            self._prices = None
            self._price_pivot = None
            self._adv = None

        if self.rules.min_adv > 0 and self._adv is None:
            raise ValueError(
                "liquidity filtering requires prices with a volume column; "
                "set UniverseRules(min_adv=0) to disable it"
            )

    # ------------------------------------------------------------------
    # filters
    # ------------------------------------------------------------------
    def existed(self, as_of: object) -> pd.Index:
        """Tickers with a listing interval covering ``as_of``."""
        stamp = pd.Timestamp(as_of)
        frame = self._membership
        mask = (frame["start_date"] <= stamp) & (
            frame["end_date"].isna() | (stamp <= frame["end_date"])
        )
        return pd.Index(frame.loc[mask, "ticker"].unique()).sort_values()

    def restricted(self, as_of: object) -> pd.Index:
        """Tickers inside a restriction interval on ``as_of``."""
        if self._restrictions.empty:
            return pd.Index([])
        stamp = pd.Timestamp(as_of)
        frame = self._restrictions
        mask = (frame["start_date"] <= stamp) & (stamp <= frame["end_date"])
        return pd.Index(frame.loc[mask, "ticker"].unique()).sort_values()

    def liquid(self, as_of: object) -> pd.Index | None:
        """Tickers whose trailing ADV meets ``min_adv``; None without prices."""
        if self._adv is None:
            return None
        stamp = pd.Timestamp(as_of).normalize()
        available = self._adv.loc[:stamp]
        if available.empty:
            return pd.Index([])
        row = available.iloc[-1]
        return pd.Index(row.index[row >= self.rules.min_adv]).sort_values()

    def has_price(self, as_of: object) -> pd.Index | None:
        """Tickers with an observed close on the latest date at or before ``as_of``."""
        if self._price_pivot is None:
            return None
        stamp = pd.Timestamp(as_of).normalize()
        available = self._price_pivot.loc[:stamp]
        if available.empty:
            return pd.Index([])
        row = available.iloc[-1]
        return pd.Index(row.index[row.notna()]).sort_values()

    def members(self, as_of: object) -> pd.Index:
        """Investable tickers on ``as_of``, sorted.

        Applies, in order: listing existence, restriction exclusion, price
        availability and trailing-liquidity minimum.
        """
        stamp = pd.Timestamp(as_of)
        base = set(self.existed(stamp))
        if self.rules.exclude_restricted:
            base -= set(self.restricted(stamp))
        if self.rules.require_price:
            priced = self.has_price(stamp)
            if priced is not None:
                base &= set(priced)
        liquid = self.liquid(stamp)
        if liquid is not None:
            base &= set(liquid)
        return pd.Index(sorted(base))

    def is_member(self, ticker: str, as_of: object) -> bool:
        """True when ``ticker`` is investable on ``as_of``."""
        return ticker in self.members(as_of)

    def truncated(self, as_of: object) -> "PointInTimeUniverse":
        """The same universe built only from the data available at ``as_of``.

        Used by the audit: membership at ``t`` must not change when every row
        dated after ``t`` is removed. A difference means some filter (a
        centred window, a full-sample quantile) was computed with future data.

        Parameters
        ----------
        as_of:
            Cut-off date; rows strictly after it are dropped.

        Returns
        -------
        PointInTimeUniverse
            A universe over the truncated inputs, with the same rules.
        """
        stamp = pd.Timestamp(as_of).normalize()
        membership = self._membership.loc[self._membership["start_date"] <= stamp]
        restrictions = self._restrictions
        if not restrictions.empty:
            restrictions = restrictions.loc[restrictions["start_date"] <= stamp]
        prices = None
        if self._prices is not None:
            prices = self._prices.loc[self._prices["date"] <= stamp]
        return PointInTimeUniverse(
            membership, prices, restrictions, rules=self.rules
        )

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def membership_frame(self) -> pd.DataFrame:
        """Copy of the listing intervals."""
        return self._membership.copy()

    def restrictions_frame(self) -> pd.DataFrame:
        """Copy of the restriction intervals."""
        return self._restrictions.copy()

    def adv(self, as_of: object) -> pd.Series | None:
        """Trailing ADV row available at ``as_of`` (no look-ahead)."""
        if self._adv is None:
            return None
        available = self._adv.loc[: pd.Timestamp(as_of).normalize()]
        if available.empty:
            return None
        return available.iloc[-1].dropna()
