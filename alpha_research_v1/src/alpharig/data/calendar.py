"""Trading calendar.

All date arithmetic in alpharig goes through this class so that a "next
period" means the next *trading* date, not the next row in a filtered frame.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import pandas as pd


class TradingCalendar:
    """An ordered set of trading dates with point-in-time navigation.

    Parameters
    ----------
    dates:
        Any iterable of date-like values. Duplicates are removed and the
        result is sorted and normalised to midnight.
    """

    def __init__(self, dates: Iterable[object]) -> None:
        index = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize()
        index = pd.DatetimeIndex(sorted(set(index)))
        if len(index) == 0:
            raise ValueError("TradingCalendar requires at least one date")
        self._dates = index

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_business_days(cls, start: object, periods: int) -> "TradingCalendar":
        """Business-day calendar of ``periods`` dates starting at ``start``."""
        return cls(pd.bdate_range(pd.Timestamp(start), periods=periods))

    @classmethod
    def from_range(
        cls, start: object, end: object, freq: str = "B"
    ) -> "TradingCalendar":
        """Calendar from ``start`` to ``end`` inclusive at pandas ``freq``."""
        return cls(pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=freq))

    @classmethod
    def from_month_ends(cls, start: object, periods: int) -> "TradingCalendar":
        """Business-month-end calendar of ``periods`` dates."""
        return cls(pd.date_range(pd.Timestamp(start), periods=periods, freq="BME"))

    # ------------------------------------------------------------------
    # container protocol
    # ------------------------------------------------------------------
    @property
    def dates(self) -> pd.DatetimeIndex:
        """The underlying immutable date index."""
        return self._dates

    def __len__(self) -> int:
        return len(self._dates)

    def __iter__(self) -> Iterator[pd.Timestamp]:
        return iter(self._dates)

    def __contains__(self, date: object) -> bool:
        stamp = pd.Timestamp(date).normalize()
        position = int(self._dates.searchsorted(stamp, side="left"))
        return position < len(self._dates) and self._dates[position] == stamp

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"TradingCalendar({self._dates[0].date()} .. "
            f"{self._dates[-1].date()}, n={len(self)})"
        )

    # ------------------------------------------------------------------
    # navigation
    # ------------------------------------------------------------------
    def is_trading_day(self, date: object) -> bool:
        """True when ``date`` is in the calendar."""
        return date in self

    def index_of(self, date: object) -> int:
        """Integer position of an exact trading date.

        Raises
        ------
        KeyError
            If ``date`` is not a trading day.
        """
        stamp = pd.Timestamp(date).normalize()
        position = int(self._dates.searchsorted(stamp, side="left"))
        if position >= len(self._dates) or self._dates[position] != stamp:
            raise KeyError(f"{stamp.date()} is not a trading day")
        return position

    def latest_on_or_before(self, date: object) -> pd.Timestamp | None:
        """Last trading date at or before ``date``, or None."""
        stamp = pd.Timestamp(date).normalize()
        position = int(self._dates.searchsorted(stamp, side="right")) - 1
        if position < 0:
            return None
        return self._dates[position]

    def earliest_on_or_after(self, date: object) -> pd.Timestamp | None:
        """First trading date at or after ``date``, or None."""
        stamp = pd.Timestamp(date).normalize()
        position = int(self._dates.searchsorted(stamp, side="left"))
        if position >= len(self._dates):
            return None
        return self._dates[position]

    def next(self, date: object, n: int = 1) -> pd.Timestamp:
        """The ``n``-th trading date strictly after ``date``.

        Raises
        ------
        IndexError
            If the calendar ends first.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        stamp = pd.Timestamp(date).normalize()
        position = int(self._dates.searchsorted(stamp, side="right")) + n - 1
        if position >= len(self._dates):
            raise IndexError("calendar exhausted")
        return self._dates[position]

    def prev(self, date: object, n: int = 1) -> pd.Timestamp:
        """The ``n``-th trading date strictly before ``date``.

        Raises
        ------
        IndexError
            If the calendar starts later.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        stamp = pd.Timestamp(date).normalize()
        position = int(self._dates.searchsorted(stamp, side="left")) - n
        if position < 0:
            raise IndexError("calendar exhausted")
        return self._dates[position]

    def shift(self, date: object, n: int) -> pd.Timestamp:
        """Move ``n`` trading days from ``date`` (negative means backwards)."""
        if n > 0:
            return self.next(date, n)
        if n < 0:
            return self.prev(date, -n)
        latest = self.latest_on_or_before(date)
        if latest is None:
            raise IndexError("calendar starts after the requested date")
        return latest

    def between(self, start: object, end: object) -> pd.DatetimeIndex:
        """All trading dates in ``[start, end]`` inclusive."""
        start_stamp = pd.Timestamp(start).normalize()
        end_stamp = pd.Timestamp(end).normalize()
        if end_stamp < start_stamp:
            return pd.DatetimeIndex([])
        left = int(self._dates.searchsorted(start_stamp, side="left"))
        right = int(self._dates.searchsorted(end_stamp, side="right"))
        return self._dates[left:right]
