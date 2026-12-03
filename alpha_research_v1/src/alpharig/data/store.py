"""Point-in-time fundamental store.

The store is the only supported way to turn raw fundamentals into feature
values. Every value returned at date ``t`` comes from a row whose
``release_ts <= t``; later vintages are invisible.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import pandas as pd

from alpharig.data.schema import (
    FUNDAMENTAL_COLUMNS,
    coerce_datetimes,
    require_columns,
)

_ASOF_COLUMNS = ["ticker", "value", "period_end", "release_ts", "vintage"]


class PointInTimeStore:
    """Versioned fundamental values with release-timestamp joins.

    Parameters
    ----------
    fundamentals:
        Long frame with columns ``ticker``, ``field``, ``period_end``,
        ``release_ts``, ``value`` and (optionally) ``vintage``. Rows whose
        ``release_ts`` precedes ``period_end`` are rejected: such data is
        look-ahead by construction.
    fields:
        Optional field allow-list. Defaults to every field in the frame.

    Raises
    ------
    ValueError
        If required columns are missing, timestamps are unparseable or absent,
        or a release precedes its period end.
    """

    def __init__(
        self,
        fundamentals: pd.DataFrame,
        fields: Sequence[str] | None = None,
    ) -> None:
        require_columns(fundamentals, ("ticker", "field", "period_end", "value"), "fundamentals")
        if "release_ts" not in fundamentals.columns:
            raise ValueError(
                "fundamentals must carry release_ts; without it no point-in-time "
                "join is possible. Adapters fill assumed timestamps and warn loudly."
            )
        frame = coerce_datetimes(fundamentals.copy(), ("period_end", "release_ts"))
        if frame["release_ts"].isna().any():
            raise ValueError("fundamentals contain missing release_ts values")
        if frame["period_end"].isna().any():
            raise ValueError("fundamentals contain missing period_end values")
        early = frame["release_ts"] < frame["period_end"]
        if bool(early.any()):
            raise ValueError(
                f"{int(early.sum())} fundamental rows are released before their "
                "period end; refusing to build a look-ahead store."
            )
        if "vintage" not in frame.columns or frame["vintage"].isna().any():
            frame["vintage"] = frame["release_ts"].dt.strftime("%Y-%m-%d")
        frame["vintage"] = frame["vintage"].astype(str)
        frame["ticker"] = frame["ticker"].astype(str)
        frame["field"] = frame["field"].astype(str)
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        frame = frame.sort_values(
            ["field", "ticker", "release_ts", "vintage"], kind="mergesort"
        ).reset_index(drop=True)
        self._frame = frame.loc[:, list(FUNDAMENTAL_COLUMNS)].copy()
        discovered = tuple(sorted(self._frame["field"].unique()))
        self._fields = tuple(fields) if fields is not None else discovered

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    @property
    def fields(self) -> tuple[str, ...]:
        """Fields available in the store."""
        return self._fields

    @property
    def frame(self) -> pd.DataFrame:
        """A defensive copy of the underlying long frame."""
        return self._frame.copy()

    def __len__(self) -> int:
        return len(self._frame)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"PointInTimeStore(rows={len(self)}, fields={list(self._fields)})"

    def tickers(self, field: str | None = None) -> tuple[str, ...]:
        """Sorted tickers, optionally restricted to one field."""
        frame = self._frame if field is None else self._frame[self._frame["field"] == field]
        return tuple(sorted(frame["ticker"].unique()))

    def release_dates(self, field: str) -> pd.DatetimeIndex:
        """Sorted unique release timestamps for ``field``."""
        values = self._frame.loc[self._frame["field"] == field, "release_ts"]
        return pd.DatetimeIndex(sorted(values.unique()))

    def snapshot_hash(self) -> str:
        """Deterministic content hash of the stored data.

        Stable under row reordering; changes with any value, timestamp or
        vintage. Stored with every run for reproducibility.
        """
        payload = self._frame.to_csv(
            index=False,
            date_format="%Y-%m-%dT%H:%M:%S",
            float_format="%.10g",
        )
        return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # point-in-time access
    # ------------------------------------------------------------------
    @staticmethod
    def _asof_timestamp(t: object) -> pd.Timestamp:
        """Interpret a bare date as end-of-day so same-day releases are visible."""
        stamp = pd.Timestamp(t)
        if stamp == stamp.normalize():
            stamp = stamp + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        return stamp

    def as_of(
        self,
        field: str,
        t: object,
        tickers: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Latest released value of ``field`` at time ``t`` for every ticker.

        Parameters
        ----------
        field:
            Fundamental field name.
        t:
            Observation timestamp. A bare date is treated as end of that day,
            so a release dated that day is visible.
        tickers:
            Optional universe restriction.

        Returns
        -------
        pd.DataFrame
            Columns ``ticker``, ``value``, ``period_end``, ``release_ts``,
            ``vintage``. Empty (with those columns) when nothing has been
            released yet.
        """
        stamp = self._asof_timestamp(t)
        subset = self._frame[
            (self._frame["field"] == field) & (self._frame["release_ts"] <= stamp)
        ]
        if tickers is not None:
            subset = subset[subset["ticker"].isin(list(tickers))]
        if subset.empty:
            return pd.DataFrame({column: pd.Series(dtype="object") for column in _ASOF_COLUMNS})
        latest = (
            subset.sort_values(
                ["ticker", "release_ts", "vintage"], kind="mergesort"
            )
            .groupby("ticker", as_index=False, sort=True)
            .tail(1)
        )
        return latest.loc[:, _ASOF_COLUMNS].reset_index(drop=True)

    def as_of_many(
        self,
        fields: Sequence[str],
        t: object,
        tickers: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Wide snapshot of several fields at ``t``, indexed by ticker."""
        result: pd.DataFrame | None = None
        for field in fields:
            snapshot = self.as_of(field, t, tickers)
            if snapshot.empty:
                series = pd.Series(dtype=float, name=field)
            else:
                series = snapshot.set_index("ticker")["value"].astype(float).rename(field)
            result = series.to_frame() if result is None else result.join(series, how="outer")
        if result is None:
            return pd.DataFrame(index=pd.Index([], name="ticker"))
        return result.sort_index()

    def feature_frame(
        self,
        field: str,
        dates: Iterable[object],
        tickers: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Wide feature matrix of ``field`` over ``dates``.

        Parameters
        ----------
        field:
            Fundamental field name.
        dates:
            Observation dates, one row each.
        tickers:
            Optional column set. When supplied the output is reindexed to it,
            with NaN where no value has been released.

        Returns
        -------
        pd.DataFrame
            Indexed by normalised date, one column per ticker. A value at date
            ``t`` depends only on releases at or before ``t``.
        """
        index = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize()
        columns: dict[pd.Timestamp, pd.Series] = {}
        for date in index:
            snapshot = self.as_of(field, date)
            if snapshot.empty:
                columns[date] = pd.Series(dtype=float)
            else:
                columns[date] = snapshot.set_index("ticker")["value"].astype(float)
        frame = pd.DataFrame(columns).T.sort_index()
        frame.index.name = "date"
        if tickers is not None:
            frame = frame.reindex(columns=list(tickers))
        return frame

    def latest_release(self, field: str, t: object) -> pd.Timestamp | None:
        """Most recent release timestamp for ``field`` at or before ``t``."""
        stamp = self._asof_timestamp(t)
        releases = self._frame.loc[
            (self._frame["field"] == field) & (self._frame["release_ts"] <= stamp),
            "release_ts",
        ]
        if releases.empty:
            return None
        return pd.Timestamp(releases.max())
