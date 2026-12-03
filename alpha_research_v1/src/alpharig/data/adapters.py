"""Market-data adapters with loud, unavoidable data-quality warnings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from alpharig.data.quality import (
    DataQualityReport,
    check_fundamentals,
    check_membership,
    check_prices,
)
from alpharig.data.schema import (
    FUNDAMENTAL_COLUMNS,
    MEMBERSHIP_COLUMNS,
    PRICE_COLUMNS,
    RESTRICTION_COLUMNS,
    coerce_datetimes,
    require_columns,
)


def _empty_membership() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": pd.Series(dtype="object"),
            "start_date": pd.Series(dtype="datetime64[ns]"),
            "end_date": pd.Series(dtype="datetime64[ns]"),
        }
    )


class MarketDataAdapter(ABC):
    """Interface every market-data source must implement.

    Adapters are responsible for surfacing defects, not hiding them. Loading a
    biased source emits :class:`alpharig.data.quality.DataQualityWarning` and
    records the same issue in :attr:`report` so reports can repeat it.
    """

    name: str = "abstract"

    def __init__(self) -> None:
        self._report = DataQualityReport()

    @property
    def report(self) -> DataQualityReport:
        """All data-quality findings accumulated by this adapter."""
        return self._report

    def reset_report(self) -> None:
        """Forget accumulated findings (e.g. before a reload)."""
        self._report = DataQualityReport()

    def _absorb(self, report: DataQualityReport) -> None:
        self._report.extend(report)
        report.warn_all()

    @abstractmethod
    def load_prices(self) -> pd.DataFrame:
        """Return a long price panel: ``date``, ``ticker``, ``close`` [, ``volume``]."""

    @abstractmethod
    def load_fundamentals(self) -> pd.DataFrame:
        """Return fundamentals: ``ticker``, ``field``, ``period_end``, ``release_ts``, ``value``, ``vintage``."""

    @abstractmethod
    def load_universe_membership(self, as_of: object | None = None) -> pd.DataFrame:
        """Return listing intervals, optionally filtered to those covering ``as_of``."""

    def load_restrictions(self) -> pd.DataFrame:
        """Return restriction intervals; the default is no restrictions."""
        return pd.DataFrame(
            {
                "ticker": pd.Series(dtype="object"),
                "start_date": pd.Series(dtype="datetime64[ns]"),
                "end_date": pd.Series(dtype="datetime64[ns]"),
            }
        )


class FrameAdapter(MarketDataAdapter):
    """Adapter over in-memory frames, with all quality checks applied.

    Parameters
    ----------
    prices:
        Long price panel.
    fundamentals:
        Long fundamental panel. When ``release_ts`` is absent or missing the
        adapter fills it with ``period_end + assumed_release_lag_days`` and
        raises a critical :class:`DataQualityWarning`: such data is
        restatement biased and only usable as a rough upper bound.
    membership:
        Listing intervals. When absent, intervals are derived from the price
        panel's first and last observation per ticker.
    restrictions:
        Optional restricted intervals.
    assumed_release_lag_days:
        Conservative lag used only when a source has no release timestamps.
    strict:
        When True, missing release timestamps raise ``ValueError`` instead of
        being filled and warned about.
    """

    name = "frames"

    def __init__(
        self,
        prices: pd.DataFrame,
        fundamentals: pd.DataFrame | None = None,
        membership: pd.DataFrame | None = None,
        restrictions: pd.DataFrame | None = None,
        assumed_release_lag_days: int = 90,
        strict: bool = False,
    ) -> None:
        super().__init__()
        if assumed_release_lag_days < 0:
            raise ValueError("assumed_release_lag_days must be non-negative")
        self._prices = prices.copy()
        self._fundamentals = fundamentals.copy() if fundamentals is not None else None
        self._membership = membership.copy() if membership is not None else None
        self._restrictions = restrictions.copy() if restrictions is not None else None
        self.assumed_release_lag_days = int(assumed_release_lag_days)
        self.strict = strict

    # ------------------------------------------------------------------
    # prices
    # ------------------------------------------------------------------
    def load_prices(self) -> pd.DataFrame:
        frame = self._prices.copy()
        require_columns(frame, PRICE_COLUMNS, "prices")
        frame = coerce_datetimes(frame, ("date",))
        frame["date"] = frame["date"].dt.normalize()
        report = check_prices(frame, self._membership)
        if "volume" not in frame.columns:
            report.add(
                "missing_volume",
                "warning",
                "Price data has no volume column: liquidity filters and capacity "
                "estimates are unavailable.",
            )
        self._absorb(report)
        return frame.sort_values(["date", "ticker"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # fundamentals
    # ------------------------------------------------------------------
    def load_fundamentals(self) -> pd.DataFrame:
        if self._fundamentals is None:
            raise ValueError("this adapter was constructed without fundamentals")
        frame = self._fundamentals.copy()
        require_columns(frame, ("ticker", "field", "period_end", "value"), "fundamentals")
        frame = coerce_datetimes(frame, ("period_end", "release_ts"))
        if "release_ts" not in frame.columns:
            frame["release_ts"] = pd.NaT
        missing_release = frame["release_ts"].isna()
        report = DataQualityReport()
        if bool(missing_release.any()):
            if self.strict:
                raise ValueError(
                    f"{int(missing_release.sum())} fundamental rows have no "
                    "release timestamp and strict=True"
                )
            frame.loc[missing_release, "release_ts"] = (
                frame.loc[missing_release, "period_end"]
                + pd.Timedelta(days=self.assumed_release_lag_days)
            )
            report.add(
                "assumed_release_ts",
                "critical",
                f"{int(missing_release.sum())} fundamental rows have no release "
                f"timestamp; release times were assumed as period_end + "
                f"{self.assumed_release_lag_days} days. Results are restatement "
                "and look-ahead biased.",
            )
        if "vintage" not in frame.columns:
            frame["vintage"] = pd.NA
        frame["vintage"] = frame["vintage"].where(
            frame["vintage"].notna(),
            frame["release_ts"].dt.strftime("%Y-%m-%d"),
        )
        report.extend(check_fundamentals(frame))
        self._absorb(report)
        return (
            frame.loc[:, list(FUNDAMENTAL_COLUMNS)]
            .sort_values(["ticker", "field", "release_ts"], kind="mergesort")
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # membership
    # ------------------------------------------------------------------
    def _membership_from_prices(self) -> pd.DataFrame:
        frame = self._prices.copy()
        require_columns(frame, PRICE_COLUMNS, "prices")
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        first = frame.groupby("ticker")["date"].min()
        last = frame.groupby("ticker")["date"].max()
        global_last = frame["date"].max()
        return pd.DataFrame(
            {
                "ticker": first.index.astype(str),
                "start_date": first.to_numpy(),
                "end_date": [
                    pd.NaT if last[ticker] == global_last else last[ticker]
                    for ticker in first.index
                ],
            }
        )

    def load_universe_membership(self, as_of: object | None = None) -> pd.DataFrame:
        frame = (
            self._membership.copy()
            if self._membership is not None
            else self._membership_from_prices()
        )
        if frame.empty:
            return _empty_membership()
        require_columns(frame, MEMBERSHIP_COLUMNS, "membership")
        frame = coerce_datetimes(frame, ("start_date", "end_date"))
        report = check_membership(frame)
        self._absorb(report)
        if as_of is not None:
            stamp = pd.Timestamp(as_of)
            frame = frame[
                (frame["start_date"] <= stamp)
                & (frame["end_date"].isna() | (stamp <= frame["end_date"]))
            ]
        return frame.loc[:, list(MEMBERSHIP_COLUMNS)].reset_index(drop=True)

    def load_restrictions(self) -> pd.DataFrame:
        if self._restrictions is None:
            return super().load_restrictions()
        frame = coerce_datetimes(self._restrictions.copy(), ("start_date", "end_date"))
        require_columns(frame, RESTRICTION_COLUMNS, "restrictions")
        return frame.loc[:, list(RESTRICTION_COLUMNS)].reset_index(drop=True)


class FileAdapter(FrameAdapter):
    """CSV / Parquet adapter.

    Parameters
    ----------
    prices_path:
        Path to a long price panel (``.csv`` or ``.parquet``).
    fundamentals_path, membership_path, restrictions_path:
        Optional paths to the other tables.
    assumed_release_lag_days:
        Lag used when a fundamentals file lacks release timestamps.
    strict:
        Refuse (rather than warn about) missing release timestamps.
    """

    name = "csv-parquet"

    def __init__(
        self,
        prices_path: str | Path,
        fundamentals_path: str | Path | None = None,
        membership_path: str | Path | None = None,
        restrictions_path: str | Path | None = None,
        assumed_release_lag_days: int = 90,
        strict: bool = False,
    ) -> None:
        prices = self._read(prices_path)
        fundamentals = self._read(fundamentals_path) if fundamentals_path else None
        membership = self._read(membership_path) if membership_path else None
        restrictions = self._read(restrictions_path) if restrictions_path else None
        super().__init__(
            prices=prices,
            fundamentals=fundamentals,
            membership=membership,
            restrictions=restrictions,
            assumed_release_lag_days=assumed_release_lag_days,
            strict=strict,
        )

    @staticmethod
    def _read(path: str | Path) -> pd.DataFrame:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"data file not found: {source}")
        suffix = source.suffix.lower()
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(source)
        if suffix in {".csv", ".txt"}:
            return pd.read_csv(source)
        raise ValueError(f"unsupported data file extension: {suffix}")


class YFinanceAdapter(MarketDataAdapter):
    """Optional yfinance adapter.

    yfinance is a convenience source, not a research-grade one. It returns
    only tickers listed *today* (survivorship bias) and adjusted price levels
    are revised retroactively. Quarterly fundamentals have no release
    timestamps, so a conservative lag is assumed. Both defects are warned
    about loudly and repeated in every report header.

    Parameters
    ----------
    tickers:
        Ticker symbols.
    start, end:
        Download window.
    interval:
        yfinance interval, e.g. ``"1d"``.
    assumed_release_lag_days:
        Lag used for fundamentals, which carry no release timestamps.
    """

    name = "yfinance"

    def __init__(
        self,
        tickers: list[str] | tuple[str, ...],
        start: str,
        end: str | None = None,
        interval: str = "1d",
        assumed_release_lag_days: int = 90,
    ) -> None:
        super().__init__()
        if not tickers:
            raise ValueError("at least one ticker is required")
        self.tickers = [ticker.strip().upper() for ticker in tickers]
        self.start = start
        self.end = end
        self.interval = interval
        self.assumed_release_lag_days = int(assumed_release_lag_days)

    @staticmethod
    def _import() -> Any:
        try:
            import yfinance as yf  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "yfinance is an optional dependency: pip install 'alpharig[yfinance]'"
            ) from exc
        return yf

    def _extract(self, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"]
            volume = raw["Volume"] if "Volume" in raw.columns.get_level_values(0) else None
        else:
            ticker = self.tickers[0]
            close = raw[["Close"]].rename(columns={"Close": ticker})
            volume = (
                raw[["Volume"]].rename(columns={"Volume": ticker})
                if "Volume" in raw.columns
                else None
            )
        return close, volume

    def load_prices(self) -> pd.DataFrame:
        yf = self._import()
        raw = yf.download(
            self.tickers,
            start=self.start,
            end=self.end,
            interval=self.interval,
            auto_adjust=True,
            progress=False,
            group_by="column",
        )
        if raw is None or len(raw) == 0:
            raise ValueError("yfinance returned no prices")
        close, volume = self._extract(raw)
        long = close.stack().rename("close").reset_index()
        long.columns = ["date", "ticker", "close"]
        if volume is not None:
            vol_long = volume.stack().rename("volume").reset_index()
            vol_long.columns = ["date", "ticker", "volume"]
            long = long.merge(vol_long, on=["date", "ticker"], how="left")
        long = coerce_datetimes(long, ("date",))
        long["date"] = long["date"].dt.normalize()
        long = long.dropna(subset=["close"]).sort_values(["date", "ticker"]).reset_index(drop=True)

        report = DataQualityReport()
        report.add(
            "survivorship_bias",
            "critical",
            "yfinance only returns tickers listed today and silently drops "
            "delisted names: results are survivorship biased and overstate "
            "returns.",
        )
        report.add(
            "revised_price_history",
            "warning",
            "yfinance prices are adjusted with today's split/dividend factors, "
            "so historical levels are revised retroactively and are not "
            "point-in-time.",
        )
        for issue in check_prices(long, None).issues:
            if issue.code != "survivorship_bias":
                report.issues.append(issue)
        self._absorb(report)
        return long

    def load_fundamentals(self) -> pd.DataFrame:
        yf = self._import()
        field_map = {
            "Total Revenue": "revenue",
            "Net Income": "net_income",
            "Basic EPS": "eps",
            "Stockholders Equity": "book_value",
        }
        rows: list[dict[str, Any]] = []
        for ticker in self.tickers:
            try:
                financials = yf.Ticker(ticker).quarterly_financials
            except Exception:  # pragma: no cover - network dependent
                continue
            if financials is None or financials.empty:
                continue
            for label, field in field_map.items():
                if label not in financials.index:
                    continue
                for period_end, value in financials.loc[label].items():
                    if pd.isna(value):
                        continue
                    rows.append(
                        {
                            "ticker": ticker,
                            "field": field,
                            "period_end": pd.Timestamp(period_end),
                            "release_ts": pd.NaT,
                            "value": float(value),
                            "vintage": pd.NA,
                        }
                    )
        if not rows:
            raise ValueError("yfinance returned no usable fundamentals")
        frame = pd.DataFrame(rows)
        frame["release_ts"] = frame["period_end"] + pd.Timedelta(
            days=self.assumed_release_lag_days
        )
        report = DataQualityReport()
        report.add(
            "survivorship_bias",
            "critical",
            "yfinance fundamentals exist only for currently listed tickers: "
            "results are survivorship biased.",
        )
        report.add(
            "assumed_release_ts",
            "critical",
            f"yfinance fundamentals carry no release timestamp; release times "
            f"were assumed as period_end + {self.assumed_release_lag_days} days. "
            "Results are restatement and look-ahead biased.",
        )
        frame["vintage"] = frame["release_ts"].dt.strftime("%Y-%m-%d")
        report.extend(check_fundamentals(frame))
        self._absorb(report)
        return frame.loc[:, list(FUNDAMENTAL_COLUMNS)].sort_values(
            ["ticker", "field", "release_ts"]
        ).reset_index(drop=True)

    def load_universe_membership(self, as_of: object | None = None) -> pd.DataFrame:
        prices = self.load_prices()
        adapter = FrameAdapter(prices=prices)
        frame = adapter._membership_from_prices()
        if as_of is not None and not frame.empty:
            stamp = pd.Timestamp(as_of)
            frame = frame[
                (frame["start_date"] <= stamp)
                & (frame["end_date"].isna() | (stamp <= frame["end_date"]))
            ]
        return frame.loc[:, list(MEMBERSHIP_COLUMNS)].reset_index(drop=True)
