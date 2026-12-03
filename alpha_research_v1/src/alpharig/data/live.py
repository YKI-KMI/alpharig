"""Real market data: downloaded once, stored, then run on by every command.

The synthetic lab is the test oracle; this module is the real-data path.
:class:`LivePanel` downloads (or accepts) a real price panel, derives returns
and listing intervals, and exposes the same surface the run, scan, audit and
autoresearch commands consume. Everything it cannot know from the download is
reported as a data-quality issue, never silently filled.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from alpharig.data.calendar import TradingCalendar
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
    empty_fundamentals,
    require_columns,
)
from alpharig.data.store import PointInTimeStore
from alpharig.data.universe import PointInTimeUniverse, UniverseRules

#: Metadata file written beside the canonical Parquet tables.
META_FILE = "meta.json"

#: Columns of the canonical price table, in storage order.
_PRICE_COLUMNS = ("date", "ticker", "close", "volume")


def _utc_now() -> str:
    """Current UTC time as an ISO-8601 string, second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _empty_intervals() -> pd.DataFrame:
    """An empty interval table with the canonical dtypes."""
    return pd.DataFrame(
        {
            "ticker": pd.Series(dtype="object"),
            "start_date": pd.Series(dtype="datetime64[ns]"),
            "end_date": pd.Series(dtype="datetime64[ns]"),
        }
    )


def _listing_intervals(prices: pd.DataFrame) -> pd.DataFrame:
    """Derive listing intervals from each ticker's first and last trade.

    A ticker that stops trading before the panel ends gets a real end date; a
    ticker still trading on the final date gets ``NaT``. A download of live
    names therefore produces open-ended intervals everywhere, which is exactly
    the survivorship defect the quality report flags.
    """
    first = prices.groupby("ticker")["date"].min()
    last = prices.groupby("ticker")["date"].max()
    panel_end = prices["date"].max()
    return pd.DataFrame(
        {
            "ticker": first.index.astype(str),
            "start_date": first.to_numpy(),
            "end_date": [
                pd.NaT if last[ticker] == panel_end else last[ticker]
                for ticker in first.index
            ],
        }
    )


def _returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Long simple-return panel derived from the close prices."""
    wide = (
        prices.pivot_table(
            index="date", columns="ticker", values="close", aggfunc="last"
        )
        .sort_index()
        .astype(float)
    )
    long = wide.pct_change(fill_method=None).stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    return (
        long.dropna(subset=["ret"])
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )


def _snapshot_digest(prices: pd.DataFrame) -> str:
    """Deterministic hash of the canonical price table.

    Dates are hashed as day strings and values as floats, so the digest
    survives a Parquet round-trip regardless of timestamp resolution.
    """
    frame = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    canonical = pd.DataFrame(
        {
            "date": pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d"),
            "ticker": frame["ticker"].astype(str),
            "close": frame["close"].astype(float),
        }
    )
    if "volume" in frame.columns:
        canonical["volume"] = frame["volume"].astype(float)
    digest = hashlib.sha256()
    digest.update(
        pd.util.hash_pandas_object(canonical, index=False).to_numpy().tobytes()
    )
    return digest.hexdigest()


@dataclass
class LivePanel:
    """A point-in-time panel built from a real, timestamped download.

    Attributes
    ----------
    prices:
        Long price panel with ``date``, ``ticker``, ``close`` and, when the
        source supplies it, ``volume``.
    returns:
        Long simple-return panel derived from ``prices``.
    fundamentals:
        Long fundamental panel; empty when the download skipped them.
    membership:
        Listing intervals, derived from price coverage unless supplied.
    restrictions:
        Restricted intervals; empty unless supplied.
    calendar:
        Trading calendar of the downloaded dates.
    report:
        Every data-quality defect of the download, unfixed.
    source:
        Human description of the download, e.g. ``yfinance 1d ...``.
    fetched_at:
        UTC ISO timestamp of the download.
    snapshot_hash:
        Deterministic hash of the price table, re-checked on read.
    """

    prices: pd.DataFrame
    returns: pd.DataFrame
    fundamentals: pd.DataFrame
    membership: pd.DataFrame
    restrictions: pd.DataFrame
    calendar: TradingCalendar
    report: DataQualityReport
    source: str = "live download"
    fetched_at: str = ""
    snapshot_hash: str = ""

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_frames(
        cls,
        prices: pd.DataFrame,
        *,
        fundamentals: pd.DataFrame | None = None,
        membership: pd.DataFrame | None = None,
        restrictions: pd.DataFrame | None = None,
        source: str = "supplied frames",
        fetched_at: str | None = None,
        assumed_release_lag_days: int = 90,
        warn: bool = True,
    ) -> "LivePanel":
        """Build a live panel from already-downloaded (or test) frames.

        Parameters
        ----------
        prices:
            Long price panel with ``date``, ``ticker`` and ``close``.
        fundamentals:
            Optional long fundamental panel. Rows without a release timestamp
            are stamped with ``period_end + assumed_release_lag_days`` and a
            critical warning, exactly like the file adapter.
        membership:
            Optional listing intervals; derived from the price coverage
            otherwise.
        restrictions:
            Optional restricted intervals.
        source:
            Human description stored with the panel.
        fetched_at:
            UTC timestamp of the download; now if omitted.
        assumed_release_lag_days:
            Conservative lag used only where a release timestamp is missing.
        warn:
            Emit the collected :class:`DataQualityWarning` issues now.

        Raises
        ------
        ValueError
            If required columns are missing, dates are unparseable, closes
            are missing, or the panel is too short to produce one return.
        """
        if assumed_release_lag_days < 0:
            raise ValueError("assumed_release_lag_days must be non-negative")
        frame = prices.copy()
        require_columns(frame, PRICE_COLUMNS, "prices")
        frame = coerce_datetimes(frame, ("date",))
        if frame["date"].isna().any():
            raise ValueError("live prices contain unparseable dates")
        frame["date"] = frame["date"].dt.normalize()
        frame = (
            frame.drop_duplicates(subset=["date", "ticker"], keep="last")
            .sort_values(["date", "ticker"])
            .reset_index(drop=True)
        )
        if frame.empty:
            raise ValueError("live prices are empty")
        missing_close = int(frame["close"].isna().sum())
        if missing_close:
            raise ValueError(f"{missing_close} live price rows have no close value")
        frame = frame.loc[
            :, [column for column in _PRICE_COLUMNS if column in frame.columns]
        ]

        intervals = (
            membership.copy() if membership is not None else _listing_intervals(frame)
        )
        require_columns(intervals, MEMBERSHIP_COLUMNS, "membership")
        intervals = coerce_datetimes(intervals, ("start_date", "end_date"))

        blocked = (
            restrictions.copy() if restrictions is not None else _empty_intervals()
        )
        require_columns(blocked, RESTRICTION_COLUMNS, "restrictions")
        blocked = coerce_datetimes(blocked, ("start_date", "end_date"))

        report = DataQualityReport()
        statements = (
            fundamentals.copy() if fundamentals is not None else empty_fundamentals()
        )
        require_columns(
            statements, ("ticker", "field", "period_end", "value"), "fundamentals"
        )
        statements = coerce_datetimes(statements, ("period_end", "release_ts"))
        if "release_ts" not in statements.columns:
            statements["release_ts"] = pd.NaT
        if statements["release_ts"].isna().any():
            missing_release = int(statements["release_ts"].isna().sum())
            statements["release_ts"] = statements["release_ts"].where(
                statements["release_ts"].notna(),
                statements["period_end"]
                + pd.Timedelta(days=int(assumed_release_lag_days)),
            )
            report.add(
                "assumed_release_ts",
                "critical",
                f"{missing_release} fundamental rows have no release timestamp; "
                f"release times were assumed as period_end + "
                f"{int(assumed_release_lag_days)} days. Results are restatement "
                "and look-ahead biased.",
            )
        if "vintage" not in statements.columns:
            statements["vintage"] = pd.NA
        statements["vintage"] = statements["vintage"].where(
            statements["vintage"].notna(),
            statements["release_ts"].dt.strftime("%Y-%m-%d"),
        )
        statements = statements.loc[:, list(FUNDAMENTAL_COLUMNS)]

        report.extend(check_prices(frame, intervals))
        report.extend(check_membership(intervals))
        report.extend(check_fundamentals(statements))
        if statements.empty:
            report.add(
                "no_fundamentals",
                "warning",
                "No fundamentals were loaded: this run is price-only and every "
                "fundamental signal is unavailable.",
            )

        returns = _returns(frame)
        if returns.empty:
            raise ValueError("live prices are too short to compute any returns")
        panel = cls(
            prices=frame,
            returns=returns,
            fundamentals=statements.sort_values(
                ["ticker", "field", "release_ts"], kind="mergesort"
            ).reset_index(drop=True),
            membership=intervals.loc[:, list(MEMBERSHIP_COLUMNS)].reset_index(
                drop=True
            ),
            restrictions=blocked.loc[:, list(RESTRICTION_COLUMNS)].reset_index(
                drop=True
            ),
            calendar=TradingCalendar(frame["date"].unique()),
            report=report,
            source=source,
            fetched_at=fetched_at or _utc_now(),
            snapshot_hash=_snapshot_digest(frame),
        )
        if warn:
            panel.report.warn_all()
        return panel

    @classmethod
    def fetch(
        cls,
        tickers: Sequence[str],
        start: str,
        end: str | None = None,
        *,
        interval: str = "1d",
        fundamentals: bool = False,
        assumed_release_lag_days: int = 90,
    ) -> "LivePanel":
        """Download a real panel with the optional yfinance adapter.

        Parameters
        ----------
        tickers:
            Symbols to download.
        start, end:
            Download window; ``end=None`` means up to today.
        interval:
            yfinance interval, e.g. ``"1d"`` or ``"1wk"``.
        fundamentals:
            Also download quarterly fundamentals (one request per ticker).
        assumed_release_lag_days:
            Lag used for fundamentals, which carry no release timestamps.

        Raises
        ------
        ImportError
            If yfinance is not installed (``pip install 'alpharig[yfinance]'``).
        """
        from alpharig.data.adapters import YFinanceAdapter

        adapter = YFinanceAdapter(
            list(tickers),
            start,
            end,
            interval=interval,
            assumed_release_lag_days=assumed_release_lag_days,
        )
        prices = adapter.load_prices()
        # The adapter already warned on load; the panel collects the report
        # once so the CLI prints each issue a single time.
        fundamentals_frame = adapter.load_fundamentals() if fundamentals else None
        source = (
            f"yfinance {interval} {start}..{end or 'today'} "
            f"({len(tickers)} tickers, {len(prices['ticker'].unique())} returned)"
        )
        panel = cls.from_frames(
            prices,
            fundamentals=fundamentals_frame,
            source=source,
            warn=False,
        )
        seen = {issue.code for issue in panel.report.issues}
        for issue in adapter.report.issues:
            if issue.code not in seen:
                panel.report.issues.append(issue)
                seen.add(issue.code)
        return panel

    # ------------------------------------------------------------------
    # storage
    # ------------------------------------------------------------------
    def write(self, out_dir: str | Path) -> dict[str, Path]:
        """Persist the canonical tables plus the download's metadata."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        frames = {
            "prices": self.prices,
            "returns": self.returns,
            "fundamentals": self.fundamentals,
            "membership": self.membership,
            "restrictions": self.restrictions,
        }
        paths: dict[str, Path] = {}
        for name, frame in frames.items():
            path = out / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            paths[name] = path
        meta = {
            "kind": "live",
            "source": self.source,
            "fetched_at": self.fetched_at,
            "snapshot_hash": self.snapshot_hash,
            "n_dates": int(len(self.calendar)),
            "n_tickers": int(self.prices["ticker"].nunique()),
            "first_date": pd.Timestamp(self.calendar.dates[0]).date().isoformat(),
            "last_date": pd.Timestamp(self.calendar.dates[-1]).date().isoformat(),
            "report": self.report.to_dict(),
        }
        meta_path = out / META_FILE
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        paths["meta"] = meta_path
        return paths

    @classmethod
    def read(cls, out_dir: str | Path) -> "LivePanel":
        """Load a panel written by :meth:`write`, refusing a stale snapshot.

        Raises
        ------
        FileNotFoundError
            If ``out_dir`` holds no live panel metadata.
        ValueError
            If the stored price table no longer matches its snapshot hash:
            the files were edited after the download, so any result would not
            be reproducible from the recorded snapshot.
        """
        out = Path(out_dir)
        meta_path = out / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(
                f"no live panel at {out}: run `alpharig live` to download one"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prices = coerce_datetimes(pd.read_parquet(out / "prices.parquet"), ("date",))
        prices = prices.sort_values(["date", "ticker"]).reset_index(drop=True)
        digest = _snapshot_digest(prices)
        stored = str(meta.get("snapshot_hash", ""))
        if stored and stored != digest:
            raise ValueError(
                f"live panel {out} does not match its stored snapshot hash; the "
                "files were modified after the download, so results would not be "
                "reproducible from the recorded snapshot"
            )
        report = DataQualityReport()
        for issue in meta.get("report", {}).get("issues", []):
            severity = "critical" if issue.get("severity") == "critical" else "warning"
            report.add(str(issue.get("code", "unknown")), severity, str(issue.get("message", "")))
        returns = pd.read_parquet(out / "returns.parquet")
        fundamentals = pd.read_parquet(out / "fundamentals.parquet")
        membership = coerce_datetimes(
            pd.read_parquet(out / "membership.parquet"), ("start_date", "end_date")
        )
        restrictions = coerce_datetimes(
            pd.read_parquet(out / "restrictions.parquet"), ("start_date", "end_date")
        )
        return cls(
            prices=prices,
            returns=returns.sort_values(["date", "ticker"]).reset_index(drop=True),
            fundamentals=fundamentals,
            membership=membership.reset_index(drop=True),
            restrictions=restrictions.reset_index(drop=True),
            calendar=TradingCalendar(prices["date"].unique()),
            report=report,
            source=str(meta.get("source", "stored live panel")),
            fetched_at=str(meta.get("fetched_at", "")),
            snapshot_hash=stored or digest,
        )

    # ------------------------------------------------------------------
    # the panel surface shared with the synthetic lab
    # ------------------------------------------------------------------
    def store(self) -> PointInTimeStore:
        """Point-in-time fundamental store over this panel."""
        return PointInTimeStore(self.fundamentals)

    def universe(self, rules: UniverseRules | None = None) -> PointInTimeUniverse:
        """Point-in-time universe over this panel."""
        return PointInTimeUniverse(self.membership, self.prices, self.restrictions, rules)

    def price_pivot(self) -> pd.DataFrame:
        """Wide close-price matrix (dates x tickers)."""
        return self.prices.pivot(
            index="date", columns="ticker", values="close"
        ).sort_index()

    def describe(self) -> str:
        """One-line description of the download, used as the run's source."""
        first = pd.Timestamp(self.calendar.dates[0]).date()
        last = pd.Timestamp(self.calendar.dates[-1]).date()
        return (
            f"live panel {self.source}: "
            f"{int(self.prices['ticker'].nunique())} names x "
            f"{len(self.calendar)} dates {first}..{last}, fetched "
            f"{self.fetched_at}, snapshot {self.snapshot_hash[:12]}"
        )
