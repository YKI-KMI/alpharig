"""Data-quality checks that are impossible to miss.

Free and semi-free equity data is biased in predictable ways. alpharig does not
silently repair those biases: it raises :class:`DataQualityWarning` at load
time and repeats every issue in the header of each report.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from alpharig.data.schema import MEMBERSHIP_COLUMNS, PRICE_COLUMNS, require_columns

Severity = Literal["critical", "warning"]


class DataQualityWarning(UserWarning):
    """Raised when loaded data cannot support an unbiased point-in-time study."""


@dataclass(frozen=True)
class QualityIssue:
    """One diagnosed data defect.

    Attributes
    ----------
    code:
        Stable machine-readable identifier, e.g. ``missing_release_ts``.
    severity:
        ``"critical"`` issues invalidate headline results; ``"warning"``
        issues require a caveat.
    message:
        Human-readable explanation including the direction of the bias.
    """

    code: str
    severity: Severity
    message: str

    def as_header_line(self) -> str:
        """Format the issue for a report header."""
        return f"  - [{self.severity.upper()}] {self.message}"


@dataclass
class DataQualityReport:
    """Accumulated data-quality findings for one loaded dataset."""

    issues: list[QualityIssue] = field(default_factory=list)

    def add(self, code: str, severity: Severity, message: str) -> None:
        """Record an issue."""
        self.issues.append(QualityIssue(code=code, severity=severity, message=message))

    def extend(self, other: "DataQualityReport") -> None:
        """Append every issue from another report."""
        self.issues.extend(other.issues)

    def critical(self) -> list[QualityIssue]:
        """Return only the issues that invalidate headline results."""
        return [issue for issue in self.issues if issue.severity == "critical"]

    def is_clean(self) -> bool:
        """True when no issue has been recorded."""
        return not self.issues

    def warn_all(self, stacklevel: int = 3) -> None:
        """Emit every issue as a loud :class:`DataQualityWarning`."""
        for issue in self.issues:
            warnings.warn(issue.message, DataQualityWarning, stacklevel=stacklevel)

    def header_lines(self) -> list[str]:
        """Return report header lines that repeat every warning verbatim."""
        if not self.issues:
            return [
                "DATA QUALITY: no known defects detected. This is not proof of "
                "point-in-time integrity: no leakage audit has been run on this "
                "result, so treat every number below as un-audited."
            ]
        lines = [
            "DATA QUALITY WARNINGS — these biases propagate into every number below:"
        ]
        lines.extend(issue.as_header_line() for issue in self.issues)
        return lines

    def to_dict(self) -> dict[str, list[dict[str, str]]]:
        """Serialise for storage next to a run."""
        return {
            "issues": [
                {"code": i.code, "severity": i.severity, "message": i.message}
                for i in self.issues
            ]
        }

    def __len__(self) -> int:
        return len(self.issues)


def check_fundamentals(frame: pd.DataFrame) -> DataQualityReport:
    """Diagnose release-timestamp and vintage defects in fundamental data.

    Parameters
    ----------
    frame:
        Long fundamental frame. ``ticker``, ``field``, ``period_end`` and
        ``value`` are required; ``release_ts`` and ``vintage`` are checked when
        present.
    """
    report = DataQualityReport()
    require_columns(frame, ("ticker", "field", "period_end", "value"), "fundamentals")

    if "release_ts" not in frame.columns:
        report.add(
            "missing_release_ts",
            "critical",
            "Fundamental data has no release_ts column: results are restatement "
            "and look-ahead biased because period values are used before they "
            "were public.",
        )
    else:
        missing = int(frame["release_ts"].isna().sum())
        if missing:
            report.add(
                "missing_release_ts",
                "critical",
                f"{missing} fundamental rows have no release timestamp: results "
                "are restatement and look-ahead biased for those rows.",
            )
        if "period_end" in frame.columns:
            early = frame["release_ts"].notna() & frame["period_end"].notna() & (
                frame["release_ts"] < frame["period_end"]
            )
            if bool(early.any()):
                report.add(
                    "release_before_period_end",
                    "critical",
                    f"{int(early.sum())} fundamental rows are released before "
                    "their period ends; the field is look-ahead by construction.",
                )

    if "vintage" not in frame.columns:
        report.add(
            "missing_vintage",
            "warning",
            "Fundamental data has no vintage column: restatements cannot be "
            "distinguished from original filings and old results may not be "
            "reproducible.",
        )

    subset = [c for c in ("ticker", "field", "period_end", "release_ts") if c in frame.columns]
    if len(subset) == 4:
        duplicates = int(frame.duplicated(subset=subset).sum())
        if duplicates:
            report.add(
                "duplicate_fundamentals",
                "warning",
                f"{duplicates} duplicate fundamental keys; the point-in-time "
                "store keeps the last vintage, which may hide restatement "
                "ordering problems.",
            )
    return report


def check_prices(
    prices: pd.DataFrame,
    membership: pd.DataFrame | None = None,
) -> DataQualityReport:
    """Diagnose survivorship and basic price defects.

    A price panel whose every ticker trades through the final date is treated
    as survivorship biased unless membership history with delisted names is
    supplied.
    """
    report = DataQualityReport()
    require_columns(prices, PRICE_COLUMNS, "prices")
    if prices.empty:
        report.add("empty_prices", "critical", "Price panel is empty.")
        return report

    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        report.add(
            "invalid_dates",
            "critical",
            f"{int(frame['date'].isna().sum())} price rows have unparseable dates.",
        )
    duplicates = int(frame.duplicated(subset=["date", "ticker"]).sum())
    if duplicates:
        report.add(
            "duplicate_prices",
            "warning",
            f"{duplicates} duplicate (date, ticker) price rows; the last row wins.",
        )
    non_positive = int((frame["close"] <= 0).sum())
    if non_positive:
        report.add(
            "non_positive_prices",
            "warning",
            f"{non_positive} non-positive close prices; returns from these rows "
            "are undefined and will be dropped.",
        )

    last_dates = frame.groupby("ticker")["date"].max()
    global_last = frame["date"].max()
    survivors = int((last_dates == global_last).sum())
    delisted = int((last_dates < global_last).sum())

    if membership is not None and not membership.empty:
        require_columns(membership, MEMBERSHIP_COLUMNS, "membership")
        open_ended = int(pd.to_datetime(membership["end_date"], errors="coerce").isna().sum())
        if open_ended == len(membership):
            report.add(
                "survivorship_bias",
                "critical",
                "Universe membership has no end dates: every name is treated as "
                "still listed, so results are survivorship biased.",
            )
    elif delisted == 0:
        report.add(
            "survivorship_bias",
            "critical",
            f"Price data contains no delisted names ({survivors} tickers trade to "
            "the final date) and no membership history was supplied: results are "
            "survivorship biased and overstate performance.",
        )
    return report


def check_membership(membership: pd.DataFrame) -> DataQualityReport:
    """Validate listing intervals."""
    report = DataQualityReport()
    require_columns(membership, MEMBERSHIP_COLUMNS, "membership")
    frame = membership.copy()
    start = pd.to_datetime(frame["start_date"], errors="coerce")
    end = pd.to_datetime(frame["end_date"], errors="coerce")
    invalid = end.notna() & start.notna() & (end < start)
    if bool(invalid.any()):
        report.add(
            "invalid_membership_interval",
            "critical",
            f"{int(invalid.sum())} membership rows end before they start.",
        )
    return report
