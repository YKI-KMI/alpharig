"""Canonical column names and light-weight validation for the data layer."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

#: One row per (ticker, field, period_end, release_ts, vintage).
FUNDAMENTAL_COLUMNS: tuple[str, ...] = (
    "ticker",
    "field",
    "period_end",
    "release_ts",
    "value",
    "vintage",
)

#: Long price panel; one row per (date, ticker).
PRICE_COLUMNS: tuple[str, ...] = ("date", "ticker", "close")

#: Listing intervals. ``end_date`` is NaT for names still listed.
MEMBERSHIP_COLUMNS: tuple[str, ...] = ("ticker", "start_date", "end_date")

#: Trading-restriction intervals (index rebalances, halts, borrow bans, ...).
RESTRICTION_COLUMNS: tuple[str, ...] = ("ticker", "start_date", "end_date")


def require_columns(
    frame: pd.DataFrame, columns: Sequence[str], label: str
) -> None:
    """Raise ``ValueError`` when required columns are absent.

    Parameters
    ----------
    frame:
        Frame to validate.
    columns:
        Column names that must be present.
    label:
        Human-readable name used in the error message.
    """
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def coerce_datetimes(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Return a copy of ``frame`` with ``columns`` parsed as datetimes."""
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_datetime(out[column], errors="coerce")
    return out


def empty_fundamentals() -> pd.DataFrame:
    """Return an empty frame with the canonical fundamental columns."""
    frame = pd.DataFrame({column: pd.Series(dtype="object") for column in FUNDAMENTAL_COLUMNS})
    for column in ("period_end", "release_ts"):
        frame[column] = pd.to_datetime(frame[column])
    frame["value"] = pd.to_numeric(frame["value"])
    return frame
