"""The single-use holdout.

A holdout that can be looked at twice is not a holdout; it is a second training
set with extra steps. This module makes the first look a recorded event:

* the dates are hashed when the lock is created, so the holdout cannot be
  quietly redefined;
* nothing can read the dates until :meth:`LockedHoldout.open` has written a
  record naming the hash, the size and the moment;
* a second opening raises, whether it happens through this object or a fresh one
  pointed at the same record file.

The record is deliberately human-readable: a reviewer should be able to see that
the holdout was used, when, and why without running any code.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class HoldoutError(RuntimeError):
    """Base class for holdout breaches."""


class HoldoutLocked(HoldoutError):
    """Raised when the holdout is read before it is opened."""


class HoldoutAlreadyOpened(HoldoutError):
    """Raised when an already-opened holdout is opened again."""


def _dates_hash(dates: pd.DatetimeIndex) -> str:
    """Digest of a date set, stable under reformatting but not under edits."""
    payload = "\n".join(date.date().isoformat() for date in dates)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LockedHoldout:
    """A held-out date block that may be opened once.

    Parameters
    ----------
    path:
        JSON record of the opening. Its existence *is* the lock, so the file
        belongs beside the run it protects.
    dates:
        The held-out trading dates.

    Raises
    ------
    ValueError
        If no date is supplied or the dates contain duplicates.
    """

    def __init__(self, path: str | Path, dates: object) -> None:
        self.path = Path(path)
        index = pd.DatetimeIndex(pd.to_datetime(list(dates)))  # type: ignore[arg-type]
        if len(index) == 0:
            raise ValueError("a holdout needs at least one date")
        if index.has_duplicates:
            raise ValueError("holdout dates must not contain duplicates")
        self.dates_ = index.sort_values()
        self.holdout_hash = _dates_hash(self.dates_)

    @property
    def n_dates(self) -> int:
        """Trading dates in the holdout."""
        return int(len(self.dates_))

    @property
    def is_open(self) -> bool:
        """Whether an opening record exists."""
        return self.path.exists()

    def record(self) -> dict[str, object]:
        """The opening record as written, or an empty mapping if never opened.

        Raises
        ------
        HoldoutError
            If the record exists but names a different date set, which means the
            lock was created for another holdout.
        """
        if not self.path.exists():
            return {}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("holdout_hash") != self.holdout_hash:
            raise HoldoutError(
                f"{self.path} records holdout {payload.get('holdout_hash')!r}, "
                f"not this one ({self.holdout_hash!r})"
            )
        return payload

    def dates(self) -> pd.DatetimeIndex:
        """The holdout dates, only once the holdout has been opened.

        Returns
        -------
        pd.DatetimeIndex
            The held-out dates, sorted.

        Raises
        ------
        HoldoutLocked
            If the holdout has not been opened. Pass ``--open-holdout`` once;
            there is no second chance after that.
        """
        if not self.is_open:
            raise HoldoutLocked(
                f"the holdout at {self.path} is locked; open it once with "
                "--open-holdout after every earlier decision is frozen"
            )
        return self.dates_

    def open(self, reason: str = "", now: datetime | None = None) -> pd.DatetimeIndex:
        """Open the holdout, permanently, and return its dates.

        Parameters
        ----------
        reason:
            Why the holdout is being opened, recorded for reviewers.
        now:
            Timestamp to record; defaults to the current UTC time. Supplied
            explicitly only when reproducing a run.

        Returns
        -------
        pd.DatetimeIndex
            The held-out dates.

        Raises
        ------
        HoldoutAlreadyOpened
            If an opening record already exists.
        """
        if self.is_open:
            raise HoldoutAlreadyOpened(
                f"the holdout at {self.path} was already opened; a second look "
                "makes it a validation set, not a holdout"
            )
        payload: dict[str, object] = {
            "holdout_hash": self.holdout_hash,
            "n_dates": self.n_dates,
            "first_date": self.dates_[0].date().isoformat(),
            "last_date": self.dates_[-1].date().isoformat(),
            "opened_at": (now or datetime.now(timezone.utc)).isoformat(
                timespec="seconds"
            ),
            "reason": str(reason),
            "research_only": True,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return self.dates_
