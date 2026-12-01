"""Append-only trial ledger and the multiplicity arithmetic it exists for.

Every configuration tried has to be recorded, including the ones abandoned
halfway, because the number of trials is what turns a raw score into an honest
one. Two mechanisms enforce that:

* **A hash chain.** Each record stores the digest of the record before it, so
  editing, reordering or deleting a line breaks verification. The ledger can be
  read but not rewritten.
* **A declared budget.** The search budget is fixed before the search starts.
  When it is exhausted the ledger refuses to record another trial, which stops
  the loop rather than letting it keep looking.

The deflation that uses the count is ``sigma * sqrt(2 ln N)``: the expected best
of ``N`` worthless trials, in units of the metric's own standard error. A score
that does not clear it is indistinguishable from the best of a search.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LedgerIntegrityError(RuntimeError):
    """Raised when a ledger has been edited, reordered or duplicated."""


class BudgetExhausted(RuntimeError):
    """Raised when a search tries to record a trial past its declared budget."""


def config_hash(config: dict[str, Any]) -> str:
    """Stable digest of a configuration, order-insensitive.

    Parameters
    ----------
    config:
        JSON-serialisable configuration.

    Returns
    -------
    str
        Hex SHA-256 of the canonical JSON encoding.
    """
    return hashlib.sha256(_canonical(config).encode("utf-8")).hexdigest()


def multiplicity_band(sigma: float, n_trials: int) -> float:
    """Best score ``n_trials`` worthless configurations would be expected to reach.

    ``sigma * sqrt(2 ln N)``, the leading-order maximum of ``N`` independent
    normal draws with standard error ``sigma``. Like the Stage 4 IC band this is
    a ceiling, so using it deflates slightly more than necessary.

    Parameters
    ----------
    sigma:
        Standard error of the metric under the null.
    n_trials:
        Configurations searched, counting every one.

    Returns
    -------
    float
        The band, in the same units as ``sigma``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or ``n_trials`` is not positive.
    """
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    if int(n_trials) < 1:
        raise ValueError("n_trials must be positive")
    if int(n_trials) == 1:
        return 0.0
    return float(sigma) * math.sqrt(2.0 * math.log(float(n_trials)))


def deflated_score(score: float, sigma: float, n_trials: int) -> float:
    """A score with the best-of-``N`` band removed.

    Parameters
    ----------
    score:
        Reported metric, e.g. a mean IC or a net Sharpe.
    sigma:
        Standard error of that metric.
    n_trials:
        Configurations searched.

    Returns
    -------
    float
        ``score - multiplicity_band(sigma, n_trials)``. Negative means the
        score does not beat the best of the search.
    """
    return float(score) - multiplicity_band(sigma, n_trials)


def family_wise_false_positive(alpha: float, n_trials: int) -> float:
    """Probability that at least one of ``n_trials`` null tests rejects at ``alpha``.

    ``1 - (1 - alpha) ** n_trials``. Twenty independent 5% tests fire about 64%
    of the time, which is the arithmetic behind "log every trial".

    Parameters
    ----------
    alpha:
        Per-test false positive rate, in ``[0, 1]``.
    n_trials:
        Number of independent tests.

    Returns
    -------
    float
        The family-wise error rate.

    Raises
    ------
    ValueError
        If ``alpha`` is outside ``[0, 1]`` or ``n_trials`` is not positive.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if int(n_trials) < 1:
        raise ValueError("n_trials must be positive")
    return 1.0 - (1.0 - float(alpha)) ** int(n_trials)


def _canonical(payload: Any) -> str:
    """Canonical JSON text: sorted keys, no whitespace."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _digest(previous: str, body: dict[str, Any]) -> str:
    """Digest of one record, chained to its predecessor."""
    return hashlib.sha256(f"{previous}|{_canonical(body)}".encode("utf-8")).hexdigest()


class TrialLedger:
    """Append-only JSONL record of every configuration tried.

    Parameters
    ----------
    path:
        Ledger file. Created on first write; an existing file is verified when
        the ledger is opened.
    budget:
        Declared search budget, or ``None`` for no limit. Once ``len(ledger)``
        reaches the budget, :meth:`record` raises and the search must stop.

    Raises
    ------
    LedgerIntegrityError
        If an existing ledger fails verification.
    ValueError
        If ``budget`` is negative.
    """

    def __init__(self, path: str | Path, budget: int | None = None) -> None:
        self.path = Path(path)
        if budget is not None and int(budget) < 0:
            raise ValueError("budget must be non-negative")
        self.budget: int | None = None if budget is None else int(budget)
        self._records: list[dict[str, Any]] = []
        if self.path.exists():
            self._records = self._read()

    # ------------------------------------------------------------------
    # writing
    # ------------------------------------------------------------------
    def record(
        self,
        trial_id: str,
        config: dict[str, Any],
        split_ids: list[str] | tuple[str, ...],
        scores: dict[str, float],
        recorded_at: str | None = None,
    ) -> dict[str, Any]:
        """Append one trial and return the stored record.

        Parameters
        ----------
        trial_id:
            Caller-chosen identifier. Must be unique: a repeated id would let a
            second attempt stand in for the first.
        config:
            JSON-serialisable configuration actually run.
        split_ids:
            Identifiers of the folds/splits the score was computed on.
        scores:
            Metric name -> value.
        recorded_at:
            ISO timestamp; defaults to now in UTC. Supplied explicitly for a
            reproducible reproduction.

        Returns
        -------
        dict
            The record as stored, including its sequence number and hash.

        Raises
        ------
        LedgerIntegrityError
            If ``trial_id`` has already been recorded.
        BudgetExhausted
            If the declared budget is already spent.
        ValueError
            If ``trial_id`` is empty.
        """
        if not str(trial_id).strip():
            raise ValueError("trial_id must be non-empty")
        if any(record["trial_id"] == trial_id for record in self._records):
            raise LedgerIntegrityError(
                f"trial {trial_id!r} is already recorded. The ledger is "
                "append-only: a re-run is a new trial with a new id, because it "
                "counts towards the search."
            )
        if self.budget is not None and len(self._records) >= self.budget:
            raise BudgetExhausted(
                f"the declared budget of {self.budget} trials is spent; stop the "
                "search instead of widening it"
            )
        body: dict[str, Any] = {
            "seq": len(self._records),
            "trial_id": str(trial_id),
            "config": config,
            "config_hash": config_hash(config),
            "split_ids": [str(value) for value in split_ids],
            "scores": {str(key): float(value) for key, value in scores.items()},
            "recorded_at": recorded_at
            or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prev": self._records[-1]["hash"] if self._records else "",
        }
        record = {**body, "hash": _digest(body["prev"], body)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_canonical(record) + "\n")
        self._records.append(record)
        return record

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._records)

    @property
    def remaining(self) -> float:
        """Trials left in the declared budget; infinite when none was declared."""
        if self.budget is None:
            return float("inf")
        return float(max(self.budget - len(self._records), 0))

    def trials(self) -> list[dict[str, Any]]:
        """Every record, oldest first, as stored."""
        return [dict(record) for record in self._records]

    def config_hashes(self) -> list[str]:
        """Configuration digest per record, for spotting a repeated search."""
        return [str(record["config_hash"]) for record in self._records]

    def verify(self) -> bool:
        """Re-check the chain on disk and on the in-memory records.

        Returns
        -------
        bool
            True when the ledger is intact.

        Raises
        ------
        LedgerIntegrityError
            If the file changed since it was read, or the chain does not hold.
        """
        on_disk = self._read()
        if len(on_disk) != len(self._records):
            raise LedgerIntegrityError(
                "the ledger file changed since it was opened; reopen it to see "
                "the new trials"
            )
        for stored, current in zip(on_disk, self._records):
            if stored["hash"] != current["hash"]:
                raise LedgerIntegrityError(
                    f"record {current['seq']} ({current['trial_id']!r}) changed "
                    "since it was read"
                )
        return True

    def _read(self) -> list[dict[str, Any]]:
        """Load and verify a ledger file."""
        records: list[dict[str, Any]] = []
        text = self.path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                stored = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(
                    f"line {number} of {self.path} is not valid JSON"
                ) from exc
            record = self._verify_record(stored, number, records)
            records.append(record)
        return records

    @staticmethod
    def _verify_record(
        stored: dict[str, Any], number: int, previous: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Check one record's sequence, chain and digests."""
        body = dict(stored)
        digest = body.pop("hash", None)
        if not isinstance(digest, str):
            raise LedgerIntegrityError(f"line {number} carries no hash")
        expected_seq = len(previous)
        if body.get("seq") != expected_seq:
            raise LedgerIntegrityError(
                f"line {number} claims sequence {body.get('seq')!r} where "
                f"{expected_seq} was expected; records were reordered or removed"
            )
        expected_prev = previous[-1]["hash"] if previous else ""
        if body.get("prev") != expected_prev:
            raise LedgerIntegrityError(
                f"line {number} does not chain to the record before it"
            )
        if _digest(str(body["prev"]), body) != digest:
            raise LedgerIntegrityError(
                f"line {number} does not match its own hash; the record was edited"
            )
        if config_hash(body.get("config", {})) != body.get("config_hash"):
            raise LedgerIntegrityError(
                f"line {number} has a config that does not match its config hash"
            )
        return stored
