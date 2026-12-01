"""The leakage audit.

An audit is not a report of how a number was computed; it is an attempt to
make that number fail. Five probes, each aimed at a specific way the harness
can lie:

* **Canary** — plant a known leak (tomorrow's return as today's feature) and
  require the scoring path to find it. A harness that cannot see this leak
  cannot be trusted to find a smaller one.
* **Plausibility** — an IC above the noise band by an implausible margin is a
  leak until proven otherwise.
* **Fit inside fold** — every transform must carry the fold it was fitted in,
  and a full-panel fit must be refused.
* **Stage order** — features cannot be built from labels, and validation
  cannot run before labels exist.
* **Universe point-in-time** — membership at ``t`` must be reproducible from
  the data available at ``t``.

The verdict is the first line of the report, so a reader who stops after one
line still learns the answer.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from alpharig.data.universe import PointInTimeUniverse
from alpharig.features.fold import FoldGuard, FoldViolationError
from alpharig.labels.scan import cross_sectional_ic
from alpharig.labels.targets import forward_returns
from alpharig.validation.diagnostics import expected_max_ic

#: Modules in implementation order. A run may skip stages but never reorder them.
STAGE_ORDER: tuple[str, ...] = (
    "data",
    "features",
    "labels",
    "validation",
    "model",
    "portfolio",
    "report",
)

Verdict = Literal["PASS", "SUSPECT", "FAIL"]


@dataclass(frozen=True)
class Finding:
    """One audit probe and its outcome.

    Attributes
    ----------
    code:
        Short probe name, e.g. ``"canary"``.
    ok:
        True when the probe passed.
    detail:
        What was measured, including the numbers behind the verdict.
    severity:
        ``"fail"`` degrades the verdict to FAIL, ``"warn"`` to SUSPECT.
    """

    code: str
    ok: bool
    detail: str
    severity: Literal["fail", "warn"] = "fail"

    def line(self) -> str:
        """One formatted line: status, code, detail."""
        status = "ok  " if self.ok else ("WARN" if self.severity == "warn" else "FAIL")
        return f"  [{status}] {self.code}: {self.detail}"


@dataclass(frozen=True)
class AuditReport:
    """The findings for one subject and the verdict they imply.

    Attributes
    ----------
    subject:
        What was audited.
    findings:
        Probe results, in the order they were run.
    """

    subject: str
    findings: tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def verdict(self) -> Verdict:
        """PASS, SUSPECT or FAIL, derived from the findings."""
        if any(not f.ok and f.severity == "fail" for f in self.findings):
            return "FAIL"
        if any(not f.ok for f in self.findings):
            return "SUSPECT"
        return "PASS"

    @property
    def failures(self) -> tuple[Finding, ...]:
        """Findings that did not pass."""
        return tuple(f for f in self.findings if not f.ok)

    def lines(self) -> list[str]:
        """Report lines, verdict first."""
        verdict = self.verdict
        header = (
            f"{verdict}: {self.subject} — {len(self.findings)} checks, "
            f"{len(self.failures)} not passing"
        )
        return [header, *(finding.line() for finding in self.findings)]

    def describe(self) -> str:
        """The whole report as one string."""
        return "\n".join(self.lines())


class Audit:
    """Collects audit findings for one run.

    Examples
    --------
    >>> audit = Audit("demo")
    >>> _ = audit.stage_order(("data", "features", "labels", "validation"))
    >>> audit.report().verdict
    'PASS'
    """

    def __init__(self, subject: str) -> None:
        self.subject = subject
        self._findings: list[Finding] = []

    def add(self, finding: Finding) -> Finding:
        """Record a finding and return it."""
        self._findings.append(finding)
        return finding

    # ------------------------------------------------------------------
    # probes
    # ------------------------------------------------------------------
    def canary(
        self,
        returns: pd.DataFrame,
        horizon: int = 1,
        min_names: int = 5,
        threshold: float = 0.95,
    ) -> Finding:
        """Score a planted next-period-return feature and require it to be found.

        Parameters
        ----------
        returns:
            Wide simple-return panel.
        horizon:
            Horizon of the leak, in periods.
        min_names:
            Minimum complete names per date.
        threshold:
            Mean IC above which the leak counts as detected.
        """
        target = forward_returns(returns, int(horizon))
        canary = returns.shift(-int(horizon))
        ic = cross_sectional_ic(canary, target, min_names=min_names)
        score = float(ic.mean()) if len(ic) else float("nan")
        detected = bool(len(ic) >= 2 and np.isfinite(score) and score >= threshold)
        detail = (
            f"a feature equal to the next return scored IC {score:.4f} on "
            f"{len(ic)} dates "
            + (
                "— the scoring path sees a planted leak"
                if detected
                else "— the harness cannot see a known leak; every IC it "
                "reports is untrustworthy"
            )
        )
        return self.add(Finding("canary", detected, detail))

    def plausibility(
        self,
        ic: pd.Series,
        n_trials: int = 1,
        max_ic: float = 0.35,
    ) -> Finding:
        """Flag an IC that is too large to be an equity signal.

        Parameters
        ----------
        ic:
            Per-date IC values of the result under audit.
        n_trials:
            Configurations searched, used for the noise band.
        max_ic:
            Absolute mean IC above which no honest cross-sectional signal is
            plausible at daily horizons.
        """
        values = pd.Series(ic, dtype=float).dropna()
        mean = abs(float(values.mean())) if len(values) else float("nan")
        ok = bool(np.isfinite(mean) and mean <= max_ic)
        if int(n_trials) > 1 and len(values):
            band = (
                f" against a noise band of "
                f"{expected_max_ic(int(n_trials), len(values)):.4f} for "
                f"{int(n_trials)} trials"
            )
        elif int(n_trials) == 1:
            band = " from a single configuration, so no selection band applies"
        else:
            band = " on no scored dates"
        detail = (
            f"mean |IC| {mean:.4f} over {len(values)} dates{band}, "
            f"against a plausible ceiling of {max_ic:.2f}"
        )
        return self.add(Finding("plausibility", ok, detail))

    def fit_inside_fold(
        self,
        steps: Sequence[object],
        frame: pd.DataFrame,
        fold: FoldGuard,
    ) -> Finding:
        """Require fold provenance on every transform and a refused full-panel fit.

        Parameters
        ----------
        steps:
            The transforms that produced the scored features, e.g.
            ``pipeline.transforms``.
        frame:
            The panel they were applied to, spanning the test window.
        fold:
            The fold they claim to have been fitted in.
        """
        if not steps:
            return self.add(Finding("fit_inside_fold", False, "no transforms to audit"))
        problems: list[str] = []
        for step in steps:
            name = getattr(step, "name", type(step).__name__)
            if not getattr(step, "fitted_", False):
                problems.append(f"{name} carries no fold provenance (fitted outside a fold)")
            elif getattr(step, "fold_id_", None) != fold.fold_id:
                problems.append(
                    f"{name} was fitted in fold "
                    f"{getattr(step, 'fold_id_', None)}, not {fold.fold_id}"
                )
        probe = copy.deepcopy(steps[0])
        try:
            probe.fit(frame, fold)
        except FoldViolationError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            problems.append(
                f"the guard probe raised {type(exc).__name__} instead of "
                "FoldViolationError"
            )
        else:
            problems.append("a transformer accepted a frame that spans the test window")
        detail = (
            "; ".join(problems)
            if problems
            else (
                f"{len(steps)} transforms carry fold {fold.fold_id} "
                "and a full-panel fit is refused"
            )
        )
        return self.add(Finding("fit_inside_fold", not problems, detail))

    def stage_order(self, declared: Sequence[str]) -> Finding:
        """Check the stages a run used are in implementation order.

        Parameters
        ----------
        declared:
            Stage names in the order the run executed them.
        """
        names = tuple(str(name) for name in declared)
        unknown = [name for name in names if name not in STAGE_ORDER]
        positions = [STAGE_ORDER.index(name) for name in names if name in STAGE_ORDER]
        ordered = positions == sorted(set(positions))
        ok = not unknown and ordered and bool(names)
        if unknown:
            detail = f"unknown stage(s) {unknown}; known stages are {list(STAGE_ORDER)}"
        elif not names:
            detail = "the run declared no stages"
        elif not ordered:
            detail = f"stages declared out of order: {list(names)}"
        else:
            detail = f"stages declared in order: {' -> '.join(names)}"
        return self.add(Finding("stage_order", ok, detail))

    def universe_point_in_time(
        self,
        universe: PointInTimeUniverse,
        dates: Sequence[object],
        sample: int = 5,
    ) -> Finding:
        """Check membership at ``t`` against a universe rebuilt from data at ``t``.

        Parameters
        ----------
        universe:
            The universe the run used.
        dates:
            Candidate dates; up to ``sample`` of them are checked.
        sample:
            Number of dates to check.
        """
        index = pd.DatetimeIndex(pd.to_datetime(list(dates)))
        index = index.sort_values()
        if len(index) == 0:
            return self.add(Finding("universe_pit", False, "no dates to check"))
        picks = np.unique(
            np.linspace(0, len(index) - 1, min(int(sample), len(index))).round().astype(int)
        )
        mismatches: list[str] = []
        for position in picks:
            date = index[int(position)]
            now = set(universe.members(date))
            past = set(universe.truncated(date).members(date))
            if now != past:
                extra = sorted(now - past)
                missing = sorted(past - now)
                mismatches.append(
                    f"{date.date()}: {len(now)} members now vs {len(past)} from "
                    f"point-in-time data (extra {extra[:3]}, missing {missing[:3]})"
                )
        detail = (
            "; ".join(mismatches)
            if mismatches
            else f"membership at {len(picks)} dates matches a build from data at each date"
        )
        return self.add(Finding("universe_pit", not mismatches, detail))

    def regime_causality(
        self,
        builder: Callable[[pd.Series], pd.Series],
        series: pd.Series,
        sample: int = 5,
    ) -> Finding:
        """Rebuild a regime label from truncated data and require it to match.

        A label at ``t`` claims to be computable from data up to ``t``. So build
        it from ``series.loc[:t]`` and compare: a centred moving average, a
        full-sample cluster fit or a smoothed HMM probability all change when
        the future is removed, and none of them is a regime.

        Parameters
        ----------
        builder:
            Callable taking a series and returning regime labels indexed by
            date. It must be the exact rule the run used.
        series:
            The state variable the rule was applied to.
        sample:
            Number of dates to check, drawn from the second half of the series
            so a warm-up period cannot hide the answer.

        Returns
        -------
        Finding
            Passes when every rebuilt label equals the original.
        """
        values = pd.Series(series, dtype=float).sort_index()
        if values.empty:
            return self.add(Finding("regime_causality", False, "no series to check"))
        full = pd.Series(builder(values), dtype=float).dropna()
        if len(full) < 2:
            return self.add(
                Finding(
                    "regime_causality",
                    False,
                    "the rule labelled fewer than two dates, so there is nothing to check",
                )
            )
        index = pd.DatetimeIndex(pd.to_datetime(full.index))
        start = len(index) // 2
        positions = np.unique(
            np.linspace(
                start, len(index) - 1, min(int(sample), len(index) - start)
            ).round().astype(int)
        )
        mismatches: list[str] = []
        for position in positions:
            date = index[int(position)]
            rebuilt = pd.Series(builder(values.loc[:date]), dtype=float).dropna()
            if date not in rebuilt.index:
                # A rule that cannot label t from data up to t is not a regime
                # label at t, whatever it produced with the whole sample.
                mismatches.append(
                    f"{date.date()}: the rule cannot label this date without data "
                    "from the future"
                )
                continue
            if float(rebuilt.loc[date]) != float(full.loc[date]):
                mismatches.append(
                    f"{date.date()}: label {float(full.loc[date]):g} with the future, "
                    f"{float(rebuilt.loc[date]):g} without it"
                )
        detail = (
            "; ".join(mismatches)
            if mismatches
            else f"labels at {len(positions)} dates are unchanged when the future is removed"
        )
        return self.add(Finding("regime_causality", not mismatches, detail))

    def report(self) -> AuditReport:
        """The accumulated findings and their verdict."""
        return AuditReport(self.subject, tuple(self._findings))
