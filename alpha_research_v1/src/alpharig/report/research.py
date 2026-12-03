"""The autoresearch report: what survived, what did not, and why."""

from __future__ import annotations

from alpharig import RESEARCH_ONLY
from alpharig.research import ResearchReport


def research_lines(report: ResearchReport) -> list[str]:
    """Render one search as report lines, verdict first.

    Parameters
    ----------
    report:
        The result of :func:`alpharig.research.autoresearch`.

    Returns
    -------
    list of str
        Report lines; the first starts with PASS or FAIL, and the last line is
        the research-only disclaimer.
    """
    if report.ranking:
        top = report.ranking[0]
        lines = [
            f"PASS: autoresearch — {len(report.trials)} trials, "
            f"{len(report.ranking)} promotable; best {top.name}@h{top.horizon} "
            f"IC {top.mean_ic:+.4f} ({top.model})"
        ]
    else:
        lines = [
            f"FAIL: autoresearch — no promotable alpha found after "
            f"{len(report.trials)} trials"
        ]
    lines.append(
        "horizon policy: each signal was scored on its own scanned horizon; "
        "only same-horizon trials are compared"
    )
    lines.append("scans:")
    lines.extend(f"  {scan.describe()}" for scan in report.scans)
    if report.note:
        lines.append(f"note: {report.note}")
    lines.append("ranking (audited and promoted only):")
    for position, trial in enumerate(report.ranking, start=1):
        comparison = ""
        if trial.baseline is not None and trial.baseline_ic is not None:
            comparison = f", gated against {trial.baseline} IC {trial.baseline_ic:+.4f}"
        capacity = ""
        if trial.capacity is not None:
            capacity = f", break-even {trial.capacity:.2f}x"
        lines.append(
            f"  {position}. {trial.name}@h{trial.horizon}: IC "
            f"{trial.mean_ic:+.4f} ({trial.model}), audit {trial.audit}"
            f"{comparison}{capacity}"
        )
    if report.ranking:
        lines.append(f"gate: {report.ranking[0].reason}")
    if report.ranking and not report.stopped_at_budget:
        if any(trial.model == "gbm" for trial in report.trials):
            lines.append(
                "ml: tried with gradient boosting, because the ridge baseline "
                "cleared the best-of-N selection band"
            )
        else:
            lines.append(
                "ml: not tried; the ridge baseline did not clear the best-of-N "
                "selection band, so no structure is left to model"
            )
    lines.append(
        f"trials: {len(report.trials)} of {report.budget} recorded; "
        f"ledger at {report.ledger}"
    )
    if report.stopped_at_budget:
        lines.append(
            "stopped: the declared budget is spent; the loop stopped instead "
            "of widening the search"
        )
    lines.append(RESEARCH_ONLY)
    return lines
