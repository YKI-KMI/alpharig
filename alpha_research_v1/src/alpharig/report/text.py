"""The run report: verdict first, then the numbers that justify it.

The first line is the audit verdict, because a reader who stops after one line
should still learn whether the result survived. Every section after it names
the convention it uses — zero-cost model scores, net-of-cost portfolio P&L,
ADV-bucket capacity, a frozen-model decay curve — so the report cannot be read
as more than it is. Data-quality warnings are repeated verbatim; they are not
summarised away.
"""

from __future__ import annotations

import math
from typing import Any

from alpharig import RESEARCH_ONLY

Mapping = dict[str, Any]


def _bps(value: object) -> str:
    """Basis points with a sign, or n/a for a non-number."""
    number = float(value)  # type: ignore[arg-type]
    return f"{number:+.2f} bp" if math.isfinite(number) else "n/a"


def _number(value: object, digits: int = 2) -> str:
    """Fixed-point number, or n/a when it is not finite."""
    number = float(value)  # type: ignore[arg-type]
    return f"{number:.{digits}f}" if math.isfinite(number) else "n/a"


def _ratio(value: object, suffix: str = "") -> str:
    """Number with a suffix, or n/a when it is not finite."""
    number = float(value)  # type: ignore[arg-type]
    return f"{number:.2f}{suffix}" if math.isfinite(number) else "n/a"


def _model_line(name: str, payload: Mapping) -> str:
    """One model's zero-cost score line."""
    return (
        f"  {name}: IC {payload['mean_ic']:+.4f} (n_eff "
        f"{float(payload['n_eff']):.1f}), IC IR {_number(payload['ic_ir'])}, "
        f"spread {_bps(payload['spread'] * 1e4)}, turnover "
        f"{_number(payload['turnover'], 3)}"
    )


def capacity_lines(capacity: Mapping) -> list[str]:
    """ADV utilisation plus the parametric landmarks."""
    lines = [
        f"capacity: {float(capacity['gross_exposure']):.2f}x gross on "
        f"{float(capacity['capital']):.2e} of capital"
    ]
    buckets = capacity.get("buckets") or {}
    if buckets:
        lines.append(
            f"  by liquidity bucket, ADV dated {capacity.get('adv_date', 'unknown')}:"
        )
        for label, row in buckets.items():
            lines.append(
                f"  {label}: {int(row['names'])} names, gross "
                f"{float(row['gross']):.2e}, capacity "
                f"{float(row['capacity']):.2e}, capped "
                f"{float(row['capped_gross']):.2e}, utilisation "
                f"{_ratio(row['utilisation'], 'x')}"
            )
    else:
        lines.append("  no per-name ADV available; bucket utilisation not reported")
    if "break_even" in capacity:
        lines.append(
            f"  parametric: break-even {float(capacity['break_even']):.2f}x, "
            f"peak {float(capacity['peak']):.2f}x at "
            f"{_bps(float(capacity['alpha_per_date']) * 1e4)} per date "
            f"(cost coefficient {_bps(float(capacity['cost_coefficient']) * 1e4)} "
            f"at full participation, gamma {float(capacity['gamma']):.1f})"
        )
    else:
        lines.append(
            "  parametric: no positive gross alpha, so no break-even size is implied"
        )
    return lines


def _decay_lines(decay: Mapping) -> list[str]:
    """The frozen-model curve and, when it fits, its half-life."""
    curve = decay.get("curve") or {}
    if not curve:
        return [f"decay: {decay.get('note', 'no curve available')}"]
    points = ", ".join(
        f"m{int(month)} {float(value):+.4f}" for month, value in curve.items()
    )
    head = (
        f"decay: frozen ridge trained through {decay.get('training_end', '?')}, "
        f"monthly IC {points}"
    )
    if "half_life" in decay and math.isfinite(float(decay["half_life"])):
        return [
            head,
            f"  half-life {float(decay['half_life']):.1f} months "
            f"({decay['collapse']}, r2 {float(decay['r2']):.2f}, rate "
            f"{float(decay['rate']):+.4f}/month)",
        ]
    if "rate" in decay:
        return [
            head,
            f"  no half-life: the fitted curve is flat or improving (rate "
            f"{float(decay['rate']):+.4f}/month, r2 {float(decay['r2']):.2f})",
        ]
    return [head, f"  no half-life: {decay.get('note', 'the fit was refused')}"]


def report_lines(record: Mapping) -> list[str]:
    """Render one stored run as report lines, verdict first.

    Parameters
    ----------
    record:
        The run record written by :func:`alpharig.report.run_experiment`.

    Returns
    -------
    list of str
        Report lines; the first starts with PASS, SUSPECT or FAIL.
    """
    data = record["data"]
    counts = record["counts"]
    models = record["models"]
    promotion = record["promotion"]
    trials = record["trials"]
    book = record["portfolio"]
    audit = record["audit"]
    null = record["null"]

    lines = [
        f"{audit['verdict']}: run {record['run_id']} — {record['selected']} "
        f"selected over {int(counts['n_scored_dates'])} out-of-sample dates",
        f"data: {int(data['n_names'])} names x {int(data['n_dates'])} dates "
        f"({data['source']}); {len(data['quality']['issues'])} data-quality issue(s)",
    ]
    lines.extend(data["quality_lines"])
    lines.append(
        f"counts: n_eff {float(counts['n_eff']):.1f} on "
        f"{int(counts['n_scored_dates'])} dates, null SE "
        f"{float(counts['date_se']):.4f} = 1/sqrt(T); a row-counted split would "
        f"shrink every standard error by {float(counts['row_vs_date_inflation']):.1f}x"
    )
    lines.append("models (zero-cost, Stage 5 accounting):")
    lines.extend(_model_line(name, payload) for name, payload in models.items())
    lines.append(f"promotion: {promotion['reason']}")
    lines.append(
        f"null: shuffled-label mean IC {float(null['shuffled_mean_ic']):+.4f} over "
        f"5 shuffles; best-of-{int(null['n_trials'])} selection band "
        f"{float(null['selection_band']):.4f} against the same {int(counts['n_scored_dates'])} dates"
    )
    lines.append(
        f"trials: {int(trials['count'])} of {int(trials['budget'])} recorded; "
        f"deflated IC {float(trials['deflated_ic']):+.4f} "
        f"(sigma {_number(trials['sigma'], 4)}); ledger at {trials['ledger']}"
    )
    lines.append(
        f"portfolio: gross {_bps(book['gross_bps'])}, cost {_bps(book['cost_bps'])}, "
        f"net {_bps(book['net_bps'])} per date, one-way turnover "
        f"{_number(book['turnover'], 3)}, cost share "
        f"{_ratio(float(book['cost_share']) * 100.0, '%')} (band "
        f"{float(book['band']):.2f}, "
        f"capital {float(book['capital']):.2e})"
    )
    lines.extend(capacity_lines(record["capacity"]))
    lines.extend(_decay_lines(record["decay"]))
    lines.append("audit:")
    lines.extend(f"  {line}" for line in audit["lines"])
    lines.append(
        f"holdout: {'opened' if record['holdout']['opened'] else 'locked'} at "
        f"{record['holdout']['path']}"
    )
    lines.append(RESEARCH_ONLY)
    return lines
