"""Runs and reports: one stored result, one verdict-first page.

A number that lives only in a terminal scrollback is not a research result. This
package runs the whole chain once, writes it to ``run.json`` beside the trial
ledger, and renders every command's answer from that file. The report's first
line is the audit verdict, and the data-quality warnings are repeated verbatim.
"""

from __future__ import annotations

from alpharig.report.experiment import (
    CAPACITY_GAMMA,
    STATE_FEATURES,
    ExperimentConfig,
    feature_panels,
    load_run,
    run_directory,
    run_experiment,
    stored_ic,
)
from alpharig.report.text import capacity_lines, report_lines

__all__ = [
    "CAPACITY_GAMMA",
    "STATE_FEATURES",
    "ExperimentConfig",
    "capacity_lines",
    "feature_panels",
    "load_run",
    "report_lines",
    "run_directory",
    "run_experiment",
    "stored_ic",
]
