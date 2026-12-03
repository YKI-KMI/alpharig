"""Runs and reports: one stored result, one verdict-first page.

A number that lives only in a terminal scrollback is not a research result. This
package runs the whole chain once, writes it to ``run.json`` beside the trial
ledger, and renders every command's answer from that file. The report's first
line is the audit verdict, and the data-quality warnings are repeated verbatim.
"""

from __future__ import annotations

from alpharig.report.experiment import (
    ExperimentConfig,
    load_run,
    run_directory,
    run_experiment,
    stored_ic,
)
from alpharig.report.research import research_lines
from alpharig.report.text import capacity_lines, report_lines

__all__ = [
    "ExperimentConfig",
    "capacity_lines",
    "load_run",
    "report_lines",
    "research_lines",
    "run_directory",
    "run_experiment",
    "stored_ic",
]
