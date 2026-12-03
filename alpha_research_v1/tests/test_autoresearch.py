"""Acceptance tests for Stage 10: the bounded autoresearch loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from alpharig import RESEARCH_ONLY
from alpharig.cli import app
from alpharig.report import research_lines
from alpharig.research import SIGNALS, ResearchReport, SignalSpec, autoresearch
from alpharig.research import loop as research_loop
from alpharig.synth.generator import (
    PanelSpec,
    SyntheticPanel,
    SyntheticPanelGenerator,
)

runner = CliRunner()


@pytest.fixture(scope="module")
def panel() -> SyntheticPanel:
    spec = PanelSpec(
        n_stocks=40,
        n_periods=260,
        seed=3,
        n_sectors=1,
        sector_vol_share=0.0,
        rho=0.05,
        signal_ic=0.06,
        signal_half_life=20.0,
        signal_max_lag=40,
        fat_tail_df=100.0,
        restricted_fraction=0.0,
        beta_dispersion=0.0,
    )
    return SyntheticPanelGenerator(spec).generate()


@pytest.fixture(scope="module")
def result(panel, tmp_path_factory) -> ResearchReport:
    out = tmp_path_factory.mktemp("stage10")
    return autoresearch(
        panel, out, budget=20, horizons=(1, 2, 5), min_dates=40, seed=3
    )


def test_autoresearch_stops_at_the_declared_budget(panel, tmp_path):
    report = autoresearch(
        panel, tmp_path, budget=4, horizons=(1, 2, 5), min_dates=40, seed=3
    )
    assert len(report.trials) == 4
    assert report.stopped_at_budget
    ledger = (tmp_path / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger) == 4


def test_a_budget_below_the_signal_count_stops_before_the_blend(panel, tmp_path):
    report = autoresearch(
        panel, tmp_path, budget=2, horizons=(1, 2, 5), min_dates=40, seed=3
    )
    assert len(report.trials) == 2
    assert report.stopped_at_budget
    assert all(trial.kind == "signal" for trial in report.trials)


def test_every_trial_is_recorded_in_the_ledger(result):
    ledger = Path(result.ledger)
    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(result.trials)
    ids = [trial.trial_id for trial in result.trials]
    assert len(set(ids)) == len(ids)
    payload = json.loads((ledger.parent / "autoresearch.json").read_text("utf-8"))
    assert len(payload["trials"]) == len(result.trials)
    assert len(payload["ranking"]) == len(result.ranking)
    assert payload["research_only"] is True


def test_ranking_holds_only_audited_and_promoted_trials(result):
    assert result.ranking
    assert all(
        trial.audit == "PASS" and trial.promoted for trial in result.ranking
    )
    assert result.selected is not None
    assert result.selected.startswith(result.ranking[0].name)
    assert all(
        result.ranking[position].mean_ic >= result.ranking[position + 1].mean_ic
        for position in range(len(result.ranking) - 1)
    )


def test_no_trial_is_promoted_without_the_gate(result):
    for trial in result.trials:
        if trial.kind == "signal":
            assert trial.baseline is None
        if trial.promoted and trial.kind != "signal":
            assert trial.baseline is not None
            assert trial.baseline_ic is not None


def test_capacity_is_reported_only_for_promoted_trials(result):
    assert any(trial.promoted for trial in result.trials)
    for trial in result.trials:
        if trial.capacity is not None:
            assert trial.promoted and trial.audit == "PASS"


def test_horizon_scan_covers_every_signal(result):
    assert [scan.signal for scan in result.scans] == [spec.name for spec in SIGNALS]
    for scan in result.scans:
        assert int(scan.peak_horizon) in {1, 2, 5}
        assert np.isfinite(scan.best_ic)
        assert scan.peak_horizon == int(scan.ic.idxmax())


def test_autoresearch_is_deterministic(panel, tmp_path):
    first = autoresearch(
        panel, tmp_path / "first", budget=5, horizons=(1, 2, 5), min_dates=40, seed=3
    )
    second = autoresearch(
        panel, tmp_path / "second", budget=5, horizons=(1, 2, 5), min_dates=40, seed=3
    )
    shape = lambda report: [  # noqa: E731 - a one-line projection in a test
        (
            trial.name,
            trial.horizon,
            trial.model,
            round(trial.mean_ic, 6),
            trial.audit,
        )
        for trial in report.trials
    ]
    assert shape(first) == shape(second)


def test_no_promotable_alpha_is_reported(panel, tmp_path, monkeypatch):
    def leak(returns: pd.DataFrame) -> pd.DataFrame:
        return returns.shift(-1)

    monkeypatch.setattr(
        research_loop, "SIGNALS", (SignalSpec("leak", leak),)
    )
    report = autoresearch(
        panel, tmp_path, budget=6, horizons=(1, 2, 5), min_dates=40, seed=3
    )
    assert report.ranking == ()
    assert "no promotable alpha found" in research_lines(report)[0]
    assert "the audit rejected every candidate" in report.note


def test_ml_is_tried_only_where_structure_remains(panel, tmp_path, monkeypatch):
    def noise(returns: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        return pd.DataFrame(
            rng.normal(size=returns.shape),
            index=returns.index,
            columns=returns.columns,
        )

    monkeypatch.setattr(
        research_loop, "SIGNALS", (SignalSpec("noise", noise),)
    )
    report = autoresearch(
        panel, tmp_path, budget=6, horizons=(1, 2, 5), min_dates=40, seed=3
    )
    assert not [trial for trial in report.trials if trial.model == "gbm"]


def test_ml_is_tried_where_the_baseline_clears_the_band(panel, tmp_path, monkeypatch):
    # One signal makes the best-of-1 selection band zero, so any positive IC is
    # structure and the challenger must be fitted.
    monkeypatch.setattr(research_loop, "SIGNALS", (SIGNALS[0],))
    report = autoresearch(
        panel, tmp_path, budget=2, horizons=(1, 2, 5), min_dates=40, seed=3
    )
    ml = [trial for trial in report.trials if trial.model == "gbm"]
    assert len(ml) == 1
    assert ml[0].baseline == "momentum"
    assert ml[0].trial_id == 1


def test_report_is_verdict_first_and_ends_with_the_disclaimer(result):
    lines = research_lines(result)
    assert lines[0].startswith(("PASS", "FAIL"))
    assert lines[-1] == RESEARCH_ONLY
    assert "horizon policy:" in lines[1]
    assert any(line.startswith("gate: ") for line in lines)
    assert any(line.startswith("ml: ") for line in lines)


def test_autoresearch_command_runs_end_to_end(tmp_path):
    out = tmp_path / "search"
    result = runner.invoke(
        app,
        [
            "autoresearch",
            "--out",
            str(out),
            "--stocks",
            "30",
            "--periods",
            "220",
            "--budget",
            "4",
            "--horizons",
            "1,2,5",
            "--seed",
            "5",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[0].split(":")[0] in {"PASS", "FAIL"}
    payload = json.loads((out / "autoresearch.json").read_text(encoding="utf-8"))
    assert payload["budget"] == 4
    assert len(payload["trials"]) == 4
    assert (out / "trials.jsonl").exists()
