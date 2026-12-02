"""Stage 9 acceptance tests: commands and reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from alpharig.cli import app
from alpharig.report import load_run, report_lines

runner = CliRunner()
VERDICTS = {"PASS", "SUSPECT", "FAIL"}
RUN_ID = "stage9-demo"


def _text(result) -> str:
    """Captured output and, where the click version keeps it apart, stderr."""
    return result.output + (getattr(result, "stderr", "") or "")


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> tuple[Path, str]:
    """One stored run, built once for every command to read."""
    root = tmp_path_factory.mktemp("runs")
    result = runner.invoke(
        app,
        [
            "run",
            "--out",
            str(root),
            "--run-id",
            RUN_ID,
            "--stocks",
            "50",
            "--periods",
            "320",
            "--seed",
            "7",
        ],
    )
    assert result.exit_code == 0, _text(result)
    return root, result.output


# ----------------------------------------------------------------------
# acceptance: the run report is verdict first and complete
# ----------------------------------------------------------------------
def test_run_writes_a_verdict_first_report_and_record(demo):
    root, output = demo
    lines = output.splitlines()
    assert lines[0].split(":")[0] in VERDICTS
    assert RUN_ID in lines[0]

    for token in (
        "n_eff",
        "row-counted",
        "models (zero-cost",
        "promotion:",
        "null:",
        "selection band",
        "trials:",
        "deflated IC",
        "portfolio:",
        "capacity:",
        "decay:",
        "audit:",
        "RESEARCH ONLY",
    ):
        assert token in output, f"report is missing {token!r}"

    stored = root / RUN_ID / "run.json"
    assert stored.is_file()
    assert (root / RUN_ID / "trials.jsonl").is_file()
    record = load_run(RUN_ID, root)
    assert record["audit"]["verdict"] in VERDICTS
    assert record["trials"]["count"] == 2
    # The synthetic panel carries release timestamps and some delisted names,
    # so no critical data defect is expected; warnings are repeated, not hidden.
    assert not any(
        issue["severity"] == "critical" for issue in record["data"]["quality"]["issues"]
    )
    # The rendered report and the stored record agree, so a reader two days
    # later sees the same first line as the terminal did.
    assert report_lines(record)[0] == lines[0]


def test_run_reads_a_declared_yaml_configuration(tmp_path: Path):
    config = Path(__file__).resolve().parents[1] / "configs" / "run_lab.yaml"
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(config),
            "--out",
            str(tmp_path),
            "--run-id",
            "yaml-run",
            "--stocks",
            "40",
            "--periods",
            "300",
            "--seed",
            "99",
        ],
    )
    assert result.exit_code == 0, _text(result)
    record = load_run("yaml-run", tmp_path)
    assert record["config"]["horizon"] == 5
    assert record["config"]["trial_budget"] == 20
    # The declaration's seed wins over the flag, and it also seeds the panel.
    assert record["config"]["seed"] == 7
    assert record["data"]["source"].endswith("seed=7")


def test_run_refuses_an_invalid_declaration(demo):
    root, _ = demo
    result = runner.invoke(
        app, ["run", "--out", str(root), "--horizon", "0", "--run-id", "bad"]
    )
    assert result.exit_code == 2
    assert "invalid run configuration" in _text(result)


# ----------------------------------------------------------------------
# acceptance: every question is answered from the stored run
# ----------------------------------------------------------------------
def test_audit_reprints_a_stored_run_verdict_first(demo):
    root, _ = demo
    result = runner.invoke(app, ["audit", RUN_ID, "--root", str(root)])
    assert result.exit_code == 0, _text(result)
    assert result.output.splitlines()[0].split(":")[0] in VERDICTS
    assert "n_eff" in result.output
    assert "canary" in result.output
    assert "RESEARCH ONLY" in result.output


def test_promote_prints_the_gate_and_its_noise_bar(demo):
    root, _ = demo
    result = runner.invoke(app, ["promote", RUN_ID, "--root", str(root)])
    assert result.exit_code == 0, _text(result)
    assert result.output.splitlines()[0].split(":")[0] in {"KEEP", "PROMOTE"}
    assert "standard error" in result.output
    assert "sub-periods won" in result.output
    assert "selected:" in result.output


def test_capacity_prints_buckets_and_the_parametric_landmarks(demo):
    root, _ = demo
    result = runner.invoke(app, ["capacity", RUN_ID, "--root", str(root)])
    assert result.exit_code == 0, _text(result)
    assert "by liquidity bucket" in result.output
    assert "utilisation" in result.output
    assert "break-even" in result.output
    assert "gamma 1.5" in result.output


def test_monitor_reads_the_stored_ic_and_lists_triage(demo):
    root, _ = demo
    result = runner.invoke(app, ["monitor", RUN_ID, "--root", str(root)])
    assert result.exit_code == 0, _text(result)
    assert "rolling IC" in result.output
    assert "triage: data fault" in result.output
    assert "triage: regime" in result.output
    assert "triage: crowding" in result.output
    assert "RESEARCH ONLY" in result.output


def test_monitor_can_read_the_other_model(demo):
    root, _ = demo
    result = runner.invoke(
        app, ["monitor", RUN_ID, "--root", str(root), "--model", "gbm"]
    )
    assert result.exit_code == 0, _text(result)
    assert "monitor: gbm from run" in result.output


# ----------------------------------------------------------------------
# acceptance: the holdout opens once
# ----------------------------------------------------------------------
def test_holdout_opens_once_and_records_the_reason(demo):
    root, _ = demo
    first = runner.invoke(
        app,
        ["holdout", RUN_ID, "--root", str(root), "--open", "--reason", "stage 9 test"],
    )
    assert first.exit_code == 0, _text(first)
    assert "opened once" in first.output

    second = runner.invoke(
        app, ["holdout", RUN_ID, "--root", str(root), "--open", "--reason", "again"]
    )
    assert second.exit_code == 1
    assert "already opened" in _text(second)

    record = json.loads((root / RUN_ID / "holdout.json").read_text(encoding="utf-8"))
    assert record["reason"] == "stage 9 test"
    assert record["n_dates"] >= 10
    stored = json.loads((root / RUN_ID / "run.json").read_text(encoding="utf-8"))
    assert stored["holdout"]["opened"] is True


# ----------------------------------------------------------------------
# acceptance: the horizon scan and the missing-run path
# ----------------------------------------------------------------------
def test_scan_horizon_reports_a_peak_and_a_recommendation():
    result = runner.invoke(
        app, ["scan-horizon", "--stocks", "50", "--periods", "320", "--seed", "9"]
    )
    assert result.exit_code == 0, _text(result)
    assert "peak IC" in result.output
    assert "recommended h=" in result.output
    assert "horizon" in result.output


def test_unknown_run_fails_with_a_message(tmp_path: Path):
    result = runner.invoke(app, ["promote", "missing", "--root", str(tmp_path)])
    assert result.exit_code == 1
    assert "no run 'missing'" in _text(result)
