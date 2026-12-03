"""alpharig command line interface."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from pydantic import ValidationError

from alpharig import RESEARCH_ONLY, __version__
from alpharig.data.live import LivePanel
from alpharig.data.panel import MarketPanel
from alpharig.data.quality import (
    DataQualityReport,
    check_fundamentals,
    check_membership,
    check_prices,
)
from alpharig.features.transforms import (
    CrossSectionalZScore,
    FeaturePipeline,
    Winsorizer,
)
from alpharig.labels import cross_sectional_ic, forward_returns, scan_horizons
from alpharig.models import HoldoutError, LockedHoldout, config_hash
from alpharig.monitor import monitor_ic, triage
from alpharig.report import (
    ExperimentConfig,
    capacity_lines,
    load_run,
    report_lines,
    research_lines,
    run_directory,
    run_experiment,
    stored_ic,
)
from alpharig.research import autoresearch as run_research
from alpharig.stages import format_plan
from alpharig.synth.generator import PanelSpec, SyntheticPanel, SyntheticPanelGenerator
from alpharig.validation import Audit, PurgedWalkForward

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Leakage-proof automated cross-sectional equity alpha research.",
)


def _panel(
    panel: Optional[Path],
    data: Optional[Path],
    stocks: int,
    periods: int,
    seed: int,
) -> tuple[MarketPanel, str]:
    """Load a saved panel or generate the single-sector lab panel.

    The generated panel has one sector: a run report is about the pipeline, and
    a sector factor would add one more explanation for every number in it.
    Delistings are left at their default so the membership history is real and
    the survivorship check has something to pass on.

    ``data`` names a real panel downloaded by ``alpharig live`` and wins over
    ``panel``: the same pipeline runs on real markets, on the snapshot hash the
    download recorded.
    """
    if data is not None:
        live = LivePanel.read(data)
        return live, live.describe()
    if panel is not None:
        return SyntheticPanel.read(panel), f"panel {panel}"
    spec = PanelSpec(
        n_stocks=stocks,
        n_periods=periods,
        seed=seed,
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
    return SyntheticPanelGenerator(spec).generate(), f"synthetic panel seed={seed}"


def _returns(data: MarketPanel) -> pd.DataFrame:
    """Wide returns panel of a synthetic panel."""
    return (
        data.returns.pivot(index="date", columns="ticker", values="ret")
        .sort_index()
        .astype(float)
    )


@app.command()
def synth(
    out: Path = typer.Option(
        Path("data/synth"), "--out", "-o", help="Directory for the generated panel."
    ),
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="YAML PanelSpec; CLI flags override it."
    ),
    stocks: Optional[int] = typer.Option(None, "--stocks", help="Number of names."),
    periods: Optional[int] = typer.Option(None, "--periods", help="Number of periods."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed."),
    rho: Optional[float] = typer.Option(
        None, "--rho", help="Target mean within-date correlation."
    ),
    signal_ic: Optional[float] = typer.Option(
        None, "--signal-ic", help="Planted cross-sectional IC at lag 1."
    ),
    half_life: Optional[float] = typer.Option(
        None, "--half-life", help="Planted signal decay half-life in periods."
    ),
    interaction: bool = typer.Option(
        False, "--interaction", help="Flip the planted signal in high-vol regimes."
    ),
    freq: Optional[str] = typer.Option(None, "--freq", help="D (business days) or M (month ends)."),
) -> None:
    """Generate a synthetic panel with known ground truth."""
    payload: dict[str, object] = (
        PanelSpec.from_yaml(config).model_dump() if config is not None else {}
    )
    overrides: dict[str, object] = {
        "n_stocks": stocks,
        "n_periods": periods,
        "seed": seed,
        "rho": rho,
        "signal_ic": signal_ic,
        "signal_half_life": half_life,
        "freq": freq,
    }
    payload.update({key: value for key, value in overrides.items() if value is not None})
    if interaction:
        payload["interaction"] = True
    try:
        spec = PanelSpec(**payload)
    except ValidationError as exc:
        typer.echo(f"Invalid panel specification:\n{exc}", err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(RESEARCH_ONLY)
    typer.echo(f"alpharig {__version__} — synthetic lab")
    panel = SyntheticPanelGenerator(spec).generate()
    paths = panel.write(out)

    quality = DataQualityReport()
    quality.extend(check_prices(panel.prices, panel.membership))
    quality.extend(check_fundamentals(panel.fundamentals))
    quality.extend(check_membership(panel.membership))
    for line in quality.header_lines():
        typer.echo(line)
    quality.warn_all()

    truth = panel.truth
    n_dates = len(panel.calendar)
    typer.echo(
        f"panel: {spec.n_stocks} names x {n_dates} periods ({spec.freq}), "
        f"seed={spec.seed}, sectors={spec.n_sectors}"
    )
    typer.echo(
        f"within-date rho: target {truth.rho_target:.3f} | expected "
        f"{truth.rho_expected:.3f} | realized {truth.rho_realized:.3f}"
    )
    typer.echo(
        f"planted IC: target {truth.signal_ic_target:.3f} | realized "
        f"{truth.signal_ic_realized:.3f} (rank {truth.signal_rank_ic_realized:.3f}), "
        f"half-life {truth.signal_half_life:g}"
    )
    if spec.interaction:
        # A sign-flipping signal has a near-zero unconditional IC by design: the
        # two regimes cancel. Reporting only the pooled number would look like a
        # failed experiment when the structure is in fact exactly where it was
        # planted, so the conditional ICs are shown side by side.
        typer.echo(
            f"conditional IC (sign-flip interaction): calm {truth.ic_low_vol:+.3f} | "
            f"high-vol {truth.ic_high_vol:+.3f} | pooled {truth.signal_ic_realized:+.3f}"
        )
        typer.echo(
            "  the pooled IC is not the target for this panel: the interaction is "
            "only visible conditional on the regime, and any unconditional model "
            "should be expected to find nothing."
        )
    typer.echo(
        f"n_eff = {truth.n_eff:,.1f} effective observations "
        f"(rows = {n_dates * spec.n_stocks:,}, T={n_dates}, N={spec.n_stocks}, "
        f"rho={truth.rho_realized:.3f})"
    )
    typer.echo(
        f"delistings: {len(truth.delistings)} | restrictions: "
        f"{len(truth.restrictions)} | excess kurtosis: {truth.realized_kurtosis:.2f}"
    )
    typer.echo(f"wrote {len(paths)} files under {out}")
    if quality.critical():
        typer.echo(
            "WARNING: critical data-quality defects were found; treat every "
            "downstream result as biased.",
            err=True,
        )


@app.command()
def audit(
    run: Optional[str] = typer.Argument(
        None, help="Stored run id; omit to audit the harness itself."
    ),
    panel: Optional[Path] = typer.Option(
        None, "--panel", "-p", help="Saved synthetic panel directory; generated if omitted."
    ),
    data: Optional[Path] = typer.Option(
        None, "--data", "-d", help="Saved live panel from `alpharig live`; wins over --panel."
    ),
    stocks: int = typer.Option(80, "--stocks", help="Names when generating a panel."),
    periods: int = typer.Option(260, "--periods", help="Periods when generating a panel."),
    seed: int = typer.Option(11, "--seed", help="Seed when generating a panel."),
    root: Path = typer.Option(Path("runs"), "--root", help="Directory holding stored runs."),
) -> None:
    """Run the leakage audit, or re-print a stored run's audit, verdict first."""
    if run is not None:
        try:
            record = load_run(run, root)
        except FileNotFoundError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        for line in record["audit"]["lines"]:
            typer.echo(line)
        counts = record["counts"]
        typer.echo(
            f"run {run}: {int(counts['n_scored_dates'])} out-of-sample dates, "
            f"n_eff {float(counts['n_eff']):.1f}; record at "
            f"{run_directory(run, root) / 'run.json'}"
        )
        typer.echo(RESEARCH_ONLY)
        return
    if data is not None:
        subject_panel = LivePanel.read(data)
        subject = subject_panel.describe()
    elif panel is not None:
        subject_panel = SyntheticPanel.read(panel)
        subject = str(panel)
    else:
        spec = PanelSpec(n_stocks=stocks, n_periods=periods, seed=seed)
        subject_panel = SyntheticPanelGenerator(spec).generate()
        subject = f"synthetic panel seed={seed}"

    returns = (
        subject_panel.returns.pivot(index="date", columns="ticker", values="ret")
        .sort_index()
        .astype(float)
    )
    calendar = returns.index
    horizon = 5
    momentum = returns.rolling(20, min_periods=10).sum().shift(1)
    split = PurgedWalkForward(
        calendar, horizon=horizon, embargo=horizon, n_folds=5, test_size=10
    )
    target = forward_returns(returns, horizon)
    scored_ic: list[pd.Series] = []
    audit_fold = split.folds[-1].guard
    for fold in split.folds:
        pipeline = FeaturePipeline(
            [Winsorizer(0.01, 0.99), CrossSectionalZScore(clip=3.0)],
            name=f"audit-{fold.guard.fold_id}",
        )
        pipeline.fit(momentum, fold.guard)
        scored = pipeline.transform(momentum).loc[fold.guard.test_dates]
        scored_ic.append(
            cross_sectional_ic(scored, target.loc[fold.guard.test_dates])
        )
    ic = pd.concat(scored_ic)
    # The last fold's pipeline is the one `fit_inside_fold` probes.
    audit_pipeline = pipeline

    audit_run = Audit(subject)
    audit_run.stage_order(("data", "features", "labels", "validation"))
    audit_run.canary(returns)
    audit_run.plausibility(ic, n_trials=1)
    audit_run.fit_inside_fold(audit_pipeline.transforms, momentum, audit_fold)
    audit_run.universe_point_in_time(subject_panel.universe(), calendar)
    report = audit_run.report()

    for line in report.lines():
        typer.echo(line)
    typer.echo(
        f"scored {len(ic)} out-of-sample dates across {len(split.folds)} purged "
        f"folds; last fold {audit_fold.describe()}"
    )
    typer.echo(RESEARCH_ONLY)


@app.command()
def stages(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show goals and gates."),
) -> None:
    """Print the stage plan and its current status."""
    typer.echo(format_plan(verbose=verbose))


@app.command("live")
def live(
    tickers: str = typer.Option(
        ..., "--tickers", "-t", help="Comma-separated symbols, e.g. AAPL,MSFT,NVDA."
    ),
    start: str = typer.Option(..., "--start", help="First date, e.g. 2023-01-01."),
    end: Optional[str] = typer.Option(None, "--end", help="Last date; today if omitted."),
    out: Path = typer.Option(
        Path("data/live"), "--out", "-o", help="Directory for the downloaded panel."
    ),
    interval: str = typer.Option(
        "1d", "--interval", help="yfinance interval, e.g. 1d, 1wk, 1mo."
    ),
    fundamentals: bool = typer.Option(
        False,
        "--fundamentals",
        help="Also download quarterly fundamentals (one request per ticker).",
    ),
    lag: int = typer.Option(
        90, "--lag", help="Assumed release lag when fundamentals carry none, in days."
    ),
) -> None:
    """Download a real market panel and store it for the research commands.

    yfinance is a convenience source: delisted names are missing, prices are
    revised retroactively and fundamentals carry no release timestamps. Every
    defect is printed and stored in ``meta.json``; none is repaired. Pass the
    output directory to ``run --data``, ``audit --data``, ``scan-horizon --data``
    or ``autoresearch --data``.
    """
    symbols = [symbol.strip().upper() for symbol in tickers.split(",") if symbol.strip()]
    if not symbols:
        typer.echo("at least one ticker is required", err=True)
        raise typer.Exit(code=2)
    try:
        panel = LivePanel.fetch(
            symbols,
            start,
            end,
            interval=interval,
            fundamentals=fundamentals,
            assumed_release_lag_days=lag,
        )
    except (ImportError, ValueError, OSError) as exc:
        typer.echo(f"live download failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(RESEARCH_ONLY)
    typer.echo(f"alpharig {__version__} — live market data")
    for line in panel.report.header_lines():
        typer.echo(line)
    panel.report.warn_all()
    paths = panel.write(out)
    typer.echo(panel.describe())
    typer.echo(f"wrote {len(paths)} files under {out}")
    typer.echo(f"run on it with: alpharig run --data {out}")
    if panel.report.critical():
        typer.echo(
            "WARNING: critical data-quality defects were found; treat every "
            "downstream result as biased.",
            err=True,
        )


@app.command("scan-horizon")
def scan_horizon(
    panel: Optional[Path] = typer.Option(
        None, "--panel", "-p", help="Saved synthetic panel directory; generated if omitted."
    ),
    data: Optional[Path] = typer.Option(
        None, "--data", "-d", help="Saved live panel from `alpharig live`; wins over --panel."
    ),
    stocks: int = typer.Option(80, "--stocks", help="Names when generating a panel."),
    periods: int = typer.Option(320, "--periods", help="Periods when generating a panel."),
    seed: int = typer.Option(11, "--seed", help="Seed when generating a panel."),
) -> None:
    """Scan holding horizons for momentum and report the peak."""
    data, source = _panel(panel, data, stocks, periods, seed)
    returns = _returns(data)
    momentum = returns.rolling(20, min_periods=10).sum().shift(1)
    try:
        scan = scan_horizons(
            momentum,
            returns,
            horizons=(1, 2, 5, 10, 20),
            min_dates=40,
            name="momentum",
        )
    except ValueError as exc:
        typer.echo(f"horizon scan refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(RESEARCH_ONLY)
    typer.echo(f"horizon scan on {source}")
    typer.echo(scan.describe())
    typer.echo(scan.as_frame().round(4).to_string(index=False))


@app.command("run")
def run_command(
    out: Path = typer.Option(Path("runs"), "--out", "-o", help="Run directory."),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Name for this run."),
    config_file: Optional[Path] = typer.Option(
        None, "--config", "-c", help="YAML ExperimentConfig; it wins over the flags."
    ),
    panel: Optional[Path] = typer.Option(
        None, "--panel", "-p", help="Saved synthetic panel directory; generated if omitted."
    ),
    data: Optional[Path] = typer.Option(
        None, "--data", "-d", help="Saved live panel from `alpharig live`; wins over --panel."
    ),
    stocks: int = typer.Option(60, "--stocks", help="Names when generating a panel."),
    periods: int = typer.Option(320, "--periods", help="Periods when generating a panel."),
    seed: int = typer.Option(7, "--seed", help="Seed when generating a panel."),
    horizon: int = typer.Option(5, "--horizon", help="Forward-return horizon."),
    folds: int = typer.Option(4, "--folds", help="Purged test blocks."),
    test_size: int = typer.Option(20, "--test-size", help="Dates per test block."),
    cost_bps: float = typer.Option(5.0, "--cost-bps", help="One-way cost per unit traded."),
    band: float = typer.Option(0.05, "--band", help="No-trade band in weight units."),
    capital: float = typer.Option(1e7, "--capital", help="Book value behind the weights."),
    trial_budget: int = typer.Option(20, "--trial-budget", help="Declared search budget."),
) -> None:
    """Run the whole chain and write a verdict-first report and run.json."""
    try:
        if config_file is not None:
            config = ExperimentConfig.from_yaml(config_file)
            # One seed drives the panel and the models; when a declaration is
            # supplied it is the declaration's seed, not the flag's.
            seed = config.seed
        else:
            config = ExperimentConfig(
                horizon=horizon,
                n_folds=folds,
                test_size=test_size,
                cost_bps=cost_bps,
                band=band,
                capital=capital,
                trial_budget=trial_budget,
                seed=seed,
            )
    except (OSError, ValueError) as exc:
        typer.echo(f"invalid run configuration: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    identifier = run_id or (
        f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-"
        f"{config_hash(asdict(config))[:6]}"
    )
    data, source = _panel(panel, data, stocks, periods, seed)
    try:
        record = run_experiment(
            data, config, out / identifier, identifier, source=source
        )
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"run failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for line in report_lines(record):
        typer.echo(line)


@app.command()
def promote(
    run: str = typer.Argument(..., help="Run id."),
    root: Path = typer.Option(Path("runs"), "--root", help="Directory holding stored runs."),
) -> None:
    """Print the promotion gate's verdict for a stored run."""
    try:
        record = load_run(run, root)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    promotion = record["promotion"]
    verdict = "PROMOTE" if promotion["promoted"] else "KEEP"
    typer.echo(f"{verdict}: {promotion['reason']}")
    typer.echo(
        f"delta IC {float(promotion['delta_ic']):+.4f} against a "
        f"{float(promotion['delta_se']):.4f} standard error on n_eff "
        f"{float(record['counts']['n_eff']):.1f}; "
        f"{int(promotion['subperiod_wins'])}/{int(promotion['subperiods'])} "
        "sub-periods won"
    )
    typer.echo(f"selected: {record['selected']}; audit {record['audit']['verdict']}")
    typer.echo(RESEARCH_ONLY)


@app.command()
def capacity(
    run: str = typer.Argument(..., help="Run id."),
    root: Path = typer.Option(Path("runs"), "--root", help="Directory holding stored runs."),
) -> None:
    """Print the capacity section of a stored run."""
    try:
        record = load_run(run, root)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for line in capacity_lines(record["capacity"]):
        typer.echo(line)
    typer.echo(RESEARCH_ONLY)


@app.command()
def monitor(
    run: str = typer.Argument(..., help="Run id."),
    root: Path = typer.Option(Path("runs"), "--root", help="Directory holding stored runs."),
    model: Optional[str] = typer.Option(
        None, "--model", help="Model name; defaults to the run's selected model."
    ),
    window: int = typer.Option(126, "--window", help="Maximum rolling window in dates."),
) -> None:
    """Re-read a stored run's IC series as a live monitor report."""
    try:
        record = load_run(run, root)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    name = model or str(record["selected"])
    try:
        ic = stored_ic(record, name)
    except KeyError as exc:
        typer.echo(f"run {run} has no model {name!r}", err=True)
        raise typer.Exit(code=1) from exc
    # A stored run may hold under six months of IC; the window is then half the
    # history, so the comparison window still has dates to compare against.
    span = max(2, min(int(window), len(ic) // 2 or len(ic)))
    report = monitor_ic(ic, window=span, alert_ic=0.02)
    typer.echo(RESEARCH_ONLY)
    typer.echo(f"monitor: {name} from run {run} ({len(ic)} scored dates, window {span})")
    typer.echo(report.describe())
    if report.alerts:
        for alert in report.alerts:
            typer.echo(f"ALERT: {alert}")
    else:
        typer.echo("no alert thresholds breached")
    for probe in triage(report):
        typer.echo(f"triage: {probe}")


@app.command()
def holdout(
    run: str = typer.Argument(..., help="Run id."),
    root: Path = typer.Option(Path("runs"), "--root", help="Directory holding stored runs."),
    open_: bool = typer.Option(
        False, "--open", help="Open the holdout once; there is no second chance."
    ),
    reason: str = typer.Option("", "--reason", help="Why it is being opened; recorded."),
) -> None:
    """Show or open a run's single-use holdout."""
    try:
        record = load_run(run, root)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    payload = record["holdout"]
    lock = LockedHoldout(payload["path"], payload["dates"])
    if not open_:
        typer.echo(
            f"holdout {'open' if lock.is_open else 'locked'}: {lock.n_dates} "
            f"dates at {lock.path}"
        )
        typer.echo(RESEARCH_ONLY)
        return
    try:
        dates = lock.open(reason=reason or "opened via alpharig holdout")
    except HoldoutError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    payload["opened"] = True
    path = run_directory(run, root) / "run.json"
    path.write_text(
        json.dumps(record, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    typer.echo(
        f"holdout opened once: {len(dates)} dates "
        f"{dates[0].date()}..{dates[-1].date()}, hash {lock.holdout_hash[:12]}"
    )
    typer.echo(f"record: {lock.path}")
    typer.echo(RESEARCH_ONLY)


@app.command()
def autoresearch(
    out: Path = typer.Option(
        Path("runs/autoresearch"),
        "--out",
        "-o",
        help="Directory for the trial ledger and the search report.",
    ),
    panel: Optional[Path] = typer.Option(
        None, "--panel", "-p", help="Saved synthetic panel directory; generated if omitted."
    ),
    data: Optional[Path] = typer.Option(
        None, "--data", "-d", help="Saved live panel from `alpharig live`; wins over --panel."
    ),
    stocks: int = typer.Option(60, "--stocks", help="Names when generating a panel."),
    periods: int = typer.Option(320, "--periods", help="Periods when generating a panel."),
    seed: int = typer.Option(7, "--seed", help="Seed for the panel and the challenger."),
    budget: int = typer.Option(
        20, "--budget", help="Declared trial budget; the loop stops there."
    ),
    horizons: str = typer.Option(
        "1,2,5", "--horizons", help="Comma-separated horizons to scan."
    ),
) -> None:
    """Search signals, horizons and models under a declared trial budget."""
    data, _ = _panel(panel, data, stocks, periods, seed)
    try:
        grid = tuple(int(value) for value in horizons.split(",") if value.strip())
    except ValueError as exc:
        typer.echo(f"invalid horizons: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    try:
        report = run_research(data, out, budget=budget, horizons=grid, seed=seed)
    except ValueError as exc:
        typer.echo(f"autoresearch refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for line in research_lines(report):
        typer.echo(line)


@app.command()
def version() -> None:
    """Print the alpharig version."""
    typer.echo(f"alpharig {__version__}")


if __name__ == "__main__":  # pragma: no cover
    app()
