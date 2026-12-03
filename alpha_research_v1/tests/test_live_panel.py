"""Live market-data tests: derivation, storage, integrity and the CLI path."""

from __future__ import annotations

import pandas as pd
import pytest
from typer.testing import CliRunner

from alpharig.cli import app
from alpharig.data.live import LivePanel
from alpharig.data.quality import DataQualityWarning

runner = CliRunner()


def _survivor_prices(panel, start_index: int = 120) -> pd.DataFrame:
    """Lab prices of names still listed at the end, from a later start date.

    A real download only contains names listed today, so the stand-in for it
    keeps just the survivors. That is what makes the survivorship warning
    fire, and it is also why every derived listing interval is open ended.
    """
    prices = panel.prices
    end = prices["date"].max()
    last = prices.groupby("ticker")["date"].max()
    survivors = last[last == end].index
    cut = panel.calendar.dates[start_index]
    return prices[
        prices["ticker"].isin(survivors) & (prices["date"] >= cut)
    ].reset_index(drop=True)


def test_live_panel_derives_returns_calendar_and_listings(panel):
    prices = _survivor_prices(panel)
    live = LivePanel.from_frames(prices, warn=False)

    assert len(live.calendar) == prices["date"].nunique()
    assert list(live.returns.columns) == ["date", "ticker", "ret"]
    assert live.returns["date"].min() > prices["date"].min()
    assert live.prices["date"].max() == live.calendar.dates[-1]
    assert list(live.membership.columns) == ["ticker", "start_date", "end_date"]
    assert live.membership["end_date"].isna().all()
    assert live.fundamentals.empty
    codes = {issue.code for issue in live.report.issues}
    assert {"survivorship_bias", "no_fundamentals"} <= codes
    assert live.report.critical()
    assert live.describe().startswith("live panel")


def test_live_panel_warns_when_it_is_built(panel):
    with pytest.warns(DataQualityWarning):
        LivePanel.from_frames(_survivor_prices(panel))


def test_live_panel_round_trip_keeps_the_snapshot(panel, tmp_path):
    live = LivePanel.from_frames(_survivor_prices(panel), warn=False)
    live.write(tmp_path / "live")

    again = LivePanel.read(tmp_path / "live")
    assert again.snapshot_hash == live.snapshot_hash
    assert len(again.returns) == len(live.returns)
    assert len(again.membership) == len(live.membership)
    assert len(again.calendar) == len(live.calendar)
    assert [issue.code for issue in again.report.issues] == [
        issue.code for issue in live.report.issues
    ]
    assert again.report.critical()


def test_live_panel_refuses_a_tampered_snapshot(panel, tmp_path):
    directory = tmp_path / "live"
    LivePanel.from_frames(_survivor_prices(panel), warn=False).write(directory)
    prices = pd.read_parquet(directory / "prices.parquet")
    prices.loc[0, "close"] = float(prices.loc[0, "close"]) * 1.5
    prices.to_parquet(directory / "prices.parquet", index=False)

    with pytest.raises(ValueError, match="snapshot"):
        LivePanel.read(directory)


def test_live_command_stores_a_download_and_the_pipeline_consumes_it(
    tmp_path, panel, monkeypatch
):
    built = LivePanel.from_frames(
        _survivor_prices(panel), source="test download", warn=False
    )
    monkeypatch.setattr(LivePanel, "fetch", lambda *args, **kwargs: built)
    out = tmp_path / "live"

    result = runner.invoke(
        app,
        [
            "live",
            "--tickers",
            "AAA,BBB",
            "--start",
            "2020-01-01",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "DATA QUALITY" in result.output
    assert "live panel" in result.output
    assert (out / "meta.json").exists()
    assert (out / "prices.parquet").exists()

    scan = runner.invoke(app, ["scan-horizon", "--data", str(out)])
    assert scan.exit_code == 0, scan.output
    assert "horizon scan on live panel" in scan.output
