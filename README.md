# alpharig

**Leakage-proof automated cross-sectional equity alpha research.**

alpharig is a research framework whose first job is not to find alpha. Its
first job is to make it hard to fool ourselves. Point-in-time data, purged
date-grouped validation, fold-only preprocessing, an append-only trial ledger,
a single-use holdout and a leakage audit are designed into the plumbing rather than bolted on at the end. Stages 0–10 exist today: the validation
harness, the audit that tries to make each result fail, the model gate that has
to be beaten by more than noise, the blending and regime machinery that stops
one idea from being counted three times or dated with the future, and the
position, cost and capacity layer that only reports a P&L once it has paid to
trade.

> **Research only.** Nothing in this repository is investment advice. Outputs
> must not be used to place orders or manage capital without independent
> review.

## Stage status

The build is split into gated stages; see [`docs/STAGES.md`](docs/STAGES.md)
and run `alpharig stages --verbose`.

| Stage | Area | Status |
|---:|---|---|
| 0 | Ground rules and scaffolding | done |
| 1 | Data layer and synthetic lab | done |
| 2 | Signal library and feature engine | done |
| 3 | Labels and targets | done |
| 4 | Validation harness and leakage audit | done |
| 5 | Models, baseline gate, trial ledger | done |
| 6 | Blending, orthogonalisation, regimes | done |
| 7 | Positions, costs, capacity | done |
| 8 | Live monitoring, decay, refit | done |
| 9 | CLI and reports | done |
| 10 | Automation loop | done |
| 11 | Release and definition of done | pending |

## Verify

Every stage is accepted by the same suite; no threshold is relaxed to reach
green. The suite currently holds 189 tests and finishes in about 80 seconds.

```bash
pytest -q
alpharig stages --verbose
```

## Install

Requires Python 3.11+.

```bash
python -m pip install -e ".[dev]"
```

Optional real-data adapter:

```bash
python -m pip install -e ".[yfinance]"
```

## Quickstart (Stage 1)

Generate the synthetic oracle panel and inspect its ground truth:

```bash
alpharig synth --out data/synth --config configs/synth_lab.yaml
```

Override any parameter:

```bash
alpharig synth --out data/synth_small --stocks 100 --periods 250 \
  --seed 3 --rho 0.3 --signal-ic 0.05 --half-life 20
```

Run the test suite:

```bash
pytest -q
```

Show the stage plan:

```bash
alpharig stages --verbose
```

## Running on real data

The synthetic lab is the only place the right answer is known. To look at
real markets, download a real panel once and point the same pipeline at it:

```bash
python -m pip install -e ".[yfinance]"
alpharig live --tickers AAPL,MSFT,NVDA,AMZN --start 2023-01-01 --out data/live
alpharig run --data data/live --horizon 5 --folds 4
alpharig autoresearch --data data/live --budget 20
alpharig scan-horizon --data data/live
```

`alpharig live` downloads daily closes and volumes, derives returns and
listing intervals, writes the canonical Parquet tables plus `meta.json`
(source, fetch time, snapshot hash, data-quality report) and prints every
data-quality warning. `--fundamentals` additionally downloads quarterly
fundamentals (one request per ticker) and marks their release timestamps as
assumed. The `--data` directory is accepted by `run`, `audit`,
`scan-horizon` and `autoresearch`; nothing is fetched implicitly during a
run, and a stored panel whose prices no longer match its snapshot hash is
refused.

The live path inherits the free-source limits below and repeats them in
every report: survivorship bias (yfinance lists only today's names),
retroactively revised prices, and assumed fundamental release lags. A live
number is a price-only, survivorship-biased estimate until a point-in-time
vendor feed replaces it.

## What Stage 1 provides

- **Point-in-time store** (`alpharig.data.store.PointInTimeStore`). Every
  value at date `t` comes from the latest row with `release_ts <= t`. A bare
  date means end of day, so a release dated that day is visible. Rows whose
  release precedes their period end are rejected outright.
- **Trading calendar** (`alpharig.data.calendar.TradingCalendar`). All date
  arithmetic is trading-day arithmetic.
- **Point-in-time universe** (`alpharig.data.universe.PointInTimeUniverse`).
  Existence, trailing ADV, restrictions and price availability, all computed
  from data at or before `t`.
- **Adapters** (`alpharig.data.adapters`). CSV/Parquet and optional yfinance.
  Missing release timestamps are filled with a declared conservative lag and
  raise a critical `DataQualityWarning`; a price panel with no delisted names
  raises a survivorship warning. The same text is repeated in every report
  header.
- **Synthetic lab** (`alpharig.synth`). N names x T periods with market and
  sector factors, configurable within-date correlation, planted signal IC and
  half-life, an optional sign-flip in high-volatility regimes, realistic
  fundamental release lags, delistings, restrictions and fat tails. Ground
  truth is stored with the panel, so later stages can test whether they
  recover what was planted.
- **Effective sample size** (`alpharig.stats`). `N_eff` and overlap
  corrections are shared utilities, not report-time afterthoughts.

## What Stage 2 provides

- **Versioned signal registry** (`alpharig.features.registry`). A signal
  declares its name, version, lookback, family and release lag. Re-registering
  the same `(name, version)` with different source raises
  `SignalVersionError`, so a stored score always names the code that made it.
- **Point-in-time inputs** (`alpharig.features.inputs`). A signal receives a
  `SignalInputs` object truncated at `as_of` and masked to the investable
  universe. The future is not hidden from the signal; it is absent.
- **Fold-safe transforms** (`alpharig.features.transforms`). Cross-sectional
  z-score and rank, in-fold winsoriser, robust scaler, neutraliser, lag,
  rolling statistics and EWMA with `lambda = 1 - 0.5 ** (1 / half_life)`.
  `fit` requires a `FoldGuard` and raises if the frame reaches into the test
  window: there is no warn-and-continue path.
- **Declared interactions only** (`alpharig.features.interactions`). Every
  `(feature, conditioner)` pair needs a written rationale. With 40 features and
  nothing declared, the registry builds zero columns and reports that all-pairs
  crossing would have created 780.
- **Redundancy pruning** (`alpharig.features.redundancy`). Hierarchical
  clustering on correlation distance, one medoid per cluster. Importance is
  never used to drop a feature.
- **Cluster permutation importance** (`alpharig.features.importance`).
  Correlated features are shuffled together, and solo importance is labelled
  report-only, because a clone left alone in a correlated family looks
  worthless precisely when the family is doing all the work.

## What Stage 3 provides

- **Target registry with declared compatibility** (`alpharig.labels.targets`).
  Raw, excess, residual, volatility-scaled, rank (ordinal/uniform/Gaussian),
  binary-median and ordinal-quintile targets. A direction-only target rejects
  any mapper that sizes by magnitude, so `binary_median` with `zscore` raises
  `TargetCompatibilityError` instead of producing a meaningless backtest.
- **Label windows on every target** (`label_start`, `label_end`). A target
  knows which dates its return spans; Stage 4's purge consumes exactly that.
- **Overlap accounting** (`alpharig.labels.overlap`). `n_eff = n / horizon`,
  overconfidence `sqrt(h)`, mean label uniqueness and non-overlapping sampling.
  A naive t of 3.0 on 1,500 rows at h=15 is worth 0.77.
- **Horizon scan** (`alpharig.labels.scan`). Rank IC over 1/2/5/10/20/60
  periods, the peak, and a parabola-refined recommendation stored on the
  signal with `SignalRegistry.record_horizon`.
- **Robustness** (`winsorise_cross_section`, `huber_weights`, `squared_share`).
  The +8 in `+8, +1, -2, +3, -6` carries 64/114 = 56% of the squared
  variation, which is why a raw target is winsorised or fitted with a Huber
  loss rather than plain least squares.

## What Stage 4 provides

- **Purged, embargoed walk-forward** (`alpharig.validation.purged`). Rows whose
  label window or feature lookback touches the test block are removed, whole
dates only: 5 folds over 500 days with a 10-day label and 10-day embargo lose
  exactly 20% of the calendar, and every lost day is accounted for.
- **Standing diagnostics** (`alpharig.validation.diagnostics`). Null IC
  standard error `1/sqrt(T)`, the best-of-N noise band `sqrt(2 ln N)/sqrt(T)`,
  the row-versus-date confidence gap (`sqrt(N)`), a shuffled-label null and the
  naive-versus-corrected t.
- **The audit** (`alpharig.validation.audit`). Five probes that try to make a
  result fail: canary (plant tomorrow's return and require the scoring path to
  find it), plausibility (reject a too-good IC), fit-inside-fold (every
  transform must carry the fold it was fitted in, and a full-panel fit must be
  refused), stage order, and universe point-in-time membership.
- **CLI** (`alpharig audit`). Runs the whole harness on a synthetic panel and
  prints `PASS`, `SUSPECT` or `FAIL` on line one, then the finding that
  justifies it.

```bash
alpharig audit --stocks 80 --periods 260 --seed 11
```

## What Stage 5 provides

- **A fold-safe baseline and candidate** (`alpharig.models.estimators`).
  `RidgeBaseline` sets the bar; `GbmModel` is shallow (depth 3, 7 leaves),
  heavily regularised and subsampled so that it cannot buy an edge with
  variance. Both refuse a design that reaches outside the fold's training
  dates, and both record the fold they were fitted in.
- **Honest metrics** (`alpharig.models.metrics`). Rank IC with an
  overlap-corrected t-statistic on `n_eff = n_dates / horizon`, IC IR,
  top-minus-bottom spread, turnover and net-of-cost Sharpe, per fold and pooled.
- **A promotion gate** (`alpharig.models.gate`). A candidate replaces the
  baseline only if the *paired* IC difference clears one standard error on
  effective samples **and** it wins a majority of sub-periods. The verdict names
  which test failed: "keep ridge" is the normal answer.
- **An append-only trial ledger** (`alpharig.models.ledger`). JSONL records
  chained by hash, so an edited score or a removed trial is detected when the
  ledger is opened; repeated trial ids are refused and a declared budget stops
  the search. Deflation is `sigma * sqrt(2 ln N)`: 0.32 at ten trials and 0.49
  at two hundred for `sigma = 0.15`.
- **A single-use holdout** (`alpharig.models.holdout`). The dates are hashed
  when the lock is created, nothing can read them before `open()`, and the
  opening record (hash, size, timestamp, reason) makes a second look
  impossible.

```python
from alpharig.models import TrialLedger, promotion_gate

ledger = TrialLedger("runs/trials.jsonl", budget=20)
decision = promotion_gate(ridge.ic, gbm.ic, horizon=5)
ledger.record("gbm-depth3", config, split_ids=fold_ids, scores={"mean_ic": gbm.mean_ic})
print(decision.describe())
```

## What Stage 6 provides

- **Effective breadth** (`alpharig.selection.blend`).
  `IC_blend = IC * sqrt(n / (1 + (n-1) rho))`: eight signals of IC 0.025 at
  `rho = 0.05` are worth 5.93 independent ones and 0.0609; at `rho = 0.2`,
  3.33 and 0.0456.
- **Equal weight and family blends** (`equal_weight_blend`, `family_blend`).
  Equal weight inside a family, equal weight across families, so three clones
  of one idea are worth one sixth of the blend rather than three fifths
  (family IC 0.9309 against 0.8519 for the naive blend).
- **Per-date orthogonalisation** (`selection.orthogonalise`). Sequential
  Gram-Schmidt for marginal information given the earlier signals, and
  symmetric leave-one-out for how much of each signal is new. Both act across
  names on a date; orthogonalising across time would destroy the
  cross-section.
- **Causal regimes** (`selection.regimes`, `selection.hmm`). Threshold rules,
  a trailing-window k-means, and a two-state Gaussian HMM whose probability is
  filtered — parameters fitted on the training window, forward pass only.
  Hysteresis turns a hovering probability into a state: a raw threshold flips
  50.7% of days, the same rule behind 0.6/0.4 hysteresis does not, and an HMM
  with a 0.98 stay probability flips 2.0% of days with a 50-day duration.
- **Episode accounting and hard-switch refusal** (`summarise_regime`,
  `switching_decision`). Flip rate, expected duration, implied switching cost
  and independent episodes; below eight episodes the regime may condition
  softly but may not switch.
- **A causality audit** (`Audit.regime_causality`). Every sampled label is
  rebuilt from data truncated at its own date. A centred window fails; so does
  any rule that cannot label a date without the future.

```python
from alpharig.selection import family_blend, switching_decision, summarise_regime

blend = family_blend(signals, families)
summary = summarise_regime(labels)
print(summary.describe())                 # flips, duration, episodes, cost
print(switching_decision(summary).mode)   # "hard" or "soft"
```

## What Stage 7 provides

- **Declared mappers** (`alpharig.portfolio.ScoreMapper`). Rank, z-score,
  capped z and volatility scaling, frozen at construction and checked against
  the target that fed the model: a direction-only target cannot drive a
  magnitude mapper. The cap compresses concentration — one extreme name in a
  ten-name book reaches a z of 2.85 and takes the whole two-times-gross book,
  and 69% of it at a 1.5 cap — while leaving the middle of the cross-section
  alone (top-to-middle 7.0 raw, 5.0 capped).
- **Volatility-budget sizing** (`vol_scaled_position`). A 1.5 score on a 30%
  volatility name takes 10% of a 1 crore book and contributes 3% of annual
  volatility.
- **No-trade bands** (`alpharig.portfolio.bands`). The band is derived, not
  tuned: with a quadratic holding cost `0.5*a*gap**2` and a linear cost `c` per
  unit, trading stops at `gap = c/a`. Gap 60 with `a = 0.02` and `c = 0.40`
  gives a band of 20 and a trade of 40, saving 16 against 12 for closing the
  whole gap. A path that stays inside the band trades zero times.
- **A cost model with impact** (`CostModel`). Half-spread, commission and
  `k*sqrt(participation)`: 5 bp linear, 13 bp at 4% of ADV, 45 bp at 100%.
- **Capacity** (`alpharig.portfolio.capacity`). `alpha - c*Q**gamma` with
  break-even `(alpha/c)**(1/gamma)` and peak `(alpha/(c*(1+gamma)))**(1/gamma)`:
  at `alpha/c = 10` and `gamma = 1.5`, 4.64 and 2.52. Plus the 7.5% ADV limit
  and a liquidity-bucket report, because capacity is set by the illiquid names.
- **A turnover penalty inside the fit** (`fused_ridge`), pulled towards the
  previous coefficients and tuned on net-of-cost walk-forward
  (`tune_turnover_penalty`), with every candidate in the returned table.
- **Net-of-cost P&L** (`backtest`). Gross, cost and net reported separately,
  turnover measured on the book actually held after any band, and the opening
  book charged.

```python
from alpharig.portfolio import CostModel, ScoreMapper, backtest

mapper = ScoreMapper(kind="zscore", clip=1.5, gross=2.0)
weights = mapper.apply(scores)                 # declared before the P&L is seen
result = backtest(weights, forward, CostModel(spread_bps=6, commission_bps=2))
print(result.describe())                       # gross, cost, net, turnover
```

## What Stage 8 provides

- **Decay curves** (`alpharig.monitor.decay`). IC at 1, 2, 3… whole months
  after each training end, each date attributed to the latest fit at or before
  it, plus a log-linear exponential fit: 0.055 → 0.019 over fifteen months is
  0.0709 per month, a 9.8-month half-life. The fit also says *how* it fell —
  gracefully, or one month carrying half the decline — because a fading model
  and a broken vendor field are not the same problem.
- **A live read** (`monitor_ic`). Rolling six-month IC against the six months
  before it, the implied rate and half-life, and the projected date the IC
  crosses the 0.02 cost-covering level: 0.06 on a 12-month half-life crosses in
  19 months. Turnover, IC hit rate and factor exposures travel with it.
- **Alerts that lead somewhere** (`AlertPolicy`, `triage`). IC, half-life and
  turnover thresholds raise an alert; the checklist then asks about a data
  fault, a disliked regime and crowding before anything is retrained, resized
  or retired.
- **Honest noise accounting** (`months_to_distinguish`). A 2% IC gap with 8%
  monthly dispersion needs 126 months of evidence at 80% power, and a window
  under two months says so instead of reporting a trend. P&L confirms; it never
  detects.
- **Refit cadence on net P&L** (`cadence_backtest`). One fit callback at 21, 42
  and 126 dates, each book held between refits: at zero cost the freshest wins
  with 1.00 bp a day gross; at 1% per unit traded the quarterly refit wins at
  −0.79 bp against −4.56, because it trades half the notional.
  `ensemble_recent` averages the last few fits as the alternative to choosing a
  cadence.

## What Stage 9 provides

- **One stored run per experiment** (`alpharig run`). Features, purged folds,
  ridge and GBM on identical rows, the promotion gate, the net-of-cost book,
  ADV-based capacity, a frozen-model decay study and the five audit probes,
  all written to `run.json` beside the trial ledger. A declaration can live in
  YAML (`configs/run_lab.yaml`); every later command reads the record instead
  of re-running anything.
- **A verdict-first report** (`report_lines`). Line one is PASS / SUSPECT /
  FAIL; then the data-quality warnings verbatim, n_eff against the row-counted
  alternative (7.1x inflation on the demo), model IC at zero cost, the gate with
  its standard error, the shuffled-label null and best-of-N band, the trial
  count with the deflated IC, gross/cost/net with turnover, capacity
  utilisation, the decay curve and the full audit block.
- **One command per question.** `audit <run>` re-prints the stored verdict,
  `promote <run>` the gate, `capacity <run>` the bucket table and break-even
  size, `monitor <run>` the rolling IC with the triage checklist,
  `holdout <run> --open` the single-use holdout, plus `scan-horizon`, `synth`
  and `stages`.
- **Measured on the demo run** (50 names, 320 dates, seed 7): ridge IC 0.1612
  against GBM 0.1278, so the gate keeps ridge (−0.0334 = −1.83 SE, 1/4
  sub-periods); deflated IC 0.1083 after 2 of 20 trials; net 91.41 bp a day
  after 0.34 bp of cost at 0.034 turnover; the illiquid bucket sits at 5.02x
  its 7.5% limit, with break-even 1.74x and peak 0.94x.

## What Stage 10 provides

- **One bounded search** (`alpharig.research.autoresearch` via
  `alpharig autoresearch`). Momentum, reversal and realised volatility are
  each horizon-scanned with Stage 4's fit-free IC; each is then scored at its
  own peak horizon under the purged harness. The strongest audited signal is
  the incumbent; a ridge blend of all three is gated against it at the same
  horizon, and a GBM challenger is fitted only where the ridge baseline
  clears the best-of-N selection band.
- **An append-only ledger written before the audit.** Every evaluation is
  recorded first, so the deflation and best-of-N numbers count the trial
  being judged. The declared `--budget` stops the loop; nothing widens it.
- **A verdict-first report.** `PASS` with the best promotable candidate, or
  `FAIL: autoresearch — no promotable alpha found`. Then the horizon policy,
  each signal's scan, the audited ranking (break-even size only on promoted
  candidates), the gate's reason and whether ML was tried.
- **Measured on the demo run** (50 names, 320 dates, seed 7, budget 20):
  momentum@h5 IC 0.1607, reversal@h5 0.1536, volatility@h2 −0.0352, and a
  blend@h5 at 0.1759 that the gate keeps (+0.0195 = +0.99 SE), so momentum
  is the only promotable candidate. ML is not tried: 0.1607 sits inside the
  best-of-4 band 0.1923 at 75 scored dates.

## Repository layout

```
alpharig/
  pyproject.toml
  README.md
  configs/                 # YAML experiment configs
  docs/STAGES.md           # gated implementation plan
  docs/stages/             # per-stage working checklists
  src/alpharig/
    data/                  # adapters, PIT store, universe, calendar, quality
    synth/                 # synthetic oracle generator
    stats/                 # effective sample size, panel statistics
    features/              # signals, transforms, interactions, redundancy
    labels/                # targets, label windows, overlap, horizon scan
    validation/            # purged walk-forward, diagnostics, leakage audit
    models/                # ridge/GBM, promotion gate, trial ledger, holdout
    selection/             # blending, orthogonalisation, causal regimes
    portfolio/             # mappers, no-trade bands, costs, capacity
    monitor/               # decay curves, live IC monitor, refit cadence
    report/                # stored runs and the verdict-first report
    research/              # the bounded autoresearch loop
    stages.py              # executable stage registry
    cli.py
  tests/
```

Later stages add the release gate (Stage 11).

## Data-source limits (free sources)

Free and semi-free equity data cannot support an unbiased study on its own.
alpharig does not hide this:

- **Survivorship.** yfinance returns only tickers listed today and silently
  drops delisted names. Any backtest built on it overstates returns. alpharig
  warns and repeats the warning in the report header.
- **Restatements.** Fundamental values are revised. Without a vintage column,
  old results cannot be reproduced and point-in-time joins are approximate.
- **Missing release timestamps.** yfinance fundamentals have period ends but
  no release dates. alpharig fills a conservative assumed lag and marks the
  run critical: results are look-ahead biased until a real PIT source is used.
- **Revised price history.** Adjusted prices are recalculated with today's
  split/dividend factors; historical levels are not what an investor saw.
- **Missing delisting returns.** Free panels often omit the final delisting
  return, which is usually negative and large.
- **No intraday timestamps.** Same-day releases are assumed visible at the
  close of that day.

The synthetic generator exists because it is the only dataset where the right
answer is known. It is a test oracle, not evidence about real markets.

## Ground rules encoded in the codebase

- Count dates, not rows: every reported statistic carries `N_eff`.
- Point-in-time everywhere: `period_end`, `release_ts`, `vintage` on every
  fundamental row; per-field lags.
- Preprocessing is fitted inside training folds only.
- Validation is date-grouped, purged, embargoed and walk-forward.
- ML replaces the linear baseline only when the paired IC difference clears its
  own noise band and wins a majority of sub-periods.
- Every evaluated configuration is logged; reported scores are deflated for
  the number of trials.
- The holdout opens once, with a recorded hash and timestamp.
- A too-good result is a leak until the audit says otherwise.
- Net-of-cost P&L is the only headline.
- Everything is reproducible from config, seed, data snapshot hash and code
  version.
