# alpharig — staged implementation plan

alpharig is built in **gated stages**. A stage starts only when the previous
stage's acceptance suite is green. Every stage adds its acceptance tests to
`tests/`, and every stage ends with a status report: what was built, which
tests passed, which checks could not run, and what is still biased.

The executable version of this plan is `src/alpharig/stages.py`; run
`alpharig stages --verbose` to print it.

## Gate protocol

1. **Build** the stage's modules behind the interfaces already fixed by
   earlier stages.
2. **Test** with the stage's acceptance tests plus the full existing suite:
   `pytest -q`.
3. **Report** the exact numbers the acceptance tests assert (rho, IC, n_eff,
   day arithmetic, capacity, …), not just "tests pass".
4. **Freeze** the interfaces other stages depend on. Changing a signal, target
   or position mapper later requires a version bump, never a silent edit.
5. **Never** relax a threshold, drop a test or loosen a gate to get green.
   A failing acceptance test is a finding, not an inconvenience.

## Status

| Stage | Slug | Status | Gate |
|---:|---|---|---|
| 0 | ground-rules | done | Shared n_eff / overlap utilities and conventions in place |
| 1 | data-layer | done | PIT join, deletion property, rho/IC recovery, adapter warnings |
| 2 | features | done | EWMA identities, interaction arithmetic, cluster importance, 780-pair refusal |
| 3 | labels | done | Rank/binary examples, overlap n_eff, horizon recovery |
| 4 | validation-audit | done | Exact purge/embargo arithmetic, 20% loss, canary and fit-before-split detection |
| 5 | models-ledger | done | Multiplicity, best-of-N deflation, keep-linear vs promote-interaction, single holdout opening |
| 6 | blending-regimes | done | Blend IC/breadth, causal regimes, hard-switch refusal |
| 7 | portfolio-costs | done | Sizing, band arithmetic, capacity break-even/peak |
| 8 | monitoring | done | Decay half-life, alert crossing, refit cadence |
| 9 | cli-reports | done | Full report with audit verdict on line one |
| 10 | autoresearch | done | Budgeted loop that can say "no promotable alpha found" |
| 11 | release | pending | `pytest -q` green, limits documented, no advice |

---

## Stage 0 — Ground rules and scaffolding

**Goal.** Make the anti-self-deception rules structural, not advisory.

**Build.**
- `stats/effective.py`: `N_eff = T*N/(1+(N-1)rho)`, cap `T/rho`,
  overlap `n/h`, overconfidence `sqrt(h)`.
- Conventions: dates not rows; point-in-time joins; fold-only preprocessing;
  purged date-grouped validation; trial ledger; locked holdout; net-of-cost
  headline; research-only outputs.
- Package skeleton, YAML + pydantic configuration, fixed seeds, data snapshot
  hashes, code version.

**Gate.** Utilities tested and imported by every later stage. Reports must
carry n_eff; code review rejects any statistic without one.

---

## Stage 1 — Data layer and synthetic lab

**Goal.** A point-in-time data layer plus a test oracle with known answers.

**Build.**
- `data/adapters.py`: adapter interface (`load_prices`,
  `load_fundamentals`, `load_universe_membership(as_of)`), CSV/Parquet
  adapter, optional yfinance adapter.
- `data/live.py`: `LivePanel` from one real download — derived returns and
  listing intervals, snapshot hash, Parquet round-trip and a refusal when a
  stored panel was edited after the download. `data/panel.py`: the typed
  `MarketPanel` surface both the synthetic lab and the live panel satisfy.
- Loud `DataQualityWarning` when a source lacks release timestamps or delisted
  names; the report header repeats every warning.
- `data/store.py`: `as_of(field, t)` returns the latest vintage with
  `release_ts <= t`; rejects look-ahead timestamps.
- `data/calendar.py`: trading-date navigation.
- `data/universe.py`: existed, trailing liquidity, not restricted, priced.
- `synth/`: N names x T periods with market + sector factors and configurable
  within-date rho, planted IC and half-life, sign-flip interaction, release
  lags, delistings, restrictions, fat tails, ground truth.
- CLI `synth` and `stages`.

**Acceptance tests.**
- Q2 EPS: Q1 1.10 visible through day 27, Q2 1.35 from day 28.
- Property: deleting rows with timestamp > t never changes any value at t.
- Synthetic panel recovers configured rho and planted IC within tolerance.
- Adapter warns on missing release timestamps and missing delisted names.
- PIT store rejects `release_ts < period_end`.
- A live download derives returns and listings, warns loudly, round-trips
  with the same snapshot hash, and is refused when edited afterwards.

**Gate.** All above green; CLI writes a panel, downloads a real one
(`alpharig live`) and reports n_eff.

---

## Stage 2 — Signal library and feature engine

**Goal.** Versioned, fold-safe signals with honest interaction and importance.

**Build.**
- Decorator registry: signals receive only pre-lagged, universe-filtered
  inputs; declare lookback, release_lag, optional half_life, version.
  Code change => version bump; old versions stay reproducible.
- Versioned exception entries for irregular data.
- Transforms: per-date cross-sectional standardise, rank, winsorise bounds
  fitted in-fold, robust scale, EWMA `lambda = 1 - 0.5**(1/h)`, beta/size
  neutralisation, lag/rolling features.
- Interaction registry: only declared `(feature, conditioner)` pairs with a
  written rationale; refuse all-pairs crossing with a warning stating the
  count it would create.
- Redundancy pruning by correlation; clustered importance via
  correlation-distance hierarchical clustering and out-of-sample
  cluster-permutation MDA. Never drop a feature on solo importance.

**Acceptance tests.**
- EWMA h=3 → lambda 0.206; h=20 → 0.034; weight 0.1 → half-life 6.6.
- Interaction with beta0=0, beta1=0.9, beta3=-1.1 → effect 0.9 at z=0,
  -0.2 at z=1, sign flip at z≈0.82.
- Four correlated momentum features + two independent: solo permutation
  small, cluster permutation largest.
- 40 features, no declared pairs → 0 interactions and a warning that all-pairs
  would create 780.

**Gate.** All above green; every transformer refuses to fit outside a train
fold.

---

## Stage 3 — Labels and targets

**Goal.** Targets with declared compatibility and honest overlap accounting.

**Build.**
- Target registry: raw, excess, residual (PIT market/sector/size/value risk
  model), vol_scaled with floored lagged EWMA, rank (uniform/Gaussian),
  binary_median, ordinal_quintile. Each declares compatible position mappers;
  direction/binary + magnitude sizing raises.
- Winsorising and Huber-loss options.
- Per-signal horizon scan over 1/2/5/10/20/60 periods; store peak and
  recommended horizon with the signal.
- `label_start` / `label_end` on every label; `n_eff = n/h`, overconfidence
  `sqrt(h)`, non-overlapping sampling, uniqueness weights.

**Acceptance tests.**
- Adding a constant to one date's returns leaves that date's rank targets
  unchanged.
- Returns +8,+1,-2,+3,-6 → ranks A=1,D=2,B=3,C=4,E=5; binary-above-median
  A and D only (median +1).
- Squared-return share of +8 is 64/114 = 56%.
- 1,250 rows at h=20 → n_eff 62.5, factor 4.47; 1,500 rows, h=15, naive
  t=3.0 → ≈0.77.
- Horizon scan with planted peak at 7 days recommends 7 ± tolerance.
- Vol scaling uses only data up to t.

**Gate.** All above green; incompatible target/mapper pairs raise.

---

## Stage 4 — Validation harness and leakage audit

**Goal.** The stage that makes fooling ourselves difficult. Most important.

**Build.**
- `PurgedWalkForward`: expanding/rolling train, whole-date test folds,
  per-row `label_end`, `feature_lookback`, `embargo`; purge rows whose label
  window or lookback touches the test fold; block the embargo buffer.
- Standing diagnostics: random-row CV vs date-grouped CV gap; shuffled-label
  null (≈0); embargo 0 vs H; naive vs n_eff-corrected t.
- `alpharig audit`: canary next-period-return feature; fit-inside-fold
  assertions for every transformer; stage-graph ordering; universe PIT check
  (`PointInTimeUniverse.truncated`); "too good" plausibility bounds.
- Cross-sectional null SE `1/sqrt(T)`.

**Acceptance tests.**
- 10-day label, test days 200–230: days 190–199 purged (day 195's label
  window reaches 205), day 189 trains, embargo blocks 231–240, first allowed
  train row after the embargo is 241.
- 500 days, H=10, embargo 10, 5 folds → 20 days lost per fold, 100 in total
  (20%), and test + train + lost = 500 in every fold.
- Feature lookback 60 at day 205 covers 146–205, 6 days inside the block;
  with `feature_lookback=60` the first train row after the embargo is 290
  (250 and 289 are lookback-blocked), against 241 with lookback 10.
- N=2000, T=60, rho=0.3 → n_eff 200 (the `T/rho` cap binds); null IC SE
  0.129 = `1/sqrt(T)`, the breadth-collapsed convention a two-name
  cross-section realises exactly (per-date IC is ±1); row-counted SE 0.00289,
  so a row split inflates t by 44.7 = `sqrt(2000)`.
- Best of 150 noise features at T=60 → ceiling `sqrt(2 ln 150)/sqrt(60)` =
  0.409; the realised mean maximum over twelve searches is 0.365 (2.8 SE).
  The formula is a ceiling, so the plausibility alarm errs towards silence.
- Canary detected at IC 1.0000 over 259 dates; a scaler that fits before the
  split is flagged for missing fold provenance and a forward-return feature
  is rejected by the plausibility bound.

**Gate.** All above green; audit runs on any saved result.

---

## Stage 5 — Models, baseline gate, trial ledger

**Goal.** ML only when it beats linear by more than noise.

**Build.**
- Ridge baseline on identical features/splits. LightGBM (shallow, strongly
  regularised), optional small MLP.
- Metrics: rank IC, IC IR, top-minus-bottom spread, turnover, net-of-cost
  Sharpe, always with n_eff-corrected significance.
- Promotion gate: beat ridge by more than the IC-difference standard error
  computed on effective samples **and** win a majority of sub-periods;
  otherwise "keep linear".
- Append-only trial ledger (JSONL): config hash, split ids, scores, chained
  hashes so a record cannot be edited or removed, and a budget declared before
  the search that stops it when exhausted.
- Deflated reporting: `sigma*sqrt(2 ln N)`. Fixed search budget declared
  before the search; stop when exhausted.
- Holdout locked and excluded from loaders unless `--open-holdout` is passed
  once; record hash and timestamp.

**Deferred.** Grouped and per-asset fitting modes. Both change the fitting
unit rather than the gate: a per-asset model has no cross-section, so its
natural metric is a time-series IC (Stage 8's monitoring), and grouped pooling
belongs with the blend and orthogonalisation work in Stage 6. The pooled mode
with group *features* (sector, size, liquidity) is supported today, since it is
the same design.

**Acceptance tests.**
- 20 null configs at 5% → family-wise false positive 0.6415 (≈0.64).
- sigma=0.15: N=10 → band 0.3219 (+0.32), N=200 → 0.4883 (+0.49); a 0.60 score
  deflates to 0.2781 at 10 trials and 0.1117 at 200, and a 0.40 score goes
  negative at 200.
- Linear-only synthetic → keep linear (ridge IC 0.2265 vs GBM 0.2195, delta
  −0.0070 = −0.64 SE, 1/4 sub-periods).
- Sign-flip interaction → promote the GBM (ridge −0.0433, GBM +0.2042, delta
  +0.2474 = +3.25 SE on n_eff 80, 3/4 sub-periods).
- A gain that clears the magnitude bar but wins one of four sub-periods stays
  linear, and so does a gain of half a standard error.
- Holdout opens once; second attempt raises; the record names the hash.

**Gate.** All above green; ledger rejects edits and stops at budget.

---

## Stage 6 — Blending, orthogonalisation, regimes

**Goal.** Combine signals without double-counting; label regimes causally.

**Build.**
- Blenders: equal weight (mandatory), hierarchical by signal family.
- Pre-blend per-date sequential/symmetric orthogonalisation. Effective breadth
  `IC_blend = IC*sqrt(n/(1+(n-1)rho))`.
- Regimes: threshold, k-means (trailing refit, states ordered by level) and a
  two-state Gaussian HMM; filtered probabilities only, then hysteresis.
- Report flip rate, expected duration `1/(1-p)`, implied switching cost;
  count independent episodes and refuse hard switching below the configured
  minimum (default 8), falling back to soft conditioning.
- `Audit.regime_causality`: rebuild every sampled label from truncated data.

**Deferred.** Ridge and GBM blenders. A blender is a combination rule with its
own fold comparison, which is the Stage 5 promotion gate again; equal weight
and the family hierarchy cover the acceptance criteria, and a learned blender
would have to clear that gate before it displaced them. Soft conditioning
(the fallback when hard switching is refused) produces a probability, not a
portfolio weight: wiring it into positions is Stage 7's.

**Acceptance tests.**
- 8 signals, IC 0.025, rho 0.05 → blend IC 0.0609, 5.9259 effective signals;
  rho 0.2 → 0.0456 and 3.3333; rho 0 → 0.0707 = `0.025*sqrt(8)`.
- Three clones of one factor with two independent signals: each clone is worth
  1/6 of the blend rather than 1/5, and the family blend's IC is 0.9309 against
  the naive blend's 0.8519.
- Sequential orthogonalisation leaves the first clone at full variance (1.0011)
  and cuts the copies to 0.0576 and 0.0467; the symmetric version cuts all
  three to 0.0428–0.0547, i.e. down to their idiosyncratic parts.
- Median-hovering series → threshold flips 50.7% of days (2.0-day duration,
  1276 bp/yr of switching cost); HMM with a 0.98 stay probability → 2.0% flips
  and a 50.0-day duration.
- 3 crisis episodes with minimum 8 → hard-switch refusal; 10 episodes allows
  the switch.
- Centred-window regime labels rejected by the audit, as is any rule that
  cannot label a date without data from the future.

**Gate.** All above green.

---

## Stage 7 — Positions, costs, capacity

**Goal.** Net-of-cost P&L only.

**Build.**
- Mappers declared before the backtest and immutable after: rank, z-score,
  capped z (clip c), optional vol scaling; compatibility with the target type
  delegated to `TargetSpec.check_mapper`.
- No-trade band: trade only if `|p_target - p_held| > kappa*c`; default trade
  to the band edge, option to trade fully. The per-instrument band comes from
  the cost model: `c / a` for a quadratic holding cost `0.5*a*gap**2`.
- Turnover penalty inside the fit (`fused_ridge`, a pull towards the previous
  coefficients), tuned on net-of-cost walk-forward with every candidate shown.
- Cost model: half-spread, commission, square-root impact.
- Capacity: `alpha - c*Q**gamma`; break-even `(alpha/c)**(1/gamma)`;
  profit-max `(alpha/(c*(1+gamma)))**(1/gamma)`; 7.5% ADV position limit;
  report by liquidity bucket.

**Conventions.** Turnover is one-way, `0.5*sum(|dw|)`, as in Stage 5; cost is
charged on *traded* notional at `0.5*spread + commission + k*sqrt(participation)`,
so a switch pays twice and the figure is more conservative than Stage 5's. The
backtest takes one book-wide participation (impact is per name and belongs to
the capacity report); that assumption is stated rather than hidden.

**Acceptance tests.**
- Scores 2.1, 0.3, -0.2 → top-to-middle weight ratio 7.0; clipped at 1.5 → 5.0,
  with middle-to-bottom unchanged at -1.5.
- score 1.5, vol 0.30, capital 1 crore → 10,00,000 (10% of capital, 3% of vol).
- n = 10 → maximum single-name z 2.8458; uncapped that name is 100% of a
  gross-2 book, capped at 1.5 it is 69.03%.
- Path 100,103,98,101,96,99, band 4, start 100 → zero trades; band 0 → five; a
  drift of 4 a date trades at the band edge thereafter.
- Holding `0.5*a*g**2`, a = 0.02, cost 0.40/unit, gap 60 → band 20, size 40;
  saving 16 against 12 for trading the whole gap.
- alpha 0.5%, c = 0.05, gamma = 1.5 → break-even 4.6416, peak 2.5198. (The two
  values follow from `alpha/c = 10`; the criterion's pair is read as 50 bp of
  alpha against a 5 bp cost coefficient, and the stage document says so.)
- Capacity profit is zero at break-even, positive and unimodal at the peak,
  negative at twice break-even; 7.5% of ADV caps a 2 crore position in a
  10 crore ADV name to 75 lakh, and the illiquid bucket reports 13.3x its limit.
- Square-root impact: 5.0 bp linear, 13.0 bp at 4% participation, 45.0 bp at
  100%; four times the size is twice the impact.
- Turnover penalty: the fit moves monotonically towards its anchor and returns
  it under an infinite penalty; the tuner picks the best net row of its own
  table, and at 150 bp prefers a quiet book earning nothing (-3.75 bp) to a
  flipping book earning 200 bp a day (-396.25 bp).
- The opening book is charged; a band cuts the cost of an oscillating book.

**Gate.** All above green.

---

## Stage 8 — Live monitoring, decay, refit

**Goal.** Detect decay before P&L does, and triage before retraining.

**Build.**
- `monitor/decay.py`: `decay_curve` (IC at 1, 2, 3… whole months after each
  training end, each date attributed to the latest fit at or before it),
  `decay_rate`, `half_life`, and `fit_decay` (log-linear exponential fit with
  rate, `ic0`, `r2` and a graceful/abrupt collapse verdict).
- `monitor/live.py`: rolling-window `monitor_ic`, `crossing_months`, the
  `AlertPolicy` floors, `months_to_distinguish` (two-sample power on monthly
  IC), `factor_exposures` (rank correlation, not a beta) and `triage`
  (data fault, regime, crowding) before retrain/resize/retire.
- `monitor/refit.py`: `refit_schedule`, `cadence_backtest` (one fit callback
  at several cadences, each book held between refits and compared net of
  cost), and `ensemble_recent` as the alternative to choosing a cadence.

**Conventions.** Rates are per month, `lambda = ln(IC_earlier / IC_later)/dt`
and `half-life = ln2/lambda`; a flat or improving IC has an infinite half-life
and no crossing. The rolling window defaults to 126 trading dates (six months)
and the elapsed span between the two windows to `window/21` months, overridable
with `months_per_window` for a monthly series. Rates below `1e-9` per month are
treated as zero: an IC is measured to about `1e-4`, so anything smaller is
noise dressed as a projection. A window under 42 scored dates carries the
single-month warning, and a name missing from one ensemble book is averaged
over the books that have it.

**Acceptance tests.**
- IC 0.055 → 0.019 over 15 months → lambda 0.07086, half-life 9.782 months.
- IC 0.06, half-life 12, alert 0.02 → crossing 19.02 months (2025-07-01 from a
  December 2023 report date); a higher alert is crossed sooner, an IC already
  below the alert has crossed, and a flat IC never does.
- A planted `0.10 * 2**(-m/12)` IC curve scored through
  `cross_sectional_ic` recovers a 12.52-month half-life (r2 0.807, graceful)
  from 18 months of 1,200-name cross-sections; five flat months then one drop
  is classified abrupt instead of being given a half-life.
- A 20-date window warns about a single month; 126 dates do not. A 2% IC gap
  with 8% monthly dispersion needs 125.58 months at 80% power, and halving the
  gap quadruples it: P&L confirms, it never detects.
- A decayed book (0.05 → 0.015 over six months) trips both the 0.020 IC floor
  and the 6.0-month half-life floor at a 3.5-month half-life.
- Refit cadence: at zero cost 21 dates wins (1.00 bp gross against 0.67 and
  0.00); at 1% per unit traded 126 dates wins (-0.79 bp against -4.56 and
  -4.89), because 21 and 42 trade 8 units of notional against 126's 4.

**Gate.** All above green.

---

## Stage 9 — CLI and reports

**Goal.** One command per question; the audit verdict on line one.

**Commands.** `synth`, `live`, `scan-horizon`, `run [--config run.yaml]`,
`audit [run_id]`, `promote <run_id>`, `capacity <run_id>`,
`monitor <run_id> [--model]`, `holdout <run_id> [--open]`, `stages`.
`autoresearch` arrives with Stage 10; a command that does not run end-to-end is
not shipped early to make the list look complete. `run`, `audit`,
`scan-horizon` and `autoresearch` also take `--data <dir>`: the same pipeline
on a real panel downloaded by `alpharig live`.

**Build.**
- `report/experiment.py`: `ExperimentConfig` (declared before a number is
  seen, loadable from YAML), `run_experiment` (features -> purged folds ->
  ridge/GBM on identical rows -> promotion gate -> net-of-cost book -> ADV
  capacity -> frozen-model decay study -> five audit probes) writing `run.json`
  and the trial ledger, plus `load_run` / `stored_ic` for every later command.
- `report/text.py`: the verdict-first report — data-quality warnings verbatim,
  n_eff and the row-vs-date gap, models at zero cost, the gate with its noise
  bar, the shuffled-label null and best-of-N band, trial count and deflated IC,
  gross/cost/net with turnover, capacity, the decay curve, the audit block.
- `cli.py`: one command per question, every stored-run command reading
  `run.json` instead of re-running the pipeline.

**Conventions.** Model spread and turnover are zero-cost (Stage 5 accounting);
the headline P&L is Stage 7's three-way split. Capacity reports ADV utilisation
against the 7.5% limit and the parametric break-even/peak in participation
units. The decay study fits one frozen ridge on the first 60% of the calendar,
so a curve that mixes refits is never used to answer "how fast did this model
fade"; monthly IC is printed even when it is too noisy to fit a half-life, and
the reason is printed with it. When a YAML declaration is supplied it wins over
the flags, and its seed drives the panel as well as the models.

**Acceptance tests.** Eleven in `tests/test_report.py`. A run writes
`run.json`, `trials.jsonl` and a report whose first line is PASS/SUSPECT/FAIL
with every required section; re-rendering the stored record reproduces that
first line exactly. `audit <run_id>` re-prints the stored verdict first and the
n_eff; `promote` prints the gate with its standard error; `capacity` prints
bucket utilisation and break-even; `monitor` prints the rolling IC and the three
triage probes; `holdout --open` opens once and refuses the second attempt;
`scan-horizon` reports a peak and a recommendation; a YAML declaration is
honoured; a missing run exits 1 with a message; an invalid declaration exits 2.

Measured on the demo run (50 names, 320 dates, seed 7): 75 out-of-sample dates,
n_eff 15.0, null SE 0.1155, row-split inflation 7.1x; ridge IC 0.1612 against
GBM 0.1278, gate keeps ridge at -0.0334 = -1.83 SE with 1/4 sub-periods;
shuffled-label null -0.0006 and selection band 0.1360; 2 of 20 trials, deflated
IC 0.1083; gross 91.74 bp, cost 0.34 bp, net
91.41 bp a day at turnover 0.034; the illiquid bucket at 5.02x its limit,
break-even 1.74x, peak 0.94x;
decay months 0.0596..0.1671 with no half-life (rate -0.1128, r2 0.16); audit
PASS on five probes.

**Gate.** All above green.

---

## Stage 10 — Automation loop

**Goal.** Run the whole process under a budget without moving goalposts.

**Build.**
- `research/loop.py`: `SignalSpec` (a builder plus whether its level is the
  information), `autoresearch` — scan horizons per signal with Stage 4's
  `scan_horizons`, score each signal on its own peak horizon, mark the
  strongest audited signal as the incumbent, build a ridge blend of every
  signal at the incumbent's horizon, gate the blend against that incumbent,
  try a GBM challenger only where the ridge baseline clears the best-of-N
  selection band, and audit every candidate with the five Stage 2 probes.
- Every evaluation is written to the append-only trial ledger *before* its
  audit runs, so the deflation and best-of-N numbers include the trial being
  judged. The declared budget stops the loop; it is never widened.
- `report/research.py`: the verdict-first report. `PASS` with the best
  promotable candidate, or `FAIL: no promotable alpha found`; then the
  horizon policy, every signal's scan, the audited ranking with break-even
  size for promoted candidates, the gate's reason and whether ML was tried.
- `alpharig autoresearch --out --budget --horizons` writes `trials.jsonl`
  and `autoresearch.json` beside the report.

**Conventions.** Capacity is the parametric break-even at
`alpha/c` (gamma 1.5) of the candidate's own net-of-cost book, and only
promoted candidates carry one. An IC at `h=1` and an IC at `h=5` measure
different targets, so trials are compared only on the same horizon — the
blend is judged against the incumbent at the incumbent's horizon, never
across horizons. The backtest spread is twice the one-way cost, so the
half-spread equals it.

**Acceptance tests.** Thirteen in `tests/test_autoresearch.py`. The budget
stops the loop (`budget=4` gives four trials and a `stopped` line; `budget=2`
stops before the blend); every trial is in the ledger and `autoresearch.json`;
ranking holds only audited, promoted candidates in IC order; no non-signal
is promoted without a baseline; capacity appears only on promoted candidates;
the scan covers every signal and its peak is the curve's maximum; two runs
with the same seed give identical trials; a planted leak fails the audit and
the report says "no promotable alpha found"; noise never triggers a GBM
trial, while a one-signal run (band zero) does trigger and gates it; the
report is verdict-first with the disclaimer last; the CLI runs end to end.

Measured on the demo run (50 names, 320 dates, seed 7, budget 20): four
trials — momentum@h5 IC 0.1607, reversal@h5 0.1536, volatility@h2 -0.0352,
blend@h5 0.1759, which the gate keeps (+0.0195 = +0.99 SE) — so momentum
is the only promotable candidate. Scans peak at h=5 for momentum (0.1607 on
305 dates, n_eff 61.0) and reversal (0.1575 on 312 dates), h=2 for volatility
(0.0017). ML is not tried: the ridge IC 0.1607 sits inside the best-of-4
selection band 0.1923 at 75 scored dates, and the report says so.

**Gate.** All above green.

---

## Stage 11 — Release and definition of done

**Goal.** The system is trustworthy enough to say "no".

**Checks.**
- `pytest -q` green, including every acceptance test in this document.
- Synthetic matrix: finds planted signal; rejects pure noise; catches canary
  and fit-before-split; keeps linear on linear-only data; promotes ML on
  interaction data.
- README documents installation, every command, and free-data limits
  (survivorship, restatements, missing release timestamps, revised adjusted
  prices, missing delisting returns).
- Nothing in the codebase gives investment advice; every report carries the
  research-only disclaimer.

**Gate.** All checks above.
