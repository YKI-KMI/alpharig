# Stage 8 — Live monitoring, decay, refit

**Status:** done — 10 acceptance tests in `tests/test_monitoring.py`, full suite
160 passed.
**Depends on:** Stage 3 (`cross_sectional_ic`), Stage 7 (`backtest`, `CostModel`
for the cadence comparison).
**Unblocks:** Stage 9 (`monitor <model_id>` prints the report this stage
produces), Stage 10 (a trial whose live half-life is short is not re-promoted
on the same evidence).

## Build checklist

- [x] `monitor/decay.py` — `decay_curve` (IC by whole months after the latest
      training end), `decay_rate`, `half_life`, `fit_decay` + `DecayFit`
      (rate, `ic0`, `r2`, graceful/abrupt collapse).
- [x] `monitor/live.py` — `monitor_ic` + `MonitorReport`, `crossing_months`,
      `AlertPolicy`, `months_to_distinguish`, `factor_exposures`, `triage`.
- [x] `monitor/refit.py` — `refit_schedule`, `cadence_backtest` + `RefitChoice`,
      `ensemble_recent`.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| 0.055 → 0.019 over 15 months is 0.07086/month, 9.782-month half-life | `test_reported_ic_decay_gives_the_documented_rate_and_half_life` | passing |
| 0.06 with a 12-month half-life crosses the 0.02 alert in 19.02 months, on a date | `test_crossing_follows_from_the_half_life_and_the_alert` | passing |
| A geometric fade is graceful; one bad month is abrupt | `test_fit_decay_separates_a_graceful_fade_from_a_cliff` | passing |
| Planted 12-month half-life recovered from scored cross-sections | `test_planted_half_life_is_recovered_from_monthly_ic` | passing |
| Single-month warning present; months needed reported | `test_single_month_of_ic_warns_and_the_months_needed_are_reported` | passing |
| Alerts fire on a decayed IC; triage names the three probes | `test_alerts_fire_on_a_decayed_ic_and_triage_names_the_probes` | passing |
| Factor exposures are rank correlations | `test_factor_exposures_are_rank_correlations` | passing |
| Cadence trades freshness against turnover, decided net of cost | `test_refit_cadence_trades_freshness_against_turnover` | passing |
| Refit schedule is every cadence; ensemble averages the last books | `test_refit_schedule_is_every_cadence_and_ensembles_average_books` | passing |
| A date is attributed to the latest fit, never an earlier one | `test_decay_curve_ignores_dates_before_a_training_end` | passing |

## Numbers the acceptance tests assert

| Quantity | Value |
|---|---|
| `decay_rate(0.055, 0.019, 15)` / half-life | 0.07086 per month / 9.782 months |
| IC half-way through that decay | 0.0275 at 9.78 months |
| `crossing_months(0.06, ln2/12, 0.02)` | 19.02 months |
| Crossing date from a 2023-12-01 report | 2025-07-01 (579 days) |
| Planted IC curve | 0.10 → 0.0375 over 12 months (half-life 12) |
| Recovered from 18 months × 1,200 names | half-life 12.52 months, rate 0.0554, r2 0.807 |
| Monthly IC actually measured | 0.1055 → 0.0297 |
| Months to separate a 5% backtest IC from a 3% live IC (8% monthly dispersion) | 125.58 (~10.5 years) |
| Same test with a 4% live IC (a 1% gap) | 502.33 = 4× |
| Decayed book, 0.05 → 0.015 over six months | rate 0.2007/month, half-life 3.45 months |
| Alerts on that book | IC 0.0150 below the 0.0200 floor; half-life 3.5 below 6.0 |
| Cadence, zero cost (21 / 42 / 126) | gross 1.0000 / 0.6667 / 0.0000 bp, turnover 0.0278 / 0.0278 / 0.0040 |
| Cadence at 1% per unit traded | net −4.5556 / −4.8889 / −0.7937 bp; cost 5.5556 / 5.5556 / 0.7937 |
| Refits in 252 dates | 12 / 6 / 2 |

## Design decisions worth keeping

- **Decay is measured per month after a *training end*, not per calendar
  month.** Every scored date is attributed to the latest fit at or before it,
  so a curve can never credit an old model with a period it was not live for.
  With a June refit, October is four months old, not nine.
- **The fit is log-linear, and only on positive ICs.** A proportional fall
  should not be dominated by the first month's level, and a negative IC has no
  half-life at all; the raw curve is still available for a reader who wants it.
  Refusing the fit is better than returning a number with no meaning.
- **A cliff is not a half-life.** `DecayFit.collapse` marks a curve abrupt when
  one month carries at least half the total decline. Two very different
  situations — a model that is fading and a vendor field that broke — produce
  the same half-life and need different responses.
- **Two windows, not a regression, for the live read.** A rolling mean
  compared with the mean before it is one number, is easy to explain to a
  reader, and needs no tuning. `lambda = ln(earlier/later)/dt` and
  `ln2/lambda` then follow from the same identity as the decay curve.
- **A tiny rate is zero.** A constant IC produces a rate of ~1e-17 from
  floating-point noise; left alone it projects a crossing millions of years
  away and overflows a `Timedelta`. The `1e-9` floor is far below the precision
  of an IC and is documented rather than hidden.
- **The alert is a question, not a verdict.** `AlertPolicy` only reports
  breaches; `triage` then asks about a data fault, a regime the model never saw
  and crowding. None of those is fixed by retraining on the same data.
- **Cadence is chosen on net P&L, with the fit callback as the seam.**
  `cadence_backtest` never sees the model, only the books it returns, so it
  cannot pull a later fit into an earlier date; the schedule only decides when
  the callback is asked. The band and cost model from Stage 7 apply unchanged.
- **An ensemble is the alternative to a cadence, not a third cadence.**
  Averaging the last few books damps refit noise without pretending an old fit
  is current; its weights are equal because the data has not earned anything
  more clever.

## Cut in the Stage 9 review

- **`monitor_ic(hit_rate=...)` was an override of a number it computes.** No
  caller used it, and a value other than the window's own would describe a
  different series than the one being monitored. The report always computes the
  share of positive IC dates from the window it watched.
- **The crossing projection re-implemented `crossing_months`'s branches.** The
  two-way ternary and the function agreed, which is exactly the kind of
  duplication that stops agreeing; `monitor_ic` now calls the function once for
  any finite rate.
- **`Collapse` was exported from `alpharig.monitor` although nothing imported
  it.** The alias stays in `decay.py`, where it annotates `DecayFit.collapse`.

## Findings carried forward

- **The detection arithmetic is the finding.** A 2% IC gap at 8% monthly
  dispersion needs 126 months of evidence. Any process that retires a model on
  a two-month drawdown is reacting to noise, which is why the monitor reports
  the number instead of a verdict.
- **Rank IC adds tail noise to a planted linear decay.** The planted 12-month
  half-life is recovered as 12.52 with `r2` 0.807: the slope is right and the
  fit is deliberately not perfect, because the measurement is a rank
  correlation over 1,200 names, not the planted Pearson coefficient.
- **At 1% per unit traded, the freshest cadence loses.** 21 and 42 dates trade
  eight units of notional over the year against four for 126, so the quarterly
  refit wins by 3.76 bp a day despite earning nothing gross. The cadence
  question is a cost question.
- **A near-deterministic book blows up the net Sharpe.** With zero cost and a
  stub that is right on most days, the net return dispersion approaches zero
  and the annualised Sharpe reaches 5.8e16. That is an artefact of a stub, but
  it is also a reminder that a Sharpe on a smooth P&L is not evidence.

## Known limits

- **The monitor consumes an IC series; it does not compute live ICs.** Wiring
  it to a live data feed is a deployment concern, and the PIT store is the only
  place that may produce those dates.
- **Factor exposures are rank correlations**, not regression betas or rupee
  exposures. A real exposure needs the risk model that Stage 3 uses for
  residual targets; this is a lean indicator, and it is labelled as one.
- **Two windows is a coarse trend.** It detects a level shift well and a slow
  drift late; a state-space filter would be a new model with its own fold and
  gate, not a tweak here.
- **The cadence test's fit callback is the user's.** This stage measures the
  cost of refitting, not whether a refit is any good; that is Stage 5's gate.
- **Ensemble weights are equal and the window is a parameter.** A learned
  combination of recent fits would need its own out-of-sample comparison.
- **Nothing here decides to act.** Alerts, triage and the months-needed figure
  inform a human; the codebase still refuses to give investment advice.
- **RESEARCH ONLY.** These reports are not investment advice and must not drive
  orders or capital allocation without independent review.
