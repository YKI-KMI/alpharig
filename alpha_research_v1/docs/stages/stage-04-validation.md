# Stage 4 — Validation harness and leakage audit

**Status:** done — all acceptance tests green (12 tests in `tests/test_validation.py`,
plus the `alpharig audit` CLI smoke test).
**Depends on:** Stage 0 (`stats.effective`, `stats.overlap`), Stage 2
(`features.fold.FoldGuard`, `FeaturePipeline`), Stage 3 (`label_windows`,
`cross_sectional_ic`, `forward_returns`).
**Unblocks:** Stage 5 (the trial ledger reports against these bands), Stage 6
(causal regime labels are checked by the same audit), Stage 9 (the verdict on
line one).

## Build checklist

- [x] `validation/purged.py` — `purge_fold`, `PurgedFold`
      (with `.guard`, `.n_lost`, `.describe()`), `PurgedWalkForward`
      (`.summary()`), `lookback_window`, `shared_days`.
- [x] `validation/diagnostics.py` — `significance`, `null_ic_se`,
      `expected_max_ic`, `row_vs_date_gap`, `random_row_split`,
      `label_overlap`, `shuffled_label_null`.
- [x] `validation/audit.py` — `STAGE_ORDER`, `Finding`, `AuditReport`
      (verdict `PASS`/`SUSPECT`/`FAIL`, verdict first in `lines()`), `Audit`
      with `stage_order`, `canary`, `plausibility`, `fit_inside_fold`,
      `universe_point_in_time`.
- [x] `data/universe.py` — `PointInTimeUniverse.truncated(as_of)`, so the
      universe can be rebuilt from the rows that existed at a date.
- [x] CLI `alpharig audit` — purged walk-forward over the synthetic panel,
      five checks, verdict on line one, research-only footer.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| Day 195 purge, 231–240 embargo, first train row 241 | `test_validation.py::test_purge_and_embargo_around_a_ten_day_label` | passing |
| Invalid splits (horizon 0, non-contiguous test, negative embargo, stride < test) raise | `test_validation.py::test_split_validation` | passing |
| 500 days, H=10, embargo 10, 5 folds → 100 days lost (20%) | `test_validation.py::test_five_folds_lose_twenty_percent_of_the_calendar` | passing |
| Lookback 60 at day 205 covers 146–205 (6 days in the fold) | `test_validation.py::test_feature_lookback_purges_rows_that_reach_into_the_fold` | passing |
| N=2000, T=60, rho=0.3 → n_eff 200, null SE 0.129, ratio 44.7 | `test_validation.py::test_null_sample_size_and_deflation_numbers` | passing |
| Best of 150 noise signals at T=60 ≈ 0.41 | `test_validation.py::test_best_of_150_noise_signals_reaches_point_four` | passing |
| Shuffled labels produce a null centred on zero | `test_validation.py::test_shuffled_labels_give_a_null_centred_on_zero` | passing |
| Naive t deflated by `sqrt(h)` | `test_validation.py::test_significance_deflates_the_naive_t_by_sqrt_h` | passing |
| Random row split shares 9-day label windows; purged split shares none | `test_validation.py::test_random_row_splits_share_label_windows_and_purged_ones_do_not` | passing |
| Canary detected; leaky feature rejected; clean signal accepted | `test_validation.py::test_canary_is_detected_and_a_clean_signal_is_not_flagged` | passing |
| Scaler fitted before the split flagged; guard refuses the fit | `test_validation.py::test_scaler_fitted_before_the_split_is_flagged` | passing |
| Stage order enforced; universe PIT membership reproduced | `test_validation.py::test_stage_order_and_universe_point_in_time` | passing |
| Verdict printed first, research-only footer | `test_cli.py::test_audit_command_prints_a_verdict_first` | passing |

## Numbers the acceptance tests assert

| Quantity | Value |
|---|---|
| Test block (500-day calendar) | positions 200–230, 31 days |
| Purged before the block | positions 190–199 (day 195's label window reaches 205) |
| Last clean pre-fold train row | position 189 (label window 190–199) |
| Embargo buffer | positions 231–240 |
| First train row after the embargo | position 241 |
| `feature_lookback=60` blocks | positions 241–289 (49 rows), first allowed 290 |
| `feature_lookback=10` blocks | none, day 250 trains |
| Lookback window at day 205 | 146–205; 6 days shared with the fold |
| Days lost, 5 folds | 20 per fold, 100 total = 20.0% of 500 |
| `n_eff` at N=2000, T=60, rho=0.3 | 199.767 (the `T/rho` = 200 cap binds) |
| Null IC SE, T=60 | 0.12910 = `1/sqrt(60)` |
| Row-counted SE, 120,000 rows | 0.0028868; inflation `sqrt(2000)` = 44.72 |
| `expected_max_ic(150, 60)` | 0.40868 = `sqrt(2 ln 150)/sqrt(60)` |
| Realised best of 150 (mean of 12 searches) | 0.3649 = 2.83 SE |
| Two-name per-date IC | ±1 exactly, so SE = `1/sqrt(T)` is realised |
| Naive / corrected t (mean 0.04, sd 0.10, 60 dates, h=10) | 3.0984 / 0.9798 |
| Random row split, h=10 | max shared days 9, share 1.00 |
| Purged split, h=10 | max shared days 0, share 0.00 |
| Shuffled-label null (30 shuffles, 60×150) | mean −0.0025, sd 0.0104, range −0.027…+0.020 |
| Canary IC | 1.0000 over 259 dates |
| CLI audit on the synthetic panel | `PASS`, 5 checks, 45 out-of-sample dates, mean \|IC\| 0.1203 |

## Cut in the Stage 5 review

Three helpers were removed because nothing in the library, the CLI or a report
consumed them:

- `label_end_index(n, h)` — a parallel implementation of the arithmetic
  `purge_fold` already performs inline (`p + H >= start`), returning a `-1`
  sentinel no caller read. Its test assertion went with it; the purge is still
  pinned by the 189/190/195 boundary values above.
- `date_grouped_split` — a last-20%-of-the-calendar split, superseded by
  `PurgedWalkForward`, whose folds the rest of the system uses.
- `PurgedWalkForward.guards()` — an unused convenience over `fold.guard`.

`lookback_window` and `shared_days` were kept: they are the only statement of
the window geometry the Stage 4 acceptance criteria name (146–205 covers six
days of the 200–230 fold), and `random_row_split` is kept because it generates
the *wrong* split the row-versus-date contrast is measured against.

## Design decisions worth keeping

- **Purge on calendar positions, not rows.** A row is removed when its label
  window or feature window touches the test block, expressed as an index
  comparison (`p + H >= start`, `p - lookback + 1 <= b`). Whole dates only: a
  fold can never contain half a cross-section.
- **The embargo is separate from the purge.** The purge removes rows whose
  *windows* overlap; the embargo removes a buffer of rows whose windows do not
  overlap but whose information is still too close in time. Keeping the two
  apart is what lets the tests name 20 lost days = 10 purged + 10 embargoed.
- **Folds start at `min(horizon, n-1)`.** A fold cannot train on rows whose
  labels are not yet observable, so the first `H` dates are never training
  data. `stride = (n - start) // n_folds` makes the loss arithmetic exact:
  5 folds over 500 days with `H = embargo = 10` lose exactly 20%.
- **`1/sqrt(T)` is a declared convention, and the audit is built on it.** Names
  inside one date are not independent bets; collapsing each date to one
  observation is conservative and it is what the project reports. The
  two-name test shows the case where it is exact, and the row/date gap shows
  what a row-counted split would claim instead (44.7× too much confidence).
- **`sqrt(2 ln N)` is a ceiling, not an estimate.** The realised maximum of 150
  noise signals is 0.365 against a 0.409 band. The plausibility alarm therefore
  errs towards silence — the right error for a check whose false positive
  stops a real result.
- **The canary's pass condition is "the leak was found."** An audit probe that
  can only fail when the harness is broken is a self-test; the report says so
  explicitly ("the scoring path sees a planted leak").
- **Fit provenance is recorded, not inferred.** Every transformer stores
  `fold_id_`; the audit checks it against the fold under test and probes that a
  full-panel fit is refused. A transform with no provenance is a FAIL even if
  its numbers look fine.
- **`universe.truncated(t)` is the PIT test.** Membership at `t` is recomputed
  from rows dated at or before `t` and must be identical. A centred window or a
  full-sample quantile inside the universe rules changes the answer and fails.

## Known limits carried forward

- The audit cannot see a leak that is not in the data it is given: a stale
  exposure file, a vendor restatement, or an index-rebalance announcement used
  before its release date will pass every probe.
- `plausibility` uses a single ceiling (0.35). A genuinely strong daily
  cross-sectional signal would be flagged; that is deliberate, and clearing it
  requires an explanation, not a new threshold.
- `PurgedWalkForward` is expanding-only at this stage; rolling windows arrive
  with the refit scheduler in Stage 8.
- The universe PIT probe samples dates (5 by default) rather than checking all
  of them, so a defect confined to a handful of dates can slip through.
