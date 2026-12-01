# Stage 5 — Models, baseline gate, trial ledger

**Status:** done — 14 acceptance tests in `tests/test_models.py`, full suite
127 passed.
**Depends on:** Stage 2 (`FoldGuard`, `FeaturePipeline`, transforms), Stage 3
(`forward_returns`, `excess_returns`, `cross_sectional_ic`), Stage 4
(`PurgedWalkForward`, `Significance`, `significance`).
**Unblocks:** Stage 6 (the blenders compare against this ridge baseline and
report through the same ledger), Stage 9 (`promote <run_id>`), Stage 10 (the
autoresearch loop stops at the declared budget).

## Build checklist

- [x] `models/design.py` — `stack_panels` (wide panels to a date-major
      `(date, name)` design), `fold_rows`, `to_wide`.
- [x] `models/estimators.py` — `FoldSafeModel` (fit refuses a design that
      reaches outside the fold's training dates, records `fold_id_`),
      `RidgeBaseline`, `GbmModel`.
- [x] `models/metrics.py` — `FoldScore`, `ModelScore` (pooled IC with
      overlap-corrected `significance()`), `long_short_weights`,
      `score_predictions` (IC, IC IR, top-minus-bottom spread, turnover,
      net-of-cost Sharpe).
- [x] `models/gate.py` — `promotion_gate`, `PromotionDecision`: paired IC
      difference cleared against `std(delta) / sqrt(n_eff)` **and** a majority
      of contiguous sub-periods.
- [x] `models/ledger.py` — `TrialLedger` (append-only JSONL, hash chain,
      duplicate-id refusal, declared budget), `config_hash`,
      `multiplicity_band`, `deflated_score`, `family_wise_false_positive`.
- [x] `models/holdout.py` — `LockedHoldout` with `HoldoutLocked` and
      `HoldoutAlreadyOpened`; the opening record carries the date hash, size,
      timestamp and reason.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| Linear-only panel keeps the baseline | `test_models.py::test_linear_only_panel_keeps_the_linear_baseline` | passing |
| Generator's latent-score flip is still linear in momentum, so keep ridge | `test_models.py::test_generator_sign_flip_stays_linear_in_trailing_returns` | passing |
| Sign-flip interaction promotes the GBM | `test_models.py::test_sign_flip_interaction_promotes_the_gbm` | passing |
| sigma=0.15: N=10 → 0.32, N=200 → 0.49; deflation can go negative | `test_models.py::test_best_of_n_noise_deflates_a_score` | passing |
| 20 null configs at 5% → 0.64 family-wise | `test_models.py::test_twenty_null_configs_at_five_percent` | passing |
| Broad consistent gain promotes | `test_models.py::test_gate_promotes_a_broad_consistent_gain` | passing |
| Gain smaller than one standard error keeps linear | `test_models.py::test_gate_rejects_a_gain_smaller_than_its_own_noise` | passing |
| Gain carried by one sub-period of four keeps linear | `test_models.py::test_gate_rejects_a_gain_carried_by_one_subperiod` | passing |
| Undefined or too-short comparison raises | `test_models.py::test_gate_refuses_an_undefined_or_short_comparison` | passing |
| Holdout opens once and records its hash | `test_models.py::test_holdout_opens_once_and_records_its_hash` | passing |
| Ledger records trials and rejects edits | `test_models.py::test_ledger_records_trials_and_rejects_edits` | passing |
| Ledger stops at the declared budget | `test_models.py::test_ledger_stops_at_the_declared_budget` | passing |
| Models refuse to fit outside a fold | `test_models.py::test_models_refuse_to_fit_outside_a_fold` | passing |
| Perfect predictions score a unit IC with `n_eff = n/h` | `test_models.py::test_perfect_predictions_score_a_unit_ic` | passing |

## Numbers the acceptance tests assert

| Quantity | Value |
|---|---|
| `multiplicity_band(0.15, 10)` | 0.3219 (`sigma*sqrt(2 ln 10)`) |
| `multiplicity_band(0.15, 200)` | 0.4883 |
| `deflated_score(0.60, 0.15, 10 / 200)` | +0.2781 / +0.1117 |
| `deflated_score(0.40, 0.15, 200)` | −0.0883 |
| `family_wise_false_positive(0.05, 20)` | 0.6415 = `1 - 0.95^20` |
| Linear-only: ridge / GBM mean IC | +0.2265 / +0.2195 over 75 dates |
| Linear-only: delta IC, SE, sub-periods | −0.0070, −0.64 SE, 1/4 → keep ridge |
| Generator interaction: ridge / GBM | +0.0896 / +0.0689, −1.41 SE, 0/4 → keep ridge |
| Sign-flip: ridge / GBM | −0.0433 / +0.2042 over 80 dates (`n_eff` 80) |
| Sign-flip: delta, SE, sub-periods | +0.2474, +3.25 SE, 3/4 → promote GBM |
| Sign-flip GBM per fold | +0.1808, +0.0843, +0.3669, +0.1847 |
| Gate unit test, consistent gain | delta +0.0127 = +1.44 SE, 3/4 → promote |
| Gate unit test, one lucky stretch | delta +0.0475 > 3 SE, 1/4 → keep ridge |
| Linear-only turnover / net Sharpe | 0.35 / +18.7 (ridge), 0.40 / +19.0 (GBM) |
| Canary-free run cost | 14 tests, ~40 s of the 87 s suite |

The ICs and Sharpes are synthetic-oracle magnitudes. Nothing here is a claim
about real markets: the planted signal is strong by construction so the gate
can be tested with a fixed seed.

## Design decisions worth keeping

- **Both models are fitted on the cross-sectionally demeaned forward return.**
  A pooled regression on the raw label spends its capacity on the market move,
  which is common to every name on a date and therefore invisible to a
  cross-sectional ranking. Demeaning uses same-date information only; scoring
  stays on the raw forward return so spread and turnover remain realistic.
- **State features are normalised along time, not across names.** Realised
  volatility carries its information in its *level*. Cross-sectionally
  z-scoring it subtracts the date-wide component that *is* the regime, and the
  GBM goes blind: stage 5's first harness run measured exactly that (GBM IC
  0.083 against ridge 0.226 on a panel where the conditional structure was
  strong). `RobustScaler` per name, fitted in-fold, keeps the level.
- **The gate tests the paired difference, not two separate means.** The market
  variation both models share cancels in the difference, which is the only
  reason a small IC edge can be measured at all. The standard error uses
  `n_eff = n_dates / horizon`, so overlapping labels cannot inflate it.
- **Both tests are required.** Magnitude without breadth is one lucky stretch;
  breadth without magnitude is a drift. The reason string names which test
  failed, so a reader is never left with a bare verdict.
- **`z = 1` is the declared bar, not 1.96.** The stage asks "beats noise by more
  than one standard error"; the ledger and the audit catch what that lets
  through. Raising it silently would be a different gate.
- **The ledger is a hash chain, not a spreadsheet.** Each record stores the
  digest of its predecessor, so an edited score, a reordered line or a deleted
  trial breaks verification when the ledger is next opened. A repeated
  `trial_id` is refused because a re-run counts towards the search.
- **The budget belongs to the ledger, not the loop.** Twenty trials means
  twenty, across processes and restarts: reopening the same ledger reports
  `remaining == 0`.
- **The holdout's record file *is* the lock.** It is created on the first open
  and never overwritten; a second attempt raises whether it comes from the same
  object or a new one pointed at the same path. The record carries the date
  hash so a drifted holdout is detected rather than silently accepted.

## Findings carried forward

- **The generator's `interaction` flag does not create an interaction for a
  momentum feature.** It flips the *latent* score, and a feature built from
  returns carries the flip with it, so momentum stays positively related to the
  next return in both regimes (ridge IC +0.0896, and the gate keeps the
  baseline). The stage's sign-flip test therefore uses a constructed panel
  where the conditioner sits *outside* the feature. The generator test is kept
  and documented, so nobody "fixes" the flag and silently changes what the gate
  is being asked to detect.
- **A sign-flip panel with heteroskedastic *cross-sectional* dispersion cannot
  be used for this test.** Pooled least squares then weights the flipped half
  twice and the coefficient cancels to zero, which is a weighting accident
  rather than the structure under test; the trees chase that variance instead
  of the ranking. The constructed panel keeps the idiosyncratic dispersion
  constant and puts the regime in the market factor's volatility.
- **Grouped and per-asset modes are not built** (see `docs/STAGES.md`). They
  change the fitting unit, not the gate, and per-asset models have no
  cross-section to rank — that metric belongs to Stage 8.

## Known limits

- The gate compares *two* models at a time. Comparing five candidates needs the
  ledger count, not five pairwise gates; that is Stage 6/9's job.
- `score_predictions` annualises with a fixed 252 periods and a flat cost per
  unit of turnover. A real cost model (spread, impact, capacity) is Stage 7's.
- The GBM is deliberately weak. A well-tuned model would win more often here,
  and would also need its tuning counted as trials.
- Nothing in this stage reads the holdout. Its first opening will be a
  deliberate, recorded act, and whatever it shows then is the last clean
  evidence available for that model family.
