# Stage 10 — Automation loop

**Status:** done — 13 acceptance tests in `tests/test_autoresearch.py`, full
suite 184 passed.
**Depends on:** Stages 1–9 (features, labels, the purged harness, the gate
and ledger, the report layer whose accounting the candidates reuse).
**Unblocks:** Stage 11 (the release gate checks the whole loop, including
that no command bypasses a gate).

## What the loop does

`alpharig autoresearch` runs, in order:

1. **Horizon scan per signal.** Momentum (20-period), reversal (5-period) and
   realised volatility (20-period) are each scored against forward labels at
   `h = 1, 2, 5` with the fit-free cross-sectional IC from Stage 4, and each
   signal's peak horizon and refined recommendation are recorded.
2. **Labels at each signal's horizon.** Each signal is then evaluated with
   its own peak-horizon labels under the purged walk-forward harness —
   winsorisation and scaling fitted inside its fold, a ridge baseline, pooled
   out-of-sample IC. That evaluation is one trial.
3. **The incumbent.** The strongest audited signal is the benchmark; it is
   the only signal promoted without a comparison.
4. **The blend.** All three signals, transformed in-fold at the incumbent's
   horizon, are combined in one ridge blend and gated against the incumbent
   with Stage 5's `promotion_gate`. The blend is compared only on the
   incumbent's labels, never against an IC from another horizon.
5. **ML only where structure remains.** If the winning ridge candidate clears
   the best-of-N selection band (`expected_max_ic(trials, scored dates)`),
   a gradient-boosting challenger is fitted on the same design and gated
   against it; otherwise no GBM is fitted and the report says why.
6. **Log, audit, rank.** Every evaluation is written to the append-only
   trial ledger *before* its audit, so the multiplicity numbers include the
   trial being judged. Every candidate gets the five audit probes. Promoted
   candidates get a capacity break-even. The ranking contains only audited,
   promoted candidates.

The declared `--budget` stops the loop: once the ledger holds that many
trials the next evaluation is refused and the report ends with
`stopped: the declared budget is spent`. No gate is relaxed when the budget
is large or small, and `FAIL: autoresearch — no promotable alpha found` is
emitted when the audit rejects every candidate.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| The budget stops the loop at exactly N trials | `test_autoresearch_stops_at_the_declared_budget` | passing |
| A budget below the signal count stops before the blend | `test_a_budget_below_the_signal_count_stops_before_the_blend` | passing |
| Every trial is in the ledger and `autoresearch.json` | `test_every_trial_is_recorded_in_the_ledger` | passing |
| Ranking holds only audited, promoted candidates, in IC order | `test_ranking_holds_only_audited_and_promoted_trials` | passing |
| No non-signal is promoted without a like-for-like baseline | `test_no_trial_is_promoted_without_the_gate` | passing |
| Capacity appears only on promoted candidates | `test_capacity_is_reported_only_for_promoted_trials` | passing |
| The scan covers every signal and peaks at the curve's maximum | `test_horizon_scan_covers_every_signal` | passing |
| Two runs with the same seed give identical trials | `test_autoresearch_is_deterministic` | passing |
| A planted leak fails the audit → "no promotable alpha found" | `test_no_promotable_alpha_is_reported` | passing |
| Noise (inside the band) never triggers a GBM trial | `test_ml_is_tried_only_where_structure_remains` | passing |
| A one-signal run (band zero) does try GBM, gated to its baseline | `test_ml_is_tried_where_the_baseline_clears_the_band` | passing |
| Verdict first, disclaimer last | `test_report_is_verdict_first_and_ends_with_the_disclaimer` | passing |
| The CLI runs end to end and writes both files | `test_autoresearch_command_runs_end_to_end` | passing |

## Numbers the demo run produced

50 names × 320 dates, seed 7, budget 20, horizons 1/2/5.

| Trial | Horizon | Mean IC | Audit | Promoted |
|---|---|---|---|---|
| momentum (ridge) | 5 | +0.1607 | PASS | yes (incumbent) |
| reversal (ridge) | 5 | +0.1536 | PASS | no — no like-for-like baseline |
| volatility (ridge) | 2 | −0.0352 | PASS | no — no like-for-like baseline |
| blend (ridge) | 5 | +0.1759 | PASS | no — gate keeps momentum (+0.0195 = +0.99 SE) |

Scans: momentum peak 0.1607 at h=5 on 305 dates (n_eff 61.0, recommended
5.0); reversal peak 0.1575 at h=5 on 312 dates; volatility peak 0.0017 at
h=2 on 308 dates (recommended 1.7).

ML was **not** tried: 0.1607 is inside the best-of-4 selection band 0.1923
at 75 scored dates. The `stopped` line is absent because four of twenty
trials were used. Only momentum is promotable, and the report says so.

## Design decisions worth keeping

- **The ledger is written before the audit.** The deflation and the
  best-of-N band must count the trial being judged; auditing first would
  quietly report a smaller search than the one performed.
- **Only same-horizon trials are compared.** An `h=1` IC and an `h=5` IC are
  measurements of different targets. The blend is therefore gated at the
  incumbent's horizon, and the report repeats this policy on line two.
- **The incumbent is the benchmark, not a victory.** It is the only
  candidate promoted without a comparison, and its reason says so; every
  later promotion needs a gate that clears one standard error.
- **ML is conditional, and its absence is reported.** The band is the
  honest threshold for "structure beyond the search", and when it is not
  cleared the report prints the reason instead of quietly skipping the step.
- **The budget is a stop, not a target.** Nothing in the loop widens a
  horizon grid, a fold count or a model list to use a larger budget.

## Known limits

- **One panel, three signals, one feature family.** Momentum, reversal and
  volatility on 20-period windows are the whole search space; adding a
  signal is a code change, not a flag.
- **The selection band is conservative.** `sigma*sqrt(2 ln N)` with
  `sigma = 1/sqrt(dates)` is the leading-order expected maximum, so the ML
  step is triggered slightly less often than a sharper threshold would.
- **Capacity is parametric only.** The break-even multiple assumes the
  Stage 7 cost law and ignores the ADV bucket cap; a promoted candidate
  still needs the `capacity` command's bucket table before sizing.
- **No walk-forward refit of the choice.** The loop picks one candidate on
  one split; whether that choice itself survives a moving split is Stage
  11's release question.
- **RESEARCH ONLY.** The output is not investment advice and must not be
  used to place orders.
