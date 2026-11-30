# Stage 3 — Labels and targets

**Status:** done — all acceptance tests green.
**Depends on:** Stage 0 (`stats.effective`), Stage 1 (point-in-time panels).
**Unblocks:** Stage 4 (purge needs `label_start`/`label_end`), Stage 5 (models
need targets and overlap-corrected significance), Stage 7 (position mappers
must match the target that produced the scores).

## Build checklist

- [x] `labels/targets.py` — `TargetSpec`, `TargetRegistry`, `TARGETS`;
      raw, excess, residual, `vol_scaled`, rank (ordinal/uniform/Gaussian),
      `binary_median`, `ordinal_quintile`; declared position-mapper
      compatibility with `TargetCompatibilityError`.
- [x] `labels/targets.py` — `forward_returns`, `label_windows` on every
      `LabelSet`, `winsorise_cross_section`, `huber_weights`, `squared_share`.
- [x] `labels/overlap.py` — `label_windows`, `concurrency`,
      `uniqueness_weights`, `non_overlapping`, `LabelDiagnostics`
      (`n_eff = n / h`, overconfidence `sqrt(h)`, `corrected_t`).
- [x] `labels/scan.py` — `cross_sectional_ic`, `mean_ic`, `scan_horizons`
      over 1/2/5/10/20/60 periods with peak and refined recommendation.
- [x] `features/registry.py` — `SignalSpec.peak_horizon` /
      `recommended_horizon` and `SignalRegistry.record_horizon`.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| +8, +1, −2, +3, −6 → ranks A=1, D=2, B=3, C=4, E=5 | `test_labels.py::test_rank_and_binary_examples` | passing |
| Above-median flags A and D only (median +1) | `test_labels.py::test_rank_and_binary_examples` | passing |
| A constant added to one date's returns leaves that date's rank and binary targets unchanged | `test_labels.py::test_a_constant_added_to_one_date_leaves_its_rank_targets_unchanged` | passing |
| Squared-return share of +8 is 64/114 = 56% | `test_labels.py::test_one_outlier_carries_56_percent_of_the_squared_variation` | passing |
| 1,250 rows at h=20 → n_eff 62.5, factor 4.47 | `test_labels.py::test_overlap_accounting_numbers` | passing |
| 1,500 rows, h=15, naive t=3.0 → 0.77 | `test_labels.py::test_overlap_accounting_numbers` | passing |
| Planted peak at 7 days recommends 7 ± 1 | `test_labels.py::test_horizon_scan_recovers_the_planted_peak` | passing |
| Volatility scaling uses only data up to t | `test_labels.py::test_volatility_scaling_uses_only_data_up_to_t` | passing |
| Direction targets reject magnitude sizing | `test_labels.py::test_direction_targets_reject_magnitude_sizing` | passing |
| Non-overlapping sampling and label windows | `test_labels.py::test_label_windows_and_non_overlapping_sampling` | passing |
| Uniqueness weights average 1/concurrency | `test_labels.py::test_uniqueness_weights_average_over_concurrency` | passing |
| Excess/residual targets remove cross-sectional exposure | `test_labels.py::test_excess_and_residual_targets_remove_cross_sectional_exposure` | passing |
| Winsorising and Huber weights bound one wild label | `test_labels.py::test_winsorising_and_huber_weights_limit_a_wild_label` | passing |

## Numbers the acceptance tests assert

| Quantity | Value |
|---|---|
| Ranks for `A=+8, B=+1, C=−2, D=+3, E=−6` | A=1, D=2, B=3, C=4, E=5 |
| Median of that cross-section | +1 (flags: A, D) |
| Squared share of +8 | 64 / 114 = 0.5614 |
| `n_eff` at 1,250 rows, h=20 | 62.5 |
| Overconfidence at h=20 | `sqrt(20)` = 4.4721 |
| Naive t=3.0 at h=15, 1,500 rows | 0.7746 |
| Planted peak / recommendation | h=7 / 7.21 |
| Peak scan IC (200 dates, 60 names) | 0.209 |
| Scoreable dates per horizon (200-date panel) | 199, 198, 197, 195, 190, 180, 140 for h = 1, 2, 3, 5, 10, 20, 60 |
| Peak-horizon `n_eff` | 193 / 7 = 27.6 |

## Design decisions worth keeping

- **Compatibility is declared, not inferred.** A direction-only target lists
  `sign`/`rank` as its mappers; asking for `zscore` raises rather than quietly
  sizing a binary label by its own value.
- **Every label carries its window.** `label_start` is the next trading date and
  `label_end` is `t + horizon`, so purge arithmetic in Stage 4 is a comparison,
  not a re-derivation.
- **Rank targets are shift-invariant by construction.** Ranks are computed
  descending (1 = best), and the binary target uses a strict `>` against the
  date's median, so adding a constant to a whole cross-section cannot relabel it.
- **The volatility scale is causal.** `scaled_volatility` is an EWMA through
  `t`; a test truncates the panel at `t` and requires identical scaling.
- **The recommendation is refined, not rounded.** A parabola through the peak
  and its neighbours on a log-horizon axis recovers a peak between grid points;
  the raw grid peak is still reported separately.
- **Each horizon counts its own dates.** A `HorizonScan` carries a per-horizon
  `n_dates` series, because a 20-day label loses the last 19 dates of the panel
  and a 1-day label loses one. Using the longest horizon's count everywhere
  understates the sample for short horizons and overstates it for long ones;
  `n_eff`, the IC t-statistic and the peak reporting all read the horizon's own
  count (`as_frame()` and `describe()` included).

## Known limits carried forward

- Residual targets accept any exposure mapping; they do not estimate a risk
  model. Supplying a stale exposure is a data problem the audit must catch.
- The horizon scan maximises in-sample IC. Its peak is a hypothesis for Stage 5,
  not evidence, and the trial ledger must count every horizon scanned.
- `ordinal_quintile` breaks ties by row order; with many ties the bucket
  boundary is arbitrary but deterministic.
- No purging, no embargo and no cost model exist yet. A Stage 3 IC is not a
  result.

## Exit criteria

- Full suite green (`pytest -q`).
- Incompatible target/mapper pairs raise.
- Overlap accounting reports `n_eff` and the `sqrt(h)` deflation for every label.
