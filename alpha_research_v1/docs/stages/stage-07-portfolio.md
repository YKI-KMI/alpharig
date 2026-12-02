# Stage 7 — Positions, costs, capacity

**Status:** done — 13 acceptance tests in `tests/test_portfolio.py`, full suite
150 passed.
**Depends on:** Stage 3 (forward returns, target/mapper compatibility), Stage 4
(purged folds for the penalty tuning), Stage 5 (the model whose scores are
mapped).
**Unblocks:** Stage 8 (decay is measured on the net figures this stage
produces), Stage 9 (the report prints gross, cost and net separately).

## Build checklist

- [x] `portfolio/mapping.py` — `ScoreMapper` (rank, z-score, capped z, vol
      scaling; frozen, so it cannot be re-chosen after the P&L),
      `vol_scaled_position`, and `check_target` delegating to
      `TargetSpec.check_mapper`.
- [x] `portfolio/bands.py` — `holding_cost`, `cost_band`
      (`c / a`), `band_trade`, `apply_band`, `apply_band_frame`.
- [x] `portfolio/costs.py` — `CostModel`: half-spread, commission,
      `k * sqrt(participation)`.
- [x] `portfolio/capacity.py` — `capacity_profit`, `break_even_capacity`,
      `profit_max_capacity`, `adv_limit` (7.5%), `cap_to_adv`,
      `bucket_capacity`.
- [x] `portfolio/penalty.py` — `fused_ridge` (the turnover penalty inside the
      fit), `tune_turnover_penalty` (net-of-cost walk-forward, table included),
      `PenaltyChoice`.
- [x] `portfolio/backtest.py` — `backtest`, `BacktestResult`.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| 2.1 / 0.3 / -0.2 → top-to-middle 7, clip 1.5 → 5 | `test_capped_mapping_compresses_the_extreme_but_not_the_middle` | passing |
| score 1.5, vol 0.30, capital 1 crore → 10,00,000 | `test_vol_scaled_position_spends_the_volatility_budget` | passing |
| n = 10 max z ≈ 2.85, cap handles it | `test_a_single_extreme_name_in_a_ten_name_book_is_capped` | passing |
| Path …, band 4 → zero trades; no band → five; drift trades | `test_band_prevents_trading_a_path_that_stays_inside_it` | passing |
| 0.5·a·g², a = 0.02, cost 0.40, gap 60 → size 40 | `test_band_edge_is_where_marginal_cost_meets_marginal_holding_cost` | passing |
| alpha 0.5%, c = 0.05, gamma = 1.5 → 4.64 / 2.52 | `test_capacity_break_even_and_profit_maximum` | passing |
| Square-root impact | `test_square_root_impact_scales_with_participation` | passing |
| 7.5% ADV limit and bucket report | `test_adv_limit_caps_positions_and_reports_by_bucket` | passing |
| Turnover penalty moves the fit towards its anchor | `test_fused_ridge_moves_towards_the_previous_fit` | passing |
| Penalty tuned on net of cost, not gross | `test_turnover_penalty_is_tuned_on_net_of_cost` | passing |
| Opening book is charged; the band saves cost | `test_backtest_charges_the_opening_book_and_the_band_saves_cost` | passing |
| Mapper must suit the target | `test_mapper_must_match_the_target` | passing |
| Direction-only mappers use order / sign | `test_direction_only_mappers_use_order_one_and_sign` | passing |

## Numbers the acceptance tests assert

| Quantity | Value |
|---|---|
| Weights for 2.1 / 0.3 / -0.2 (gross 1) | 0.8077 / 0.1154 / -0.0769; ratio 7.0 |
| Same with clip 1.5 | 0.75 / 0.15 / -0.10; ratio 5.0, middle-to-bottom still -1.5 |
| `vol_scaled_position(1.5, 1 crore, 0.30)` | 10,00,000 (10% of capital, 3% of vol) |
| Max single-name z at n = 10 | 2.8458 |
| Extreme name's share of a gross-2 book | 100% uncapped, 69.03% at clip 1.5 |
| Band 4 on 100,103,98,101,96,99 | 0 trades; band 0 → 5; drift of 4/date trades at the edge |
| Band from cost 0.40 / curvature 0.02 | 20; gap 60 → trade 40 |
| Saving: band edge vs full trade | 16 vs 12 (per unit gap cost 0.40) |
| Break-even / profit-max size | 4.6416 / 2.5198 |
| Peak net profit | 0.0076 per unit of alpha (against 0 at break-even) |
| Cost model (10 bp spread, k = 40) | 5.0 bp linear; 13.0 bp at 4% participation; 45.0 bp at 100% |
| ADV limit at 10% of AD… | 7.5% of ADV: 75 lakh on a 10 crore ADV name |
| Illiquid bucket utilisation | 13.3× before capping (3 lakh desired, 22,500 allowed) |
| Tuner at 0 bp | flipping book: 200 bp gross, turnover 1.9875, net 200 bp |
| Tuner at 150 bp | quiet book wins: flipping nets -396.25 bp against -3.75 bp |

## Design decisions worth keeping

- **The mapper is frozen and declared first.** Every field of `ScoreMapper` is
  immutable: a cap chosen after seeing the returns is a fitted parameter with no
  fold. The clip acts on the *mapped score*, before gross normalisation, which is
  why it changes concentration (100% → 69% of a two-times-gross book) rather than
  just rescaling.
- **`zscore` assumes the score is already standardised.** Re-standardising here
  would silently undo the declared clip. When a model emits raw predictions,
  `alpharig.selection.cross_sectional_score` is the explicit step to standardise
  them, and it is visible in the pipeline.
- **The band comes from the cost model, not from a tuning loop.** With
  `0.5 * a * gap**2` holding cost and a linear `c` per unit, the marginal
  condition `a * gap = c` fixes the band at `c / a` and the trade at
  `gap - c / a`. Trading the whole gap is available and is strictly worse
  whenever the gap exceeds the band.
- **Turnover is measured on the book held, after the band.** Measuring the
  target book would hide exactly the saving the band exists to produce.
- **The opening book is charged.** Buying the first day's positions is a trade;
  a backtest that starts free overstates the first period.
- **The penalty lives inside the fit.** `fused_ridge` pulls today's coefficients
  towards the previous fit's — `(X'X + (α+λ)I)β = X'y + λβ_prev` — so the knob
  is a hyperparameter of the model, tuned on net-of-cost walk-forward, not a
  smoother applied afterwards and validated on the same P&L.
- **Cost is charged on traded notional, one-way.** Selling 1% and buying 1%
  trades 2% and pays twice. Stage 5's `score_predictions` quotes the same number
  against half the traded notional, so the Stage 7 figure is the conservative
  one and the two are not interchangeable.
- **Impact needs ADV, so it lives with capacity.** The backtest accepts one
  book-wide participation and says so; the per-name version is
  `bucket_capacity`, which knows each name's volume.

## Cut in the Stage 8 review

- **`ScoreMapper.target_vol` was declared but never used.** The `vol_scaled`
  kind divides by the name's volatility and then gross-normalises, so the field
  changed nothing except a line in `describe` and a validation branch — worse
  than dead code, because it read like a sizing decision. Removed from the
  mapper; `vol_scaled_position` keeps the parameter, where it really does set
  the notional.
- **`capacity_table` was cut.** No caller, no test, no report: a net-profit
  curve for a plot. `capacity_profit`, `break_even_capacity` and
  `profit_max_capacity` already answer the three questions it existed to draw.
- **`backtest.turnover` was cut.** It duplicated the arithmetic behind
  `BacktestResult.turnover` and had no caller.
- **`apply_band_frame` no longer re-implements the band.** It called the same
  arithmetic inline, so the module had two copies of the sign/edge rule; it now
  calls `band_trade` per name.
- **`bucket_capacity`'s `buckets`/`labels` arguments were cut.** Nothing passed
  them, and they carried the only untested branch in the module; the tiers are
  now the declared `DEFAULT_BUCKETS` convention rather than a per-call choice.

## Fixed in the Stage 9 review

- **`backtest` multiplied by `capital`, then reported basis points.** Gross,
  cost and net were each scaled by the book value and printed as `* 1e4`, so a
  run with `capital=1e7` reported +917,447,222 bp per date against a 5 bp cost.
  The Stage 7 tests could not see it because all of them used the default
  `capital=1.0`, where the scaling cancels. Everything is now a fraction of the
  book — what `BacktestResult` always claimed — and `capital`, unused once the
  currency scaling went, is gone from the signature. Every asserted Stage 7
  number is unchanged; the positive-capital check became an unindexed-book
  refusal.

## Findings carried forward

- **A turnover penalty cannot manufacture stability the model already has.** On
  a stable two-factor panel the fitted coefficients barely change between folds,
  so every penalty from 0 to 1000 produced the same book: turnover 0.1047 and
  gross within 0.2 bp a day. The penalty pays when *refits* are unstable; the
  test therefore pins the decision rule (cost flips the choice from a book
  earning 200 bp a day to one earning nothing) separately from the fit.
- **Concentration is a sizing decision, not a scoring one.** One name against
  nine identical ones reaches a z of 2.85 at n = 10 — not a data error, just the
  arithmetic — and without a clip that name is the entire book.
- **The band is where the marginal cost equals the marginal holding loss**, so a
  band quoted without a cost model is a guess. `cost_band` makes the assumption
  explicit and testable.
- **Capacity is set by the illiquid names.** The bucket report shows the
  illiquid bucket at 13× its 7.5% limit while the liquid bucket is comfortable:
  a single book-wide capacity number would describe neither.

## Known limits

- **No portfolio optimiser.** Positions come from a declared mapper; there is no
  risk model, sector or factor neutrality beyond what the mapper and the target
  express. A constrained optimiser would be a new mapper, declared and gated the
  same way.
- **The capacity curve is parametric**, `alpha - c*Q**gamma` with declared
  `alpha`, `c`, `gamma`; it is not fitted to an observed impact curve. The
  parameters are inputs a reader can disagree with, which is the point.
- **Impact in the backtest is a single participation number.** Per-name impact
  needs ADV on every date and is left to the capacity report.
- **The band is symmetric and constant per name.** A cost model with
  time-varying spreads would imply a time-varying band; that belongs with the
  liquidity data.
- **The tuner's candidates are tried in order and ties go to the earlier one**,
  so the table should be read, not just the winner.
