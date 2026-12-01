# Stage 6 — Blending, orthogonalisation, regimes

**Status:** done — 10 acceptance tests in `tests/test_blending.py`, full suite
137 passed.
**Depends on:** Stage 2 (fold-safe transforms), Stage 3 (`cross_sectional_ic`),
Stage 4 (`Audit`, so a leaky regime label can be rejected).
**Unblocks:** Stage 7 (a regime probability is an input to sizing, not a
position), Stage 9 (the report prints breadth, flip rate and the switching
verdict).

## Build checklist

- [x] `selection/blend.py` — `effective_signals`, `expected_blend_ic`,
      `cross_sectional_score` (stateless per-date standardisation),
      `equal_weight_blend`, `family_weights`, `family_blend`.
- [x] `selection/orthogonalise.py` — `sequential_orthogonalise` (per-date
      Gram-Schmidt), `symmetric_orthogonalise` (leave-one-out).
- [x] `selection/regimes.py` — `threshold_regime`, `hysteresis`,
      `kmeans_regime` (trailing refit), `RegimeSummary`, `summarise_regime`,
      `SwitchingDecision`, `switching_decision`.
- [x] `selection/hmm.py` — `TwoStateHmm` with Baum-Welch fitting and a
      forward-only `filter`.
- [x] `validation/audit.py` — `Audit.regime_causality`: rebuild each sampled
      label from truncated data and require it to be unchanged.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| 8 signals at rho 0.05 are worth 5.9259, at rho 0.2 worth 3.3333 | `test_blending.py::test_eight_signals_are_worth_five_point_nine` | passing |
| Three clones get one family weight, not three | `test_blending.py::test_three_clones_get_one_family_weight_not_three` | passing |
| Sequential orthogonalisation collapses the copies | `test_blending.py::test_sequential_orthogonalisation_collapses_the_clones` | passing |
| Symmetric orthogonalisation leaves idiosyncratic parts only | `test_blending.py::test_symmetric_orthogonalisation_leaves_only_the_idiosyncratic_part` | passing |
| Median-hovering series flips about half the days | `test_blending.py::test_a_median_hovering_series_flips_about_half_the_days` | passing |
| HMM with stay 0.98 flips 2% of days, duration 50 | `test_blending.py::test_hmm_persistent_states_flip_two_percent_of_days` | passing |
| k-means states ordered by level | `test_blending.py::test_kmeans_regime_orders_its_states_by_level` | passing |
| 3 crisis episodes refuse a hard switch | `test_blending.py::test_three_crisis_episodes_refuse_a_hard_switch` | passing |
| Centred labels rejected; trailing rules accepted | `test_blending.py::test_centred_regime_labels_are_rejected_by_the_audit` | passing |
| Hysteresis needs ordered thresholds | `test_blending.py::test_hysteresis_needs_ordered_thresholds` | passing |

## Numbers the acceptance tests assert

| Quantity | Value |
|---|---|
| `effective_signals(8, 0.05)` / `(8, 0.2)` | 5.9259 / 3.3333 |
| `expected_blend_ic(0.025, 8, 0.05 / 0.2 / 0.0)` | 0.0609 / 0.0456 / 0.0707 |
| Naive equal-weight blend IC (5 signals, 3 clones) | 0.8519 |
| Family blend IC (clone family worth 1/2) | 0.9309 |
| Clone per-signal share: naive vs family | 1/5 vs 1/6 |
| Sequential residuals of the three clones | 1.0011, 0.0576, 0.0467 (originals 1.001, 0.995, 0.991) |
| Symmetric residuals of the three clones | 0.0428–0.0547 |
| Raw threshold on 1000 iid dates | 506 flips = 50.7%, duration 2.0, 253 episodes, 1276 bp/yr |
| 5-day trailing threshold | 216 flips = 21.7%, duration 4.6, 547 bp/yr |
| HMM fitted on a 0.98-stay chain | sd 0.01003 / 0.03077 (true 0.01 / 0.03), stay 0.979 / 0.985 |
| HMM labels after hysteresis (0.7 / 0.3) | 40 flips = 2.0%, duration 50.0, 21 episodes, 50 bp/yr |
| HMM label agreement with the true state | 93.4% (true chain: 31 flips, labels: 40) |
| 3-episode crisis series | 6 flips = 2.0%, duration 49.8, 51 bp/yr → hard switch refused |
| 10-episode series, minimum 8 | hard switching allowed |

## Design decisions worth keeping

- **Breadth is a formula, and it is stated as one.** `n / (1 + (n-1) rho)` is
  exact only for equal ICs and equal pairwise correlation. Real signal sets are
  neither, which is why the *reported* comparison is the gate and the ledger,
  not this number. It is here because "add another correlated signal" needs a
  price before it is tried, not after.
- **Equal weight inside a family, equal weight across families.** The rule is
  the defence against double counting, not the residuals: three clones written
  down separately would take three fifths of a five-signal blend, and no amount
  of orthogonalisation fixes a *weighting* mistake. Orthogonalisation answers a
  different question — how much of each member is new — and its answer (0.06,
  0.05) is why the family is one idea.
- **Sequential and symmetric orthogonalisation both exist because they answer
  different questions.** Sequential tells you the marginal information of a
  signal *given the ones already in* (order matters, and a later clone keeps
  nothing). Symmetric tells you how much of each signal survives after removing
  everything the others explain (order-free, every member keeps its noise). A
  blend wants the first kind of answer, a redundancy report the second.
- **A regime label is filtered, never smoothed.** The HMM's parameters are
  fitted on the training window and frozen; the probability for a date comes
  from a forward pass. A smoothed probability would look better and would be
  using the future.
- **Hysteresis, because a threshold on a hovering series is not a regime.** The
  raw threshold flips 50.7% of days at a cost of 1276 bp a year; the same rule
  behind 0.6/0.4 hysteresis, and the HMM behind 0.7/0.3, do not.
- **Episodes, not sample length, decide whether a regime can drive a switch.**
  Three crises are three observations however many dates they span, so the
  decision is "condition softly on the probability" until the count reaches the
  configured minimum.
- **The audit's causality probe treats "cannot label this date" as a failure.**
  A centred moving average cannot produce a label at `t` from data up to `t`; it
  produces one only because the future is present. Both symptoms — a label that
  changes, and a label that cannot exist — mean the same thing.

## Cut in the Stage 7 review

- **`family_blend` had two unreachable branches.** The "unknown families" check
  compared `families.values()` with itself, so its set difference was always
  empty; the "empty family" check could not fire because `family_weights` takes
  its keys from the same mapping the member loop fills. Both removed, along with
  the `blend is None` accumulator and its `assert`, replaced by `sum(...)`.
- **`family_orthogonality` was cut.** No caller, test or report used it, and it
  rebuilt the family scores only to correlate them with each other. If
  redundancy *between families* becomes a question, it belongs with a test that
  states what the answer should be.
- **`orthogonalise._complete_rows` was cut.** It was never called: both
  orthogonalisers build their own stacked matrix so the date loop can report
  which names were usable.

## Findings carried forward

- **Filtering costs a little accuracy, and that is the trade.** On a chain with
  31 true switches the filtered HMM labels 40, with 93.4% agreement. The nine
  extra flips are the filter re-deciding after each switch; a smoothed
  probability would match the truth more closely *because* it has seen the
  answer.
- **A 5-day moving average does not make a threshold a regime** (21.7% flips,
  547 bp/yr). If a regime is worth conditioning on, it should be worth
  hysteresis and an episode count.
- **`kmeans_regime` refits on a trailing window** for the same reason: a
  full-sample cluster fit assigns a date to a cluster whose centre was
  estimated with later data. The audit probe catches the full-sample version
  because truncation moves the centres.

## Known limits

- **No learned blender.** Equal weight and the family hierarchy are the
  blenders; a ridge or GBM combiner would need its own fold comparison, i.e.
  Stage 5's gate applied to blends. Recorded as deferred in `docs/STAGES.md`.
- **Soft conditioning stops at the probability.** Producing a *position* from a
  regime probability needs the sizing and cost machinery of Stage 7.
- **The HMM is two-state, one-dimensional and Gaussian.** It sees one series
  (a volatility proxy) with no covariates; more states would need more
  episodes to justify them.
- **Cluster labels can move when a refit moves the centres.** The ordering by
  centre keeps the *meaning* of state 0/1 stable, not the assignment of a
  borderline date.
- **Breadth assumes homogeneity.** It is a planning number, not a substitute
  for the deflated score in the ledger.
